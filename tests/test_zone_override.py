from __future__ import annotations

import math
import os
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from anti_bird.adapters.rtsp_source import RtspFrameSource, StreamErrorCallback
from anti_bird.annotate import annotate_frame
from anti_bird.cli import app
from anti_bird.config import (
    ActiveWindowConfig,
    AppConfig,
    ConfirmedPresenceConfig,
    MotionGateConfig,
    PointConfig,
    ProtectedZoneConfig,
    PulseConfig,
    load_config,
    load_config_with_base,
)
from anti_bird.domain import (
    BoundingBox,
    DecisionKind,
    Detection,
    Frame,
    Point,
    Polygon,
)
from anti_bird.motion import ProtectedZoneMotionGate
from anti_bird.policy import TriggerPolicy
from anti_bird.ports import Clock
from anti_bird.secrets import RtspEndpoint
from anti_bird.zone_override import ZoneOverrideError, ZoneOverrideStore, format_zone_yaml
from tests.fakes import ScriptedDetector, VirtualClock

_CLI_BASE_CONFIG_YAML = """
protected_zone:
  vertices:
    - { x: 0, y: 0 }
    - { x: 20, y: 0 }
    - { x: 20, y: 20 }
    - { x: 0, y: 20 }
confirmed_presence:
  min_detections: 1
  window_seconds: 5.0
active_window:
  start: "00:00"
  end: "00:00"
cooldown_seconds: 0.0
max_activations_per_hour: 10
pulse:
  min_on_seconds: 3.0
  max_on_seconds: 4.0
  min_off_seconds: 3.0
  max_off_seconds: 4.0
  min_segments: 1
  max_segments: 1
camera:
  host: 192.168.1.25
motion_gate:
  enabled: false
""".lstrip()


def _base_zone() -> ProtectedZoneConfig:
    return ProtectedZoneConfig(
        vertices=(
            PointConfig(x=10.0, y=20.0),
            PointConfig(x=110.0, y=20.0),
            PointConfig(x=110.0, y=120.0),
            PointConfig(x=10.0, y=120.0),
        )
    )


def _valid_norm_vertices() -> list[dict[str, float]]:
    return [
        {"x": 0.1, "y": 0.2},
        {"x": 0.8, "y": 0.2},
        {"x": 0.8, "y": 0.7},
        {"x": 0.1, "y": 0.7},
    ]


def test_polygon_defaults_to_pixel_coordinates_and_computes_shoelace_area() -> None:
    rect = Polygon(
        vertices=(
            Point(x=10.0, y=20.0),
            Point(x=110.0, y=20.0),
            Point(x=110.0, y=70.0),
            Point(x=10.0, y=70.0),
        )
    )
    assert rect.normalized is False
    assert math.isclose(rect.area(), 5000.0)

    # Clockwise ordering yields the same positive area.
    reversed_rect = Polygon(vertices=tuple(reversed(rect.vertices)))
    assert math.isclose(reversed_rect.area(), 5000.0)

    collinear = Polygon(
        vertices=(Point(x=0.0, y=0.0), Point(x=5.0, y=5.0), Point(x=10.0, y=10.0))
    )
    assert math.isclose(collinear.area(), 0.0, abs_tol=1e-12)


def test_polygon_converts_between_normalized_and_pixel_space() -> None:
    norm = Polygon(
        vertices=(
            Point(x=0.1, y=0.2),
            Point(x=0.6, y=0.2),
            Point(x=0.6, y=0.7),
            Point(x=0.1, y=0.7),
        ),
        normalized=True,
    )
    pixel = norm.to_pixel_polygon(width=200, height=100)
    assert pixel.normalized is False
    assert pixel.vertices == (
        Point(x=20.0, y=20.0),
        Point(x=120.0, y=20.0),
        Point(x=120.0, y=70.0),
        Point(x=20.0, y=70.0),
    )
    assert norm.to_normalized_polygon(width=200, height=100) is norm
    assert pixel.to_pixel_polygon(width=200, height=100) is pixel

    round_tripped = pixel.to_normalized_polygon(width=200, height=100)
    assert round_tripped.normalized is True
    for expected, actual in zip(norm.vertices, round_tripped.vertices, strict=True):
        assert math.isclose(actual.x, expected.x)
        assert math.isclose(actual.y, expected.y)


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (0, 100),
        (100, 0),
        (-10, 100),
        (100, -10),
        (True, 100),
        (100, False),
    ],
)
def test_polygon_conversion_rejects_invalid_frame_dimensions(
    width: int,
    height: int,
) -> None:
    norm = Polygon(
        vertices=(Point(x=0.0, y=0.0), Point(x=1.0, y=0.0), Point(x=1.0, y=1.0)),
        normalized=True,
    )
    pixel = Polygon(vertices=(Point(x=0.0, y=0.0), Point(x=10.0, y=0.0), Point(x=10.0, y=10.0)))

    with pytest.raises(ValueError, match="positive"):
        norm.to_pixel_polygon(width, height)
    with pytest.raises(ValueError, match="positive"):
        pixel.to_normalized_polygon(width, height)


def test_normalized_polygon_rejects_out_of_range_vertices() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Polygon(
            vertices=(Point(x=-0.01, y=0.0), Point(x=0.5, y=0.0), Point(x=0.5, y=0.5)),
            normalized=True,
        )

    out_of_frame_pixel = Polygon(
        vertices=(Point(x=0.0, y=0.0), Point(x=250.0, y=0.0), Point(x=0.0, y=100.0))
    )
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        out_of_frame_pixel.to_normalized_polygon(width=200, height=100)


def test_zone_override_store_save_load_and_reset_round_trip(tmp_path: Path) -> None:
    override_path = tmp_path / "nested" / "zone_override.yaml"
    base_zone = _base_zone()
    store = ZoneOverrideStore(override_path=override_path, base_zone=base_zone)

    assert store.is_active() is False
    assert store.load() is None

    saved = store.save(_valid_norm_vertices())
    assert saved.normalized is True
    assert len(saved.vertices) == 4
    assert store.is_active() is True
    assert override_path.is_file()
    # No leftover temporary files after atomic rename.
    assert sorted(p.name for p in override_path.parent.iterdir()) == ["zone_override.yaml"]

    parsed_yaml = yaml.safe_load(override_path.read_text(encoding="utf-8"))
    assert parsed_yaml == {
        "protected_zone": {
            "normalized": True,
            "vertices": _valid_norm_vertices(),
        }
    }
    assert format_zone_yaml(saved) == override_path.read_text(encoding="utf-8")

    loaded = store.load()
    assert loaded == saved

    restored = store.reset()
    assert restored == base_zone
    assert store.is_active() is False
    assert store.load() is None
    # Resetting when already absent is a clean no-op.
    assert store.reset() == base_zone


@pytest.mark.parametrize(
    "bad_vertices",
    [
        [],
        [{"x": 0.1, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        [{"x": -0.01, "y": 0.1}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        [{"x": 0.1, "y": 0.1}, {"x": 1.01, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        [{"x": True, "y": 0.1}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        [{"x": 0.1, "y": False}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        [{"x": float("nan"), "y": 0.1}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        [{"x": float("inf"), "y": 0.1}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        [{"x": float("-inf"), "y": 0.1}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        [{"x": 0.1, "y": 0.1}, {"x": 0.5, "y": 0.5}, {"x": 0.9, "y": 0.9}],
        [{"x": 0.0, "y": 0.0}, {"x": 1e-5, "y": 0.0}, {"x": 0.0, "y": 2e-4}],
        [{"x": 0.1}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        [{"x": "super-secret-value", "y": 0.1}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        [{"x": 0.1, "y": 0.1, "extra": 1}, {"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.5}],
        "not-a-vertex-list",
    ],
)
def test_zone_override_store_save_rejects_invalid_input_without_touching_existing(
    tmp_path: Path,
    bad_vertices: object,
) -> None:
    override_path = tmp_path / "zone_override.yaml"
    store = ZoneOverrideStore(override_path=override_path, base_zone=_base_zone())
    store.save(_valid_norm_vertices())
    before = override_path.read_text(encoding="utf-8")

    with pytest.raises(ZoneOverrideError) as exc_info:
        store.save(bad_vertices)  # type: ignore[arg-type]

    assert "super-secret-value" not in str(exc_info.value)
    assert override_path.read_text(encoding="utf-8") == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["zone_override.yaml"]


def test_zone_override_store_save_cleans_up_temp_file_when_replace_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    override_path = tmp_path / "zone_override.yaml"
    store = ZoneOverrideStore(override_path=override_path, base_zone=_base_zone())
    store.save(_valid_norm_vertices())
    before = override_path.read_text(encoding="utf-8")

    def _boom(_src: str | os.PathLike[str], _dst: str | os.PathLike[str]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("anti_bird.zone_override.os.replace", _boom)

    with pytest.raises(ZoneOverrideError):
        store.save([{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 0.0}, {"x": 0.5, "y": 1.0}])

    assert override_path.read_text(encoding="utf-8") == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["zone_override.yaml"]


def test_zone_override_store_save_invalid_does_not_create_parent_dir(tmp_path: Path) -> None:
    nested = tmp_path / "never_created" / "zone_override.yaml"
    store = ZoneOverrideStore(override_path=nested, base_zone=_base_zone())

    with pytest.raises(ZoneOverrideError):
        store.save([{"x": 0.1, "y": 0.1}])

    assert not nested.parent.exists()


@pytest.mark.parametrize(
    "raw_yaml",
    [
        "",
        "- just\n- a\n- list\n",
        "protected_zone: [invalid: secret-yaml-token\n",
        (
            "protected_zone:\n  normalized: false\n  vertices:\n"
            "    - {x: 0.1, y: 0.1}\n    - {x: 0.5, y: 0.1}\n    - {x: 0.5, y: 0.5}\n"
        ),
        (
            "protected_zone:\n  normalized: 1\n  vertices:\n"
            "    - {x: 0.1, y: 0.1}\n    - {x: 0.5, y: 0.1}\n    - {x: 0.5, y: 0.5}\n"
        ),
        (
            "protected_zone:\n  vertices:\n"
            "    - {x: secret-yaml-token, y: 0.1}\n"
            "    - {x: 0.5, y: 0.1}\n    - {x: 0.5, y: 0.5}\n"
        ),
        (
            "protected_zone:\n  vertices:\n"
            "    - {x: 0.1, y: 0.1}\n    - {x: 0.5, y: 0.5}\n    - {x: 0.9, y: 0.9}\n"
        ),
        (
            "protected_zone:\n  vertices:\n"
            "    - {x: 0.1, y: 0.1}\n    - {x: 0.5, y: 0.1}\n    - {x: 0.5, y: 0.5}\n"
            "tapo_password: secret-yaml-token\n"
        ),
    ],
)
def test_zone_override_store_load_fails_loudly_without_secret_leakage(
    tmp_path: Path,
    raw_yaml: str,
) -> None:
    override_path = tmp_path / "zone_override.yaml"
    override_path.write_text(raw_yaml, encoding="utf-8")
    store = ZoneOverrideStore(override_path=override_path, base_zone=_base_zone())

    with pytest.raises(ZoneOverrideError) as exc_info:
        store.load()

    assert "secret-yaml-token" not in str(exc_info.value)


def test_zone_override_store_load_accepts_omitted_normalized_and_valid_symlink(
    tmp_path: Path,
) -> None:
    target = tmp_path / "real_override.yaml"
    target.write_text(
        "protected_zone:\n"
        "  vertices:\n"
        "    - {x: 0.1, y: 0.2}\n"
        "    - {x: 0.8, y: 0.2}\n"
        "    - {x: 0.8, y: 0.7}\n",
        encoding="utf-8",
    )
    link = tmp_path / "zone_override.yaml"
    link.symlink_to(target)

    store = ZoneOverrideStore(override_path=link, base_zone=_base_zone())
    assert store.is_active() is True
    loaded = store.load()
    assert loaded is not None
    assert loaded.normalized is True
    assert len(loaded.vertices) == 3


def test_zone_override_store_load_rejects_corrupt_utf8_dir_broken_symlink_and_unreadable(
    tmp_path: Path,
) -> None:
    base = _base_zone()

    bad_utf8 = tmp_path / "bad_utf8.yaml"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ZoneOverrideError):
        ZoneOverrideStore(override_path=bad_utf8, base_zone=base).load()

    as_dir = tmp_path / "dir_override.yaml"
    as_dir.mkdir()
    with pytest.raises(ZoneOverrideError):
        ZoneOverrideStore(override_path=as_dir, base_zone=base).load()

    broken_link = tmp_path / "broken_override.yaml"
    broken_link.symlink_to(tmp_path / "missing.yaml")
    broken_store = ZoneOverrideStore(override_path=broken_link, base_zone=base)
    assert broken_store.is_active() is True
    with pytest.raises(ZoneOverrideError):
        broken_store.load()

    unreadable = tmp_path / "unreadable.yaml"
    unreadable.write_text("protected_zone: {}\n", encoding="utf-8")
    os.chmod(unreadable, 0o000)
    try:
        # Only assert when not running as root (root bypasses mode 000).
        if os.geteuid() != 0:
            with pytest.raises(ZoneOverrideError):
                ZoneOverrideStore(override_path=unreadable, base_zone=base).load()
    finally:
        os.chmod(unreadable, 0o600)


def test_load_config_and_load_config_with_base_auto_layer_override(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(_CLI_BASE_CONFIG_YAML, encoding="utf-8")
    base_bytes = config_file.read_bytes()

    effective, base, active = load_config_with_base(config_file)
    assert active is False
    assert effective == base
    assert base.protected_zone.normalized is False

    store = ZoneOverrideStore(
        override_path=tmp_path / "zone_override.yaml",
        base_zone=base.protected_zone,
    )
    saved_zone = store.save(
        [
            {"x": 0.5, "y": 0.5},
            {"x": 0.9, "y": 0.5},
            {"x": 0.9, "y": 0.9},
            {"x": 0.5, "y": 0.9},
        ]
    )

    effective2, base2, active2 = load_config_with_base(config_file)
    assert active2 is True
    assert effective2.protected_zone == saved_zone
    assert base2.protected_zone.normalized is False
    assert load_config(config_file).protected_zone == saved_zone
    assert load_config(config_file, apply_override=False).protected_zone == base2.protected_zone
    assert config_file.read_bytes() == base_bytes

    # Corrupt override fails loudly on default load, but apply_override=False still loads base.
    (tmp_path / "zone_override.yaml").write_text(
        "protected_zone: [bad: secret-config-value\n", encoding="utf-8"
    )
    with pytest.raises(ZoneOverrideError) as exc_info:
        load_config(config_file)
    assert "secret-config-value" not in str(exc_info.value)
    assert load_config(config_file, apply_override=False).protected_zone == base2.protected_zone


def test_cli_replay_snapshot_and_run_auto_layer_zone_override_and_fail_on_corrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(_CLI_BASE_CONFIG_YAML, encoding="utf-8")
    base_bytes = config_file.read_bytes()

    # Override covers bottom-right quadrant [0.5..1.0, 0.5..1.0] (base covers top-left 20x20).
    override_path = tmp_path / "zone_override.yaml"
    ZoneOverrideStore(override_path=override_path, base_zone=_base_zone()).save(
        [
            {"x": 0.5, "y": 0.5},
            {"x": 1.0, "y": 0.5},
            {"x": 1.0, "y": 1.0},
            {"x": 0.5, "y": 1.0},
        ]
    )

    bird_bottom_right = Detection(
        label="bird",
        confidence=0.95,
        box=BoundingBox(x1=110.0, y1=80.0, x2=130.0, y2=100.0),
    )

    # 1. replay on a 160x120 image triggers because override covers (120, 90).
    img_path = tmp_path / "frame.png"
    assert cv2.imwrite(str(img_path), np.zeros((120, 160, 3), dtype=np.uint8))
    monkeypatch.setattr(
        "anti_bird.cli._build_detector",
        lambda _cfg: ScriptedDetector({0: (bird_bottom_right,)}),
    )
    runner = CliRunner()
    replay_res = runner.invoke(app, ["replay", str(img_path), "--config", str(config_file)])
    assert replay_res.exit_code == 0, replay_res.output
    assert "Pulses fired: 1" in replay_res.output
    assert "triggered: 1" in replay_res.output

    # 2. snapshot draws the normalized override polygon (y=60, x=120 painted; y=0, x=10 untouched).
    class _OneFrameCap:
        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, np.ndarray[tuple[int, ...], np.dtype[np.uint8]]]:
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    def _fake_rtsp(
        config: AppConfig,
        endpoint: RtspEndpoint,
        clock: Clock,
        stop_event: threading.Event,
        on_error: StreamErrorCallback,
    ) -> RtspFrameSource:
        return RtspFrameSource(
            endpoint=endpoint,
            config=config.camera,
            clock=clock,
            capture_factory=lambda _url: _OneFrameCap(),
            stop_event=stop_event,
            on_error=on_error,
        )

    monkeypatch.setenv("RTSP_USERNAME", "user")
    monkeypatch.setenv("RTSP_PASSWORD", "pw")
    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _fake_rtsp)
    snap_out = tmp_path / "snap.png"
    snap_res = runner.invoke(
        app, ["snapshot", "--config", str(config_file), "--output", str(snap_out)]
    )
    assert snap_res.exit_code == 0, snap_res.output
    saved_img = cv2.imread(str(snap_out))
    assert saved_img is not None
    assert np.any(saved_img[60, 120] != 0)
    assert np.array_equal(saved_img[0, 10], np.array([0, 0, 0], dtype=np.uint8))

    # 3. run --dry-run processes one frame and triggers using the override zone.
    class _OneFrameSource:
        def frames(self) -> Iterator[Frame]:
            yield Frame(
                image=np.zeros((120, 160, 3), dtype=np.uint8),
                timestamp=datetime(2026, 12, 29, 10, 0, 0).astimezone(),
                monotonic_time=0.0,
                sequence=0,
            )

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        lambda _config, _endpoint, _clock, _stop_event, _on_error: _OneFrameSource(),
    )
    run_res = runner.invoke(app, ["run", "--config", str(config_file), "--dry-run"])
    assert run_res.exit_code == 0, run_res.output
    assert "Pulses fired: 1" in run_res.output
    assert config_file.read_bytes() == base_bytes

    # 4. Corrupt override fails loudly with exit code 1 across all three commands without leaking.
    override_path.write_text("protected_zone: [bad: cli-override-secret\n", encoding="utf-8")
    for args in (
        ["replay", str(img_path), "--config", str(config_file)],
        ["snapshot", "--config", str(config_file), "--output", str(snap_out)],
        ["run", "--config", str(config_file), "--dry-run"],
    ):
        failed = runner.invoke(app, args)
        assert failed.exit_code == 1, args
        assert "Zone Override" in failed.output
        assert "cli-override-secret" not in failed.output


def test_normalized_polygon_in_annotate_motion_and_policy() -> None:
    norm_zone = Polygon(
        vertices=(
            Point(x=0.5, y=0.5),
            Point(x=1.0, y=0.5),
            Point(x=1.0, y=1.0),
            Point(x=0.5, y=1.0),
        ),
        normalized=True,
    )

    # annotate_frame renders normalized polygon in bottom-right quadrant of 160x120.
    blank = np.zeros((120, 160, 3), dtype=np.uint8)
    annotated = annotate_frame(blank, norm_zone)
    assert np.any(annotated[60, 120] != 0)  # top edge y=60, x=120
    assert np.array_equal(annotated[10, 10], np.array([0, 0, 0], dtype=np.uint8))

    # ProtectedZoneMotionGate ignores motion in top-left and triggers on motion in bottom-right.
    gate = ProtectedZoneMotionGate(
        config=MotionGateConfig(enabled=True, heartbeat_seconds=100.0, blur_kernel_size=1),
        zone=norm_zone,
    )
    base_time = datetime(2026, 12, 29, 10, 0, 0)
    f0 = Frame(image=blank.copy(), timestamp=base_time, monotonic_time=0.0, sequence=0)
    f1_img = blank.copy()
    f1_img[5:40, 5:40, :] = 255  # top-left (outside normalized zone)
    f1 = Frame(image=f1_img, timestamp=base_time, monotonic_time=1.0, sequence=1)
    f2_img = f1_img.copy()
    f2_img[70:110, 90:140, :] = 255  # bottom-right (inside normalized zone)
    f2 = Frame(image=f2_img, timestamp=base_time, monotonic_time=2.0, sequence=2)
    assert gate.should_run_detector(f0) is True
    assert gate.should_run_detector(f1) is False
    assert gate.should_run_detector(f2) is True

    # TriggerPolicy requires frame_size for normalized zones and matches pixel box centers.
    config = AppConfig(
        protected_zone=ProtectedZoneConfig(
            normalized=True,
            vertices=tuple(PointConfig(x=v.x, y=v.y) for v in norm_zone.vertices),
        ),
        confirmed_presence=ConfirmedPresenceConfig(min_detections=1, window_seconds=5.0),
        active_window=ActiveWindowConfig.model_validate({"start": "00:00", "end": "00:00"}),
        cooldown_seconds=0.0,
        max_activations_per_hour=5,
        pulse=PulseConfig(
            min_on_seconds=3.0,
            max_on_seconds=4.0,
            min_off_seconds=3.0,
            max_off_seconds=4.0,
            min_segments=1,
            max_segments=1,
        ),
    )
    clock = VirtualClock(start_wall=base_time, start_monotonic=0.0)
    policy = TriggerPolicy(config=config, clock=clock)
    bird = Detection(
        label="bird",
        confidence=0.9,
        box=BoundingBox(x1=110.0, y1=80.0, x2=130.0, y2=100.0),
    )

    with pytest.raises(ValueError, match="frame_size"):
        policy.evaluate((bird,))

    decision = policy.evaluate((bird,), frame_size=(160, 120))
    assert decision.kind is DecisionKind.TRIGGERED
