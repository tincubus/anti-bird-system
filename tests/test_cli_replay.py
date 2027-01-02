from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from anti_bird.adapters.local_media_source import LocalMediaSource
from anti_bird.cli import app
from anti_bird.domain import BoundingBox, Detection
from tests.fakes import ScriptedDetector, VirtualClock
from tests.onnx_helpers import write_constant_yolo_model

_VALID_CONFIG_YAML = """
protected_zone:
  vertices:
    - { x: 0, y: 0 }
    - { x: 100, y: 0 }
    - { x: 100, y: 100 }
    - { x: 0, y: 100 }
confirmed_presence:
  min_detections: 3
  window_seconds: 5.0
active_window:
  start: "00:00"
  end: "00:00"
cooldown_seconds: 60.0
max_activations_per_hour: 10
pulse:
  min_on_seconds: 3.0
  max_on_seconds: 5.0
  min_off_seconds: 3.0
  max_off_seconds: 4.5
  min_segments: 1
  max_segments: 2
""".lstrip()


def _write_config(tmp_path: Path, content: str = _VALID_CONFIG_YAML) -> Path:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(content, encoding="utf-8")
    return config_file


def _write_solid_image(path: Path, blue_value: int, width: int = 32, height: int = 24) -> None:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = blue_value
    assert cv2.imwrite(str(path), image)


def _write_synthetic_video(path: Path, frame_count: int = 5, fps: float = 5.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")  # type: ignore[attr-defined]
    writer = cv2.VideoWriter(str(path), fourcc, fps, (32, 24))
    assert writer.isOpened()
    try:
        for index in range(frame_count):
            frame = np.full((24, 32, 3), index * 30, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_cli_replay_processes_image_directory_and_prints_summary(tmp_path: Path) -> None:
    media_dir = tmp_path / "frames"
    media_dir.mkdir()
    _write_solid_image(media_dir / "b_frame.png", 20)
    _write_solid_image(media_dir / "a_frame.jpg", 10)
    _write_solid_image(media_dir / "c_frame.BMP", 30)
    (media_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    config_file = _write_config(tmp_path)

    result = CliRunner().invoke(
        app, ["replay", str(media_dir), "--config", str(config_file), "--frame-interval", "0.5"]
    )

    assert result.exit_code == 0, result.output
    assert "Frames processed: 3" in result.output
    assert "Pulses fired: 0" in result.output
    assert "dry-run" in result.output
    assert "skipped_no_motion: 2" in result.output
    assert "no_bird: 1" in result.output


def test_cli_replay_processes_synthetic_video(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.avi"
    _write_synthetic_video(video_path, frame_count=4, fps=4.0)
    config_file = _write_config(tmp_path)

    result = CliRunner().invoke(app, ["replay", str(video_path), "--config", str(config_file)])

    assert result.exit_code == 0, result.output
    assert "Frames processed: 4" in result.output
    assert "Pulses fired: 0" in result.output
    assert "no_bird: 4" in result.output


def test_cli_replay_processes_single_image(tmp_path: Path) -> None:
    image_path = tmp_path / "single.png"
    _write_solid_image(image_path, 40)
    config_file = _write_config(tmp_path)

    result = CliRunner().invoke(app, ["replay", str(image_path), "--config", str(config_file)])

    assert result.exit_code == 0, result.output
    assert "Frames processed: 1" in result.output
    assert "no_bird: 1" in result.output


def test_cli_replay_exits_nonzero_for_missing_path_empty_dir_and_bad_config(
    tmp_path: Path,
) -> None:
    config_file = _write_config(tmp_path)
    runner = CliRunner()

    missing = runner.invoke(
        app, ["replay", str(tmp_path / "missing.avi"), "--config", str(config_file)]
    )
    assert missing.exit_code != 0
    assert "not found" in missing.output.lower()

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    empty = runner.invoke(app, ["replay", str(empty_dir), "--config", str(config_file)])
    assert empty.exit_code != 0
    assert "no supported image" in empty.output.lower()

    media_dir = tmp_path / "one"
    media_dir.mkdir()
    _write_solid_image(media_dir / "img.png", 10)
    secret_value = "super-secret-value"
    bad_config = _write_config(tmp_path, _VALID_CONFIG_YAML + f'tapo_password: "{secret_value}"\n')
    bad = runner.invoke(app, ["replay", str(media_dir), "--config", str(bad_config)])
    assert bad.exit_code != 0
    assert "tapo_password" in bad.output
    assert secret_value not in bad.output


def test_cli_replay_exits_nonzero_for_corrupt_media_config_dir_and_bad_interval(
    tmp_path: Path,
) -> None:
    config_file = _write_config(tmp_path)
    runner = CliRunner()

    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not-a-valid-png")
    img_result = runner.invoke(app, ["replay", str(corrupt_img), "--config", str(config_file)])
    assert img_result.exit_code != 0
    assert "unable to read image" in img_result.output.lower()

    corrupt_video = tmp_path / "corrupt.avi"
    corrupt_video.write_bytes(b"not-a-valid-video")
    vid_result = runner.invoke(app, ["replay", str(corrupt_video), "--config", str(config_file)])
    assert vid_result.exit_code != 0
    assert "unable to open video" in vid_result.output.lower()

    dir_config = tmp_path / "config_dir"
    dir_config.mkdir()
    cfg_result = runner.invoke(app, ["replay", str(corrupt_img), "--config", str(dir_config)])
    assert cfg_result.exit_code != 0
    assert "error:" in cfg_result.output.lower()

    media_dir = tmp_path / "valid_dir"
    media_dir.mkdir()
    _write_solid_image(media_dir / "img.png", 10)
    for bad_interval in ("0", "nan", "inf"):
        bad_iv = runner.invoke(
            app,
            [
                "replay",
                str(media_dir),
                "--config",
                str(config_file),
                "--frame-interval",
                bad_interval,
            ],
        )
        assert bad_iv.exit_code in (1, 2)
        assert bad_iv.output.strip() != ""


@pytest.mark.parametrize(
    "bad_yaml",
    [
        'tapo_password: "super-secret-value\n',
        "tapo_password: super-secret-value: oops\n",
        "tapo_password: *super-secret-value\n",
        "tapo_password: !super-secret-value\n",
        "tapo_password: !super-secret!foo bar\n",
        "tapo_password: !!int super-secret-value\n",
        "tapo_password: !!float super-secret-value\n",
        "tapo_password: !!bool super-secret-value\n",
        "tapo_password: !!timestamp super-secret-value\n",
    ],
)
def test_cli_replay_redacts_secrets_in_yaml_syntax_errors(
    tmp_path: Path,
    bad_yaml: str,
) -> None:
    media_dir = tmp_path / "one"
    media_dir.mkdir()
    _write_solid_image(media_dir / "img.png", 10)
    bad_config = _write_config(tmp_path, _VALID_CONFIG_YAML + bad_yaml)

    result = CliRunner().invoke(app, ["replay", str(media_dir), "--config", str(bad_config)])

    assert result.exit_code == 1
    assert "error:" in result.output.lower()
    assert "super-secret" not in result.output.lower()


def test_local_media_source_sorts_images_deterministically_and_advances_timestamps(
    tmp_path: Path,
) -> None:
    media_dir = tmp_path / "ordered"
    media_dir.mkdir()
    _write_solid_image(media_dir / "02.png", 200)
    _write_solid_image(media_dir / "01.png", 50)
    _write_solid_image(media_dir / "03.png", 125)
    clock = VirtualClock(start_wall=datetime(2026, 12, 29, 9, 0, 0), start_monotonic=10.0)

    source = LocalMediaSource(media_dir, clock=clock, frame_interval_seconds=2.0)
    try:
        frames = list(source.frames())
    finally:
        source.close()

    assert [frame.sequence for frame in frames] == [0, 1, 2]
    assert [frame.monotonic_time for frame in frames] == [10.0, 12.0, 14.0]
    assert [frame.timestamp for frame in frames] == [
        datetime(2026, 12, 29, 9, 0, 0),
        datetime(2026, 12, 29, 9, 0, 2),
        datetime(2026, 12, 29, 9, 0, 4),
    ]
    assert [int(frame.image[0, 0, 0]) for frame in frames] == [50, 200, 125]


@pytest.mark.parametrize("bad_interval", [0.0, -1.0, float("nan"), float("inf")])
def test_local_media_source_rejects_invalid_frame_interval(
    tmp_path: Path,
    bad_interval: float,
) -> None:
    image_path = tmp_path / "img.png"
    _write_solid_image(image_path, 10)
    clock = VirtualClock(start_wall=datetime(2026, 12, 29, 9, 0, 0), start_monotonic=0.0)

    with pytest.raises(ValueError, match="frame_interval_seconds"):
        LocalMediaSource(image_path, clock=clock, frame_interval_seconds=bad_interval)


@pytest.mark.parametrize("reported_fps", [0.0, -5.0, float("nan"), float("inf")])
def test_local_media_source_falls_back_to_one_second_for_invalid_video_fps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reported_fps: float,
) -> None:
    video_path = tmp_path / "weird_fps.avi"
    video_path.write_bytes(b"placeholder")
    dummy_frame = np.zeros((4, 4, 3), dtype=np.uint8)

    class _FakeCapture:
        def __init__(self) -> None:
            self._remaining = 2
            self.released = False

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def get(self, _prop: int) -> float:
            return reported_fps

        def read(self) -> tuple[bool, np.ndarray[tuple[int, ...], np.dtype[np.uint8]]]:
            if self._remaining <= 0:
                return False, dummy_frame
            self._remaining -= 1
            return True, dummy_frame

        def release(self) -> None:
            self.released = True

    fake_cap = _FakeCapture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: fake_cap)
    clock = VirtualClock(start_wall=datetime(2026, 12, 29, 9, 0, 0), start_monotonic=5.0)

    source = LocalMediaSource(video_path, clock=clock)
    try:
        frames = list(source.frames())
    finally:
        source.close()

    assert fake_cap.released is True
    assert [frame.monotonic_time for frame in frames] == [5.0, 6.0]


def test_local_media_source_uses_video_fps_spacing_when_interval_omitted(
    tmp_path: Path,
) -> None:
    video_path = tmp_path / "fps_test.avi"
    _write_synthetic_video(video_path, frame_count=3, fps=2.0)
    clock = VirtualClock(start_wall=datetime(2026, 12, 29, 9, 0, 0), start_monotonic=5.0)

    source = LocalMediaSource(video_path, clock=clock)
    try:
        frames = list(source.frames())
    finally:
        source.close()

    assert len(frames) == 3
    assert [frame.monotonic_time for frame in frames] == [5.0, 5.5, 6.0]


def test_cli_replay_safety_veto_and_no_veto_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    media_dir = tmp_path / "veto_frames"
    media_dir.mkdir()
    for index in range(3):
        _write_solid_image(media_dir / f"frame_{index}.png", 20 + index)

    yaml_content = (
        _VALID_CONFIG_YAML
        + "safety_veto:\n  enabled: true\nmotion_gate:\n  enabled: false\n"
    )
    config_file = _write_config(tmp_path, yaml_content)
    bird = Detection(
        label="bird",
        confidence=0.9,
        box=BoundingBox(x1=45.0, y1=45.0, x2=55.0, y2=55.0),
    )
    outside_person = Detection(
        label="person",
        confidence=0.95,
        box=BoundingBox(x1=200.0, y1=200.0, x2=240.0, y2=260.0),
    )
    monkeypatch.setattr(
        "anti_bird.cli._build_detector",
        lambda _config: ScriptedDetector(
            {
                0: (bird,),
                1: (bird,),
                2: (bird, outside_person),
            }
        ),
    )
    runner = CliRunner()

    vetoed = runner.invoke(
        app,
        ["replay", str(media_dir), "--config", str(config_file), "--frame-interval", "1.0"],
    )
    assert vetoed.exit_code == 0, vetoed.output
    assert "Safety Veto: enabled\n" in vetoed.output
    assert "Pulses fired: 0" in vetoed.output
    assert "unconfirmed_presence: 2" in vetoed.output
    assert "safety_veto: 1" in vetoed.output

    overridden = runner.invoke(
        app,
        [
            "replay",
            str(media_dir),
            "--config",
            str(config_file),
            "--frame-interval",
            "1.0",
            "--no-veto",
        ],
    )
    assert overridden.exit_code == 0, overridden.output
    assert "Safety Veto: disabled (--no-veto)\n" in overridden.output
    assert "Pulses fired: 1" in overridden.output
    assert "unconfirmed_presence: 2" in overridden.output
    assert "triggered: 1" in overridden.output
    assert config_file.read_text(encoding="utf-8") == yaml_content

    disabled_config = _write_config(
        tmp_path,
        _VALID_CONFIG_YAML
        + "safety_veto:\n  enabled: false\nmotion_gate:\n  enabled: false\n",
    )
    disabled_run = runner.invoke(
        app,
        ["replay", str(media_dir), "--config", str(disabled_config), "--frame-interval", "1.0"],
    )
    assert disabled_run.exit_code == 0, disabled_run.output
    assert "Safety Veto: disabled\n" in disabled_run.output
    assert "--no-veto" not in disabled_run.output
    assert "Pulses fired: 1" in disabled_run.output
    assert "triggered: 1" in disabled_run.output


def test_cli_replay_runs_real_onnx_model_and_triggers_deterrence_pulse(tmp_path: Path) -> None:
    media_dir = tmp_path / "frames"
    media_dir.mkdir()
    for index in range(3):
        _write_solid_image(media_dir / f"frame_{index}.png", 20 + index, width=64, height=64)

    # Custom class map: class 0="human", class 2="sparrow" (inside Protected Zone [0..100, 0..100]).
    raw_out = np.zeros((1, 7, 1), dtype=np.float32)
    raw_out[0, :, 0] = [32.0, 32.0, 20.0, 20.0, 0.0, 0.0, 0.92]
    write_constant_yolo_model(tmp_path / "bird.onnx", raw_out, input_size=64)

    config_file = _write_config(
        tmp_path,
        _VALID_CONFIG_YAML
        + """
motion_gate:
  enabled: false
detector:
  model_path: bird.onnx
  input_size: 64
  confidence_threshold: 0.5
  bird_class_ids:
    2: sparrow
  veto_class_ids:
    0: human
""",
    )

    result = CliRunner().invoke(
        app,
        ["replay", str(media_dir), "--config", str(config_file), "--frame-interval", "1.0"],
    )

    assert result.exit_code == 0, result.output
    assert "Frames processed: 3" in result.output
    assert "Pulses fired: 1" in result.output
    assert "unconfirmed_presence: 2" in result.output
    assert "triggered: 1" in result.output


def test_cli_replay_real_onnx_model_enforces_safety_veto_and_no_veto_override(
    tmp_path: Path,
) -> None:
    media_dir = tmp_path / "frames"
    media_dir.mkdir()
    for index in range(3):
        _write_solid_image(media_dir / f"frame_{index}.png", 10 + index, width=64, height=64)

    # Identical overlapping box for both bird (class 0) and person (class 1).
    raw_out = np.zeros((1, 6, 2), dtype=np.float32)
    raw_out[0, :, 0] = [32.0, 32.0, 20.0, 20.0, 0.95, 0.0]
    raw_out[0, :, 1] = [32.0, 32.0, 20.0, 20.0, 0.0, 0.85]
    write_constant_yolo_model(tmp_path / "bird_and_person.onnx", raw_out, input_size=64)

    config_file = _write_config(
        tmp_path,
        _VALID_CONFIG_YAML
        + """
motion_gate:
  enabled: false
detector:
  model_path: bird_and_person.onnx
  input_size: 64
  confidence_threshold: 0.5
  iou_threshold: 0.45
  bird_class_ids:
    0: bird
  veto_class_ids:
    1: person
""",
    )
    runner = CliRunner()

    vetoed = runner.invoke(
        app,
        ["replay", str(media_dir), "--config", str(config_file), "--frame-interval", "1.0"],
    )
    assert vetoed.exit_code == 0, vetoed.output
    assert "Pulses fired: 0" in vetoed.output
    assert "unconfirmed_presence: 2" in vetoed.output
    assert "safety_veto: 1" in vetoed.output

    overridden = runner.invoke(
        app,
        [
            "replay",
            str(media_dir),
            "--config",
            str(config_file),
            "--frame-interval",
            "1.0",
            "--no-veto",
        ],
    )
    assert overridden.exit_code == 0, overridden.output
    assert "Pulses fired: 1" in overridden.output
    assert "triggered: 1" in overridden.output


def test_cli_replay_exits_cleanly_for_missing_and_corrupt_onnx_model(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.png"
    _write_solid_image(image_path, 40, width=64, height=64)
    runner = CliRunner()

    missing_cfg = _write_config(
        tmp_path,
        _VALID_CONFIG_YAML + "detector:\n  model_path: does_not_exist.onnx\n",
    )
    missing = runner.invoke(app, ["replay", str(image_path), "--config", str(missing_cfg)])
    assert missing.exit_code == 1
    assert "error:" in missing.output.lower()
    assert "not found" in missing.output.lower()
    assert "Traceback" not in missing.output

    corrupt_path = tmp_path / "corrupt.onnx"
    corrupt_path.write_bytes(b"corrupt-onnx-bytes")
    corrupt_cfg = _write_config(
        tmp_path,
        _VALID_CONFIG_YAML + "detector:\n  model_path: corrupt.onnx\n",
    )
    corrupt = runner.invoke(app, ["replay", str(image_path), "--config", str(corrupt_cfg)])
    assert corrupt.exit_code == 1
    assert "error:" in corrupt.output.lower()
    assert "unable to load onnx model" in corrupt.output.lower()
    assert "Traceback" not in corrupt.output


def test_cli_replay_training_samples_status_and_uncertain_harvest(tmp_path: Path) -> None:
    image_path = tmp_path / "frame.png"
    _write_solid_image(image_path, 60, width=64, height=64)
    runner = CliRunner()

    default_cfg = _write_config(tmp_path)
    default_res = runner.invoke(app, ["replay", str(image_path), "--config", str(default_cfg)])
    assert default_res.exit_code == 0, default_res.output
    assert "Training samples: disabled" in default_res.output
    assert not (tmp_path / "training_samples").exists()

    # Model emits one uncertain bird at score 0.20 (below threshold 0.50, above floor 0.15).
    raw_out = np.zeros((1, 6, 1), dtype=np.float32)
    raw_out[0, :, 0] = [32.0, 32.0, 20.0, 20.0, 0.20, 0.0]
    model_path = write_constant_yolo_model(tmp_path / "uncertain.onnx", raw_out, input_size=64)
    sample_dir = tmp_path / "harvested"
    enabled_cfg = tmp_path / "enabled.yaml"
    enabled_cfg.write_text(
        _VALID_CONFIG_YAML
        + f"""detector:
  model_path: {model_path.name}
  input_size: 64
  confidence_threshold: 0.5
  bird_class_ids:
    0: bird
  veto_class_ids:
    1: person
training_samples:
  enabled: true
  directory: {sample_dir.name}
  uncertain_min_confidence: 0.15
  uncertain_cooldown_seconds: 30.0
""",
        encoding="utf-8",
    )

    enabled_res = runner.invoke(app, ["replay", str(image_path), "--config", str(enabled_cfg)])
    assert enabled_res.exit_code == 0, enabled_res.output
    assert f"Training samples: enabled ({sample_dir.resolve()})" in enabled_res.output
    assert "Pulses fired: 0" in enabled_res.output
    assert "no_bird: 1" in enabled_res.output
    assert len(list(sample_dir.glob("*.jpg"))) == 1
    assert len(list(sample_dir.glob("*.txt"))) == 1
    assert len(list(sample_dir.glob("*.json"))) == 1

