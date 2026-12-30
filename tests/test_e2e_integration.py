"""End-to-end integration smoke tests across all CLI subcommands and deployment assets."""

from __future__ import annotations

import ipaddress
import json
import re
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from typer.testing import CliRunner

from anti_bird.adapters.rtsp_source import RtspFrameSource, StreamErrorCallback
from anti_bird.adapters.tapo_actuator import (
    DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
    TapoDeterrentActuator,
    TapoDeviceProtocol,
)
from anti_bird.cli import app
from anti_bird.config import AppConfig, load_config
from anti_bird.ports import Clock, DeterrentActuator
from anti_bird.secrets import RtspEndpoint, TapoCredentials
from tests.onnx_helpers import write_constant_yolo_model

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FORBIDDEN_PACKAGES = ("torch", "ultralytics", "onnxruntime-gpu", "opencv-python")
_FORBIDDEN_SECRET_KEYS = frozenset(
    {
        "password",
        "passwd",
        "pass",
        "pwd",
        "username",
        "user",
        "secret",
        "token",
        "api_key",
        "apikey",
        "rtsp_url",
        "credentials",
        "rtsp_password",
        "rtsp_username",
        "tapo_password",
        "tapo_username",
    }
)


def _make_coco_yolo_output(*, include_person: bool) -> NDArray[np.float32]:
    """Build canonical Ultralytics (1, 84, N) output for a 160x120 frame letterboxed to 160x160."""
    # 160x120 letterboxed into 160x160 has scale=1.0, pad_left=0, pad_top=20.
    num_anchors = 2 if include_person else 1
    output = np.zeros((1, 84, num_anchors), dtype=np.float32)
    # Anchor 0: bird (COCO class 14) at original frame box (30, 30, 70, 70) -> inside zone.
    output[0, 0:4, 0] = [50.0, 70.0, 40.0, 40.0]
    output[0, 4 + 14, 0] = 0.92
    if include_person:
        # Anchor 1: person (COCO class 0) at original frame box (120, 80, 150, 115) -> outside.
        output[0, 0:4, 1] = [135.0, 117.5, 30.0, 35.0]
        output[0, 4 + 0, 1] = 0.95
    return output


def _make_motion_frame(step: int) -> NDArray[np.uint8]:
    """Generate 160x120 BGR frames that alternate brightness inside the Protected Zone."""
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    fill = 210 if step % 2 == 1 else 15
    image[25:75, 25:95, :] = fill
    return image


def _write_e2e_config(
    tmp_path: Path,
    *,
    model_path: Path,
    log_path: Path,
    snapshots_enabled: bool,
    snapshot_dir: Path,
) -> Path:
    config_text = f"""
protected_zone:
  vertices:
    - {{ x: 20, y: 20 }}
    - {{ x: 100, y: 20 }}
    - {{ x: 100, y: 80 }}
    - {{ x: 20, y: 80 }}
confirmed_presence:
  min_detections: 2
  window_seconds: 10.0
active_window:
  start: "00:00"
  end: "00:00"
cooldown_seconds: 60.0
max_activations_per_hour: 10
pulse:
  min_on_seconds: 3.0
  max_on_seconds: 3.5
  min_off_seconds: 3.0
  max_off_seconds: 3.5
  min_segments: 1
  max_segments: 1
camera:
  host: "192.168.1.50"
  port: 554
  stream_path: "stream2"
  sample_fps: 25.0
detector:
  model_path: "{model_path}"
  input_size: 160
  confidence_threshold: 0.25
  iou_threshold: 0.45
  bird_class_ids:
    14: bird
  veto_class_ids:
    0: person
    15: cat
    16: dog
safety_veto:
  enabled: true
  veto_labels:
    - person
    - cat
    - dog
motion_gate:
  enabled: true
  diff_threshold: 10.0
  min_changed_ratio: 0.01
  heartbeat_seconds: 5.0
  blur_kernel_size: 3
actuator:
  tapo_host: "192.168.1.60"
  min_segment_seconds: 3.0
  hard_max_on_seconds: 15.0
observability:
  log_path: "{log_path}"
  log_max_bytes: 1048576
  log_backup_count: 2
  snapshots:
    enabled: {"true" if snapshots_enabled else "false"}
    directory: "{snapshot_dir}"
    max_age_days: 7.0
    max_total_mb: 50.0
    jpeg_quality: 85
""".lstrip()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_text, encoding="utf-8")
    return config_path


def _read_jsonl(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def _forbid_tapo_creation(_cfg: AppConfig, _creds: TapoCredentials) -> DeterrentActuator:
    raise AssertionError("Tapo actuator must not be created during --dry-run.")


class _AlternatingMotionCapture:
    """Fake VideoCaptureProtocol emitting alternating motion frames until stopped."""

    def __init__(self, stop_event: threading.Event) -> None:
        self._stop_event = stop_event
        self._index = 0
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return True

    def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
        if self._stop_event.is_set():
            return False, None
        frame = _make_motion_frame(self._index)
        self._index += 1
        self._stop_event.wait(0.015)
        return True, frame

    def release(self) -> None:
        self.released = True


class _FakeTapoDevice:
    """Fake TapoDeviceProtocol recording relay transitions without network I/O."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.turned_on_count = 0
        self.turned_off_count = 0
        self.pulse_completed = threading.Event()

    async def update(self) -> None:
        self.events.append("update")

    async def turn_on(self) -> dict[str, object]:
        self.events.append("turn_on")
        self.turned_on_count += 1
        return {}

    async def turn_off(self) -> dict[str, object]:
        self.events.append("turn_off")
        self.turned_off_count += 1
        if self.turned_on_count > 0:
            self.pulse_completed.set()
        return {}

    async def disconnect(self) -> None:
        self.events.append("disconnect")


def _install_fake_rtsp(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[threading.Event], list[_AlternatingMotionCapture]]:
    stop_events: list[threading.Event] = []
    captures: list[_AlternatingMotionCapture] = []

    def _build_source(
        config: AppConfig,
        endpoint: RtspEndpoint,
        clock: Clock,
        stop_event: threading.Event,
        on_error: StreamErrorCallback,
    ) -> RtspFrameSource:
        stop_events.append(stop_event)
        capture = _AlternatingMotionCapture(stop_event)
        captures.append(capture)
        return RtspFrameSource(
            endpoint=endpoint,
            config=config.camera,
            clock=clock,
            capture_factory=lambda _url: capture,
            stop_event=stop_event,
            on_error=on_error,
        )

    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _build_source)
    return stop_events, captures


def _install_fake_tapo(
    monkeypatch: pytest.MonkeyPatch,
    device: _FakeTapoDevice,
) -> list[TapoCredentials]:
    seen_creds: list[TapoCredentials] = []

    async def _device_factory(_host: str, _creds: TapoCredentials) -> TapoDeviceProtocol:
        return device

    async def _instant_sleep(_seconds: float) -> None:
        return None

    def _build_tapo(config: AppConfig, credentials: TapoCredentials) -> DeterrentActuator:
        assert config.actuator.tapo_host is not None
        seen_creds.append(credentials)
        return TapoDeterrentActuator(
            host=config.actuator.tapo_host,
            credentials=credentials,
            config=config.actuator,
            device_factory=_device_factory,
            sleep=_instant_sleep,
        )

    monkeypatch.setattr("anti_bird.cli._build_tapo_actuator", _build_tapo)
    return seen_creds


def _run_with_watcher(
    args: list[str],
    stop_events: list[threading.Event],
    predicate: Any,
    *,
    timeout_seconds: float = 10.0,
) -> Any:
    done = threading.Event()
    triggered = threading.Event()

    def _watch() -> None:
        deadline = time.monotonic() + timeout_seconds
        while not done.is_set() and time.monotonic() < deadline:
            try:
                if predicate():
                    triggered.set()
                    break
            except json.JSONDecodeError:
                pass
            time.sleep(0.01)
        for ev in stop_events:
            ev.set()

    watcher = threading.Thread(target=_watch, daemon=True)
    watcher.start()
    try:
        result = CliRunner().invoke(app, args)
    finally:
        done.set()
        watcher.join(timeout=2.0)
    assert triggered.is_set(), f"Timed out waiting for expected event. Output:\n{result.output}"
    return result


def test_e2e_replay_with_real_onnx_motion_gate_veto_and_snapshots(tmp_path: Path) -> None:
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    for step in range(3):
        assert cv2.imwrite(str(media_dir / f"frame_{step:02d}.png"), _make_motion_frame(step))

    model_path = write_constant_yolo_model(
        tmp_path / "yolo_bird_person.onnx",
        _make_coco_yolo_output(include_person=True),
        input_size=160,
    )
    runner = CliRunner()

    # Safety Veto enabled + snapshots disabled (default opt-in OFF).
    log_off = tmp_path / "logs_off" / "events.jsonl"
    snap_off = tmp_path / "snaps_off"
    cfg_off = _write_e2e_config(
        tmp_path,
        model_path=model_path,
        log_path=log_off,
        snapshots_enabled=False,
        snapshot_dir=snap_off,
    )
    vetoed = runner.invoke(
        app, ["replay", str(media_dir), "--config", str(cfg_off), "--frame-interval", "0.5"]
    )
    assert vetoed.exit_code == 0, vetoed.output
    assert "Pulses fired: 0" in vetoed.output
    assert "Snapshots: disabled (RAM-only)" in vetoed.output
    assert not snap_off.exists()
    veto_records = _read_jsonl(log_off)
    assert any(rec["event"] == "safety_veto" for rec in veto_records)
    assert all(rec["snapshot_path"] is None for rec in veto_records)

    # --no-veto + snapshots enabled (writes annotated JPEG + JSONL snapshot_path).
    log_on = tmp_path / "logs_on" / "events.jsonl"
    snap_on = tmp_path / "snaps_on"
    cfg_on = _write_e2e_config(
        tmp_path,
        model_path=model_path,
        log_path=log_on,
        snapshots_enabled=True,
        snapshot_dir=snap_on,
    )
    triggered = runner.invoke(
        app,
        [
            "replay",
            str(media_dir),
            "--config",
            str(cfg_on),
            "--frame-interval",
            "0.5",
            "--no-veto",
        ],
    )
    assert triggered.exit_code == 0, triggered.output
    assert "Safety Veto: disabled (--no-veto)" in triggered.output
    assert "Pulses fired: 1" in triggered.output
    trigger_records = [rec for rec in _read_jsonl(log_on) if rec["event"] == "trigger"]
    assert len(trigger_records) == 1
    snap_path = Path(trigger_records[0]["snapshot_path"])
    assert snap_path.is_file()
    assert snap_path.parent == snap_on.resolve()
    annotated = cv2.imread(str(snap_path))
    assert annotated is not None
    assert annotated.shape == (120, 160, 3)


def test_e2e_run_dry_run_writes_trigger_log_and_annotated_snapshot_without_tapo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RTSP_USERNAME", "cam-user")
    monkeypatch.setenv("RTSP_PASSWORD", "cam-secret-pw")
    monkeypatch.delenv("TAPO_USERNAME", raising=False)
    monkeypatch.delenv("TAPO_PASSWORD", raising=False)

    model_path = write_constant_yolo_model(
        tmp_path / "yolo_bird.onnx",
        _make_coco_yolo_output(include_person=False),
        input_size=160,
    )
    log_path = tmp_path / "logs" / "events.jsonl"
    snap_dir = tmp_path / "snapshots"
    cfg = _write_e2e_config(
        tmp_path,
        model_path=model_path,
        log_path=log_path,
        snapshots_enabled=True,
        snapshot_dir=snap_dir,
    )
    stop_events, captures = _install_fake_rtsp(monkeypatch)
    monkeypatch.setattr("anti_bird.cli._build_tapo_actuator", _forbid_tapo_creation)

    result = _run_with_watcher(
        ["run", "--config", str(cfg), "--dry-run"],
        stop_events,
        lambda: any(rec["event"] == "trigger" for rec in _read_jsonl(log_path)),
    )

    assert result.exit_code == 0, result.output
    assert "cam-secret-pw" not in result.output
    assert "dry-run" in result.output.lower()
    assert "Pulses fired: 1" in result.output
    assert captures and captures[0].released is True

    triggers = [rec for rec in _read_jsonl(log_path) if rec["event"] == "trigger"]
    assert len(triggers) == 1
    assert triggers[0]["pulse"] is not None
    assert triggers[0]["snapshot_path"] is not None
    saved = Path(triggers[0]["snapshot_path"])
    assert saved.is_file()
    assert cv2.imread(str(saved)) is not None


def test_e2e_run_live_safety_veto_suppresses_tapo_and_no_veto_fires_pulse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RTSP_USERNAME", "cam-user")
    monkeypatch.setenv("RTSP_PASSWORD", "cam-secret-live")
    monkeypatch.setenv("TAPO_USERNAME", "tapo@example.com")
    monkeypatch.setenv("TAPO_PASSWORD", "tapo-secret-live")

    model_path = write_constant_yolo_model(
        tmp_path / "yolo_bird_person_live.onnx",
        _make_coco_yolo_output(include_person=True),
        input_size=160,
    )

    # 1. With Safety Veto active: person outside zone vetoes pulse and writes snapshot.
    veto_log = tmp_path / "veto" / "events.jsonl"
    veto_snaps = tmp_path / "veto_snaps"
    veto_cfg = _write_e2e_config(
        tmp_path,
        model_path=model_path,
        log_path=veto_log,
        snapshots_enabled=True,
        snapshot_dir=veto_snaps,
    )
    veto_device = _FakeTapoDevice()
    veto_stops, veto_caps = _install_fake_rtsp(monkeypatch)
    _install_fake_tapo(monkeypatch, veto_device)

    veto_res = _run_with_watcher(
        ["run", "--config", str(veto_cfg)],
        veto_stops,
        lambda: any(rec["event"] == "safety_veto" for rec in _read_jsonl(veto_log)),
    )
    assert veto_res.exit_code == 0, veto_res.output
    assert "cam-secret-live" not in veto_res.output
    assert "tapo-secret-live" not in veto_res.output
    veto_log_text = veto_log.read_text(encoding="utf-8")
    assert "cam-secret-live" not in veto_log_text
    assert "tapo-secret-live" not in veto_log_text
    assert veto_device.turned_on_count == 0
    assert veto_device.turned_off_count >= 2  # startup_safe_off + shutdown_off
    assert veto_device.events[0] == "turn_off"
    assert veto_device.events[-2:] == ["turn_off", "disconnect"]
    assert veto_caps and veto_caps[0].released is True
    veto_recs = [rec for rec in _read_jsonl(veto_log) if rec["event"] == "safety_veto"]
    assert veto_recs
    assert Path(veto_recs[0]["snapshot_path"]).is_file()

    # 2. With --no-veto: bypasses Safety Veto and fires a bounded pulse on fake Tapo plug.
    live_log = tmp_path / "live" / "events.jsonl"
    live_snaps = tmp_path / "live_snaps"
    live_cfg = _write_e2e_config(
        tmp_path,
        model_path=model_path,
        log_path=live_log,
        snapshots_enabled=True,
        snapshot_dir=live_snaps,
    )
    live_device = _FakeTapoDevice()
    live_stops, live_caps = _install_fake_rtsp(monkeypatch)
    seen_creds = _install_fake_tapo(monkeypatch, live_device)

    live_res = _run_with_watcher(
        ["run", "--config", str(live_cfg), "--no-veto"],
        live_stops,
        live_device.pulse_completed.is_set,
    )
    assert live_res.exit_code == 0, live_res.output
    assert "Safety Veto: disabled (--no-veto)" in live_res.output
    assert "Pulses fired: 1" in live_res.output
    assert "cam-secret-live" not in live_res.output
    assert "tapo-secret-live" not in live_res.output
    live_log_text = live_log.read_text(encoding="utf-8")
    assert "cam-secret-live" not in live_log_text
    assert "tapo-secret-live" not in live_log_text
    assert seen_creds and seen_creds[0].username == "tapo@example.com"
    assert live_device.turned_on_count == 1
    assert live_device.events[0] == "turn_off"
    assert live_device.events[-2:] == ["turn_off", "disconnect"]
    assert live_caps and live_caps[0].released is True
    trigger_recs = [rec for rec in _read_jsonl(live_log) if rec["event"] == "trigger"]
    assert trigger_recs
    assert Path(trigger_recs[0]["snapshot_path"]).is_file()


def test_e2e_snapshot_and_test_deterrent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RTSP_USERNAME", "snap-u")
    monkeypatch.setenv("RTSP_PASSWORD", "snap-p")
    monkeypatch.setenv("TAPO_USERNAME", "plug@example.com")
    monkeypatch.setenv("TAPO_PASSWORD", "plug-secret-p")

    model_path = write_constant_yolo_model(
        tmp_path / "model.onnx",
        _make_coco_yolo_output(include_person=False),
        input_size=160,
    )
    cfg = _write_e2e_config(
        tmp_path,
        model_path=model_path,
        log_path=tmp_path / "logs" / "events.jsonl",
        snapshots_enabled=False,
        snapshot_dir=tmp_path / "snaps",
    )
    _stops, caps = _install_fake_rtsp(monkeypatch)
    device = _FakeTapoDevice()
    _install_fake_tapo(monkeypatch, device)

    runner = CliRunner()
    out_img = tmp_path / "zone.png"
    snap_res = runner.invoke(app, ["snapshot", "--config", str(cfg), "--output", str(out_img)])
    assert snap_res.exit_code == 0, snap_res.output
    assert "snap-p" not in snap_res.output
    assert out_img.is_file()
    assert caps and caps[0].released is True
    saved = cv2.imread(str(out_img))
    assert saved is not None
    assert np.any(saved[20, 60] != 0)

    pulse_res = runner.invoke(app, ["test-deterrent", "--config", str(cfg), "--on-seconds", "3.0"])
    assert pulse_res.exit_code == 0, pulse_res.output
    assert "plug-secret-p" not in pulse_res.output
    assert device.turned_on_count == 1
    assert device.events == ["turn_off", "turn_on", "turn_off", "turn_off", "disconnect"]


def _collect_keys(node: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            keys.add(str(key).lower())
            keys.update(_collect_keys(value))
    elif isinstance(node, list):
        for item in node:
            keys.update(_collect_keys(item))
    return keys


def test_config_example_yaml_loads_cleanly_and_has_no_secrets() -> None:
    import yaml

    example_path = _REPO_ROOT / "config.example.yaml"
    config = load_config(example_path)

    assert config.camera.stream_path == "stream2"
    assert config.camera.host is not None
    assert ipaddress.ip_address(config.camera.host).is_private
    assert config.actuator.tapo_host is not None
    assert ipaddress.ip_address(config.actuator.tapo_host).is_private
    assert config.confirmed_presence.min_detections == 3
    assert config.confirmed_presence.window_seconds >= (
        config.motion_gate.heartbeat_seconds * (config.confirmed_presence.min_detections - 1)
    )
    assert config.safety_veto.enabled is True
    assert config.safety_veto.veto_labels == ("person", "cat", "dog")
    assert config.detector.bird_labels == ("bird",)
    assert config.observability.snapshots.enabled is False
    assert config.pulse.min_on_seconds >= 3.0
    assert config.pulse.min_off_seconds >= 3.0
    assert config.detector.bird_class_ids == {14: "bird"}
    assert config.detector.veto_class_ids == {0: "person", 15: "cat", 16: "dog"}
    assert str(config.detector.model_path) == "/models/yolo11n.onnx"
    assert str(config.observability.log_path) == "/data/logs/events.jsonl"
    assert str(config.observability.snapshots.directory) == "/data/snapshots"

    raw = yaml.safe_load(example_path.read_text(encoding="utf-8"))
    found_keys = _collect_keys(raw)
    assert not (found_keys & _FORBIDDEN_SECRET_KEYS)


def test_env_example_and_deployment_templates() -> None:
    env_text = (_REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for var in ("RTSP_USERNAME=", "RTSP_PASSWORD=", "TAPO_USERNAME=", "TAPO_PASSWORD="):
        assert var in env_text
    assert re.search(r"^#\s*RTSP_URL=", env_text, flags=re.MULTILINE)
    assert "chmod 600" in env_text

    unit_text = (_REPO_ROOT / "deploy" / "systemd" / "anti-bird.service").read_text(
        encoding="utf-8"
    )
    for directive in (
        "Restart=on-failure",
        "KillSignal=SIGTERM",
        "EnvironmentFile=",
        "User=anti-bird",
        "ExecStart=",
        "ProtectSystem=strict",
        "NoNewPrivileges=true",
        "ReadWritePaths=/var/lib/anti-bird",
        "WorkingDirectory=/var/lib/anti-bird",
    ):
        assert directive in unit_text

    timeout_match = re.search(r"^TimeoutStopSec=(\d+)\s*$", unit_text, flags=re.MULTILINE)
    assert timeout_match is not None
    timeout_stop_sec = int(timeout_match.group(1))
    # Must cover worst-case shutdown: mid-pulse OFF + RTSP close + shutdown OFF + disconnect.
    min_required_stop_sec = max(35, int(3 * DEFAULT_SHUTDOWN_TIMEOUT_SECONDS + 2.0))
    assert timeout_stop_sec >= min_required_stop_sec

    dockerfile_text = (_REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(
        r"^FROM\s+python:3\.12-slim@sha256:[0-9a-f]{64}\s+AS\s+builder",
        dockerfile_text,
        flags=re.MULTILINE,
    )
    assert re.search(
        r"^FROM\s+python:3\.12-slim@sha256:[0-9a-f]{64}\s+AS\s+runtime",
        dockerfile_text,
        flags=re.MULTILINE,
    )
    assert re.search(r"^USER\s+(?!root\b|0\b)\S+", dockerfile_text, flags=re.MULTILINE)
    assert "--no-dev" in dockerfile_text
    assert "--chown=anti-bird:anti-bird /app/.venv" not in dockerfile_text
    for forbidden in ("torch", "ultralytics", "onnxruntime-gpu", "-march=", "-mavx", "-msse"):
        assert forbidden not in dockerfile_text

    example_cfg = load_config(_REPO_ROOT / "config.example.yaml")
    assert example_cfg.detector.model_path is not None
    expected_volumes = {
        "/config",
        str(example_cfg.detector.model_path.parent),
        str(example_cfg.observability.log_path.parent),
        str(example_cfg.observability.snapshots.directory),
    }
    volume_match = re.search(r"^VOLUME\s+(\[.*\])\s*$", dockerfile_text, flags=re.MULTILINE)
    assert volume_match is not None
    assert set(json.loads(volume_match.group(1))) == expected_volumes

    dockerignore_lines = {
        line.strip()
        for line in (_REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required_ignore in ("**/.env", "**/.env.*", "**/__pycache__", "models/", "data/", "*.onnx"):
        assert required_ignore in dockerignore_lines
    for must_include in ("pyproject.toml", "uv.lock", "src", "src/", "README.md"):
        assert must_include not in dockerignore_lines


def test_dependency_hygiene_no_heavy_ml_or_gui_deps() -> None:
    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    runtime_deps: list[str] = pyproject["project"]["dependencies"]
    dep_names = {re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0].lower() for dep in runtime_deps}

    for forbidden in (*_FORBIDDEN_PACKAGES, "onnx"):
        assert forbidden not in dep_names
    assert "onnxruntime" in dep_names
    assert "opencv-python-headless" in dep_names

    lock_text = (_REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    for forbidden in _FORBIDDEN_PACKAGES:
        assert f'name = "{forbidden}"' not in lock_text

    assert "torch" not in sys.modules
    assert "ultralytics" not in sys.modules
