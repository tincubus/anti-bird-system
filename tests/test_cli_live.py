from __future__ import annotations

import signal
import threading
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import Any

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from anti_bird.adapters.rtsp_source import RtspFrameSource, StreamErrorCallback
from anti_bird.adapters.tapo_actuator import ActuatorConnectionError, SignalInterruptedError
from anti_bird.cli import app
from anti_bird.config import AppConfig
from anti_bird.domain import BoundingBox, Detection, DeterrencePulse, Frame
from anti_bird.ports import Clock, DeterrentActuator
from anti_bird.secrets import RtspEndpoint, TapoCredentials
from tests.fakes import ScriptedDetector

_CONFIG_TEMPLATE = """
protected_zone:
  vertices:
    - { x: 20, y: 20 }
    - { x: 100, y: 20 }
    - { x: 100, y: 80 }
    - { x: 20, y: 80 }
confirmed_presence:
  min_detections: 2
  window_seconds: 5.0
active_window:
  start: "00:00"
  end: "00:00"
cooldown_seconds: 60.0
max_activations_per_hour: 10
pulse:
  min_on_seconds: 3.0
  max_on_seconds: 4.0
  min_off_seconds: 3.0
  max_off_seconds: 4.0
  min_segments: 1
  max_segments: 1
motion_gate:
  enabled: false
""".lstrip()


def _write_config(tmp_path: Path, extra_yaml: str = "") -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(_CONFIG_TEMPLATE + extra_yaml, encoding="utf-8")
    return path


class _SingleShotCapture:
    def __init__(self, image: np.ndarray[tuple[int, ...], np.dtype[np.uint8]]) -> None:
        self._image = image
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return True

    def read(self) -> tuple[bool, np.ndarray[tuple[int, ...], np.dtype[np.uint8]] | None]:
        return True, self._image

    def release(self) -> None:
        self.released = True


def test_cli_snapshot_writes_annotated_frame_and_redacts_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_pw = "snap-secret-pw-123"
    monkeypatch.setenv("RTSP_USERNAME", "snapuser")
    monkeypatch.setenv("RTSP_PASSWORD", secret_pw)
    config_file = _write_config(tmp_path, "camera:\n  host: 192.168.1.25\n")
    output_path = tmp_path / "nested" / "zone_check.png"
    blank_frame = np.zeros((120, 160, 3), dtype=np.uint8)
    cap = _SingleShotCapture(blank_frame)

    def _build_source(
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
            capture_factory=lambda _url: cap,
            stop_event=stop_event,
            on_error=on_error,
        )

    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _build_source)

    result = CliRunner().invoke(
        app,
        ["snapshot", "--config", str(config_file), "--output", str(output_path)],
    )

    assert result.exit_code == 0, result.output
    assert str(output_path) in result.output
    assert "rtsp://***:***@192.168.1.25:554/stream2" in result.output
    assert secret_pw not in result.output
    assert "snapuser" not in result.output
    assert cap.released is True
    assert output_path.is_file()

    saved = cv2.imread(str(output_path))
    assert saved is not None
    assert saved.shape == (120, 160, 3)
    # Protected Zone border pixel (y=20, x=60) must be overlaid.
    assert np.any(saved[20, 60] != 0)


def test_cli_snapshot_supports_env_file_and_rejects_bad_inputs_without_leaking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret_pw = "env-snap-secret"
    monkeypatch.delenv("RTSP_URL", raising=False)
    monkeypatch.delenv("RTSP_USERNAME", raising=False)
    monkeypatch.delenv("RTSP_PASSWORD", raising=False)
    env_file = tmp_path / "cam.env"
    env_file.write_text(
        f"RTSP_URL=rtsp://cam:{secret_pw}@192.168.1.25:554/stream2\n",
        encoding="utf-8",
    )
    config_file = _write_config(tmp_path, "camera:\n  host: 192.168.1.25\n")
    runner = CliRunner()

    # Invalid timeouts.
    for bad_timeout in ("0", "-2", "nan", "inf"):
        bad = runner.invoke(
            app,
            [
                "snapshot",
                "--config",
                str(config_file),
                "--output",
                str(tmp_path / "out.png"),
                "--env-file",
                str(env_file),
                "--timeout",
                bad_timeout,
            ],
        )
        assert bad.exit_code == 1
        assert "timeout" in bad.output.lower()
        assert secret_pw not in bad.output

    # Failing RTSP stream times out cleanly without leaking credentials.
    def _failing_source(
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
            capture_factory=lambda url: (_ for _ in ()).throw(RuntimeError(url)),
            stop_event=stop_event,
            on_error=on_error,
        )

    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _failing_source)
    timed_out = runner.invoke(
        app,
        [
            "snapshot",
            "--config",
            str(config_file),
            "--output",
            str(tmp_path / "out.png"),
            "--env-file",
            str(env_file),
            "--timeout",
            "0.1",
        ],
    )
    assert timed_out.exit_code == 1
    assert "rtsp://***:***@192.168.1.25:554/stream2" in timed_out.output
    assert secret_pw not in timed_out.output
    assert "Traceback" not in timed_out.output

    # Unsupported image extension fails cleanly.
    cap = _SingleShotCapture(np.zeros((64, 64, 3), dtype=np.uint8))

    def _ok_source(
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
            capture_factory=lambda _url: cap,
            stop_event=stop_event,
            on_error=on_error,
        )

    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _ok_source)
    bad_ext = runner.invoke(
        app,
        [
            "snapshot",
            "--config",
            str(config_file),
            "--output",
            str(tmp_path / "bad_output.txt"),
            "--env-file",
            str(env_file),
        ],
    )
    assert bad_ext.exit_code == 1
    assert "unable to write" in bad_ext.output.lower()
    assert secret_pw not in bad_ext.output


def test_cli_snapshot_missing_credentials_and_yaml_secret_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RTSP_URL", raising=False)
    monkeypatch.delenv("RTSP_USERNAME", raising=False)
    monkeypatch.delenv("RTSP_PASSWORD", raising=False)
    runner = CliRunner()

    no_host_cfg = _write_config(tmp_path)
    no_host = runner.invoke(
        app,
        ["snapshot", "--config", str(no_host_cfg), "--output", str(tmp_path / "s.png")],
    )
    assert no_host.exit_code == 1
    assert "camera.host" in no_host.output

    secret_val = "yaml-rtsp-secret-do-not-leak"
    bad_cfg = _write_config(tmp_path, f"camera:\n  rtsp_password: {secret_val}\n")
    bad_yaml = runner.invoke(
        app,
        ["snapshot", "--config", str(bad_cfg), "--output", str(tmp_path / "s.png")],
    )
    assert bad_yaml.exit_code == 1
    assert "camera.rtsp_password" in bad_yaml.output
    assert secret_val not in bad_yaml.output


def _make_scripted_rtsp_builder(
    frames_count: int,
    *,
    on_frame_index: int | None = None,
    raise_signal_num: int | None = None,
    closed_flag: list[bool] | None = None,
) -> Any:
    class _FiniteRtspSource:
        def __init__(self, stop_event: threading.Event) -> None:
            self._stop_event = stop_event

        def frames(self) -> Any:
            img = np.zeros((120, 160, 3), dtype=np.uint8)
            for idx in range(frames_count):
                if self._stop_event.is_set():
                    break
                if on_frame_index == idx and raise_signal_num is not None:
                    signal.raise_signal(raise_signal_num)
                yield Frame(
                    image=img,
                    timestamp=datetime(2026, 12, 30, 9, 0, idx),
                    monotonic_time=float(idx),
                    sequence=idx,
                )

        def close(self) -> None:
            if closed_flag is not None:
                closed_flag.append(True)

    def _builder(
        _config: AppConfig,
        _endpoint: RtspEndpoint,
        _clock: Clock,
        stop_event: threading.Event,
        _on_error: StreamErrorCallback,
    ) -> _FiniteRtspSource:
        return _FiniteRtspSource(stop_event)

    return _builder


def test_cli_run_dry_run_and_no_veto_without_tapo_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rtsp_secret = "run-rtsp-secret-abc"
    monkeypatch.setenv("RTSP_USERNAME", "runuser")
    monkeypatch.setenv("RTSP_PASSWORD", rtsp_secret)
    monkeypatch.delenv("TAPO_USERNAME", raising=False)
    monkeypatch.delenv("TAPO_PASSWORD", raising=False)

    yaml_text = _CONFIG_TEMPLATE + "camera:\n  host: 192.168.1.25\nsafety_veto:\n  enabled: true\n"
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml_text, encoding="utf-8")

    bird = Detection(
        label="bird",
        confidence=0.9,
        box=BoundingBox(x1=40.0, y1=40.0, x2=60.0, y2=60.0),
    )
    outside_person = Detection(
        label="person",
        confidence=0.95,
        box=BoundingBox(x1=120.0, y1=90.0, x2=150.0, y2=115.0),
    )
    monkeypatch.setattr(
        "anti_bird.cli._build_detector",
        lambda _cfg: ScriptedDetector({0: (bird,), 1: (bird, outside_person)}),
    )
    closed: list[bool] = []
    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        _make_scripted_rtsp_builder(2, closed_flag=closed),
    )
    runner = CliRunner()

    vetoed = runner.invoke(app, ["run", "--config", str(config_file), "--dry-run"])
    assert vetoed.exit_code == 0, vetoed.output
    assert "rtsp://***:***@192.168.1.25:554/stream2" in vetoed.output
    assert "dry-run" in vetoed.output.lower()
    assert "Safety Veto: enabled\n" in vetoed.output
    assert "Frames processed: 2" in vetoed.output
    assert "Pulses fired: 0" in vetoed.output
    assert "safety_veto: 1" in vetoed.output
    assert rtsp_secret not in vetoed.output
    assert "runuser" not in vetoed.output
    assert closed == [True]

    overridden = runner.invoke(
        app,
        ["run", "--config", str(config_file), "--dry-run", "--no-veto"],
    )
    assert overridden.exit_code == 0, overridden.output
    assert "Safety Veto: disabled (--no-veto)\n" in overridden.output
    assert "Pulses fired: 1" in overridden.output
    assert "triggered: 1" in overridden.output
    assert config_file.read_text(encoding="utf-8") == yaml_text
    assert rtsp_secret not in overridden.output


def test_cli_run_live_mode_requires_tapo_and_wires_actuator_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rtsp_secret = "live-rtsp-secret"
    tapo_secret = "live-tapo-secret"
    monkeypatch.setenv("RTSP_USERNAME", "rtspu")
    monkeypatch.setenv("RTSP_PASSWORD", rtsp_secret)
    monkeypatch.delenv("TAPO_USERNAME", raising=False)
    monkeypatch.delenv("TAPO_PASSWORD", raising=False)

    runner = CliRunner()
    no_host_cfg = _write_config(tmp_path, "camera:\n  host: 192.168.1.25\n")
    missing_host = runner.invoke(app, ["run", "--config", str(no_host_cfg)])
    assert missing_host.exit_code == 1
    assert "tapo_host" in missing_host.output
    assert rtsp_secret not in missing_host.output

    live_cfg = _write_config(
        tmp_path,
        "camera:\n  host: 192.168.1.25\nactuator:\n  tapo_host: 192.168.1.55\n",
    )
    missing_creds = runner.invoke(app, ["run", "--config", str(live_cfg)])
    assert missing_creds.exit_code == 1
    assert "TAPO_USERNAME" in missing_creds.output
    assert rtsp_secret not in missing_creds.output

    monkeypatch.setenv("TAPO_USERNAME", "tapou")
    monkeypatch.setenv("TAPO_PASSWORD", tapo_secret)
    events: list[str] = []
    creds_seen: list[TapoCredentials] = []
    closed: list[bool] = []

    class _RecordingActuator:
        def startup_safe_off(self) -> None:
            events.append("startup_safe_off")

        def fire(self, _pulse: DeterrencePulse) -> None:
            events.append("fire")

        def shutdown_off(self) -> None:
            events.append("shutdown_off")

    def _build_tapo(_cfg: AppConfig, creds: TapoCredentials) -> DeterrentActuator:
        creds_seen.append(creds)
        return _RecordingActuator()

    bird = Detection(
        label="bird",
        confidence=0.9,
        box=BoundingBox(x1=40.0, y1=40.0, x2=60.0, y2=60.0),
    )
    monkeypatch.setattr("anti_bird.cli._build_tapo_actuator", _build_tapo)
    monkeypatch.setattr(
        "anti_bird.cli._build_detector",
        lambda _cfg: ScriptedDetector({0: (bird,), 1: (bird,)}),
    )
    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        _make_scripted_rtsp_builder(2, closed_flag=closed),
    )

    result = runner.invoke(app, ["run", "--config", str(live_cfg)])
    assert result.exit_code == 0, result.output
    assert "tapo (192.168.1.55)" in result.output.lower()
    assert "rtsp://***:***@192.168.1.25:554/stream2" in result.output
    assert rtsp_secret not in result.output
    assert tapo_secret not in result.output
    assert "tapou" not in result.output
    assert creds_seen == [TapoCredentials(username="tapou", password=tapo_secret)]
    assert events == ["startup_safe_off", "fire", "shutdown_off"]
    assert closed == [True]


@pytest.mark.parametrize("sig_name", ["SIGINT", "SIGTERM"])
def test_cli_run_handles_signals_cleanly_and_restores_previous_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sig_name: str
) -> None:
    signum = getattr(signal, sig_name)
    monkeypatch.setenv("RTSP_USERNAME", "u")
    monkeypatch.setenv("RTSP_PASSWORD", "signal-secret")
    config_file = _write_config(tmp_path, "camera:\n  host: 192.168.1.25\n")
    closed: list[bool] = []
    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        _make_scripted_rtsp_builder(
            5, on_frame_index=1, raise_signal_num=signum, closed_flag=closed
        ),
    )

    def _custom_prev(_s: int, _f: FrameType | None) -> None:
        return None

    saved_before = signal.getsignal(signum)
    signal.signal(signum, _custom_prev)
    try:
        result = CliRunner().invoke(app, ["run", "--config", str(config_file), "--dry-run"])
        assert signal.getsignal(signum) is _custom_prev
    finally:
        signal.signal(signum, saved_before)

    assert result.exit_code == 0, result.output
    assert sig_name in result.output
    assert "Frames processed: 2" in result.output
    assert "signal-secret" not in result.output
    assert closed == [True]


def test_cli_run_handles_mid_pulse_signal_interrupted_error_and_actuator_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RTSP_USERNAME", "u")
    monkeypatch.setenv("RTSP_PASSWORD", "rtsp-sec")
    monkeypatch.setenv("TAPO_USERNAME", "tu")
    monkeypatch.setenv("TAPO_PASSWORD", "tapo-sec")
    config_file = _write_config(
        tmp_path,
        "camera:\n  host: 192.168.1.25\nactuator:\n  tapo_host: 192.168.1.55\n",
    )
    bird = Detection(
        label="bird",
        confidence=0.9,
        box=BoundingBox(x1=40.0, y1=40.0, x2=60.0, y2=60.0),
    )
    monkeypatch.setattr(
        "anti_bird.cli._build_detector",
        lambda _cfg: ScriptedDetector({0: (bird,), 1: (bird,)}),
    )

    events: list[str] = []
    closed: list[bool] = []

    class _InterruptedActuator:
        def startup_safe_off(self) -> None:
            events.append("startup_safe_off")

        def fire(self, _pulse: DeterrencePulse) -> None:
            events.append("fire")
            raise SignalInterruptedError(signal.SIGTERM, off_confirmed=True)

        def shutdown_off(self) -> None:
            events.append("shutdown_off")

    monkeypatch.setattr(
        "anti_bird.cli._build_tapo_actuator",
        lambda _cfg, _creds: _InterruptedActuator(),
    )
    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        _make_scripted_rtsp_builder(2, closed_flag=closed),
    )

    def _custom_prev(_s: int, _f: FrameType | None) -> None:
        return None

    prev = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _custom_prev)
    try:
        interrupted = CliRunner().invoke(app, ["run", "--config", str(config_file)])
        assert signal.getsignal(signal.SIGTERM) is _custom_prev
    finally:
        signal.signal(signal.SIGTERM, prev)

    assert interrupted.exit_code == 0, interrupted.output
    assert "SIGTERM" in interrupted.output
    assert "rtsp://***:***@192.168.1.25:554/stream2" in interrupted.output
    assert "rtsp-sec" not in interrupted.output
    assert "tapo-sec" not in interrupted.output
    assert events == ["startup_safe_off", "fire", "shutdown_off"]
    assert closed == [True]

    # ActuatorError exits 1 and runs cleanup without leaking secrets.
    err_events: list[str] = []
    err_closed: list[bool] = []

    class _FailingActuator:
        def startup_safe_off(self) -> None:
            err_events.append("startup_safe_off")
            raise ActuatorConnectionError("Tapo device error for 192.168.1.55 during startup.")

        def fire(self, _pulse: DeterrencePulse) -> None:
            return None

        def shutdown_off(self) -> None:
            err_events.append("shutdown_off")

    monkeypatch.setattr(
        "anti_bird.cli._build_tapo_actuator",
        lambda _cfg, _creds: _FailingActuator(),
    )
    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        _make_scripted_rtsp_builder(1, closed_flag=err_closed),
    )
    failed = CliRunner().invoke(app, ["run", "--config", str(config_file)])
    assert failed.exit_code == 1
    assert "tapo device error" in failed.output.lower()
    assert "rtsp-sec" not in failed.output
    assert "tapo-sec" not in failed.output
    assert err_events == ["startup_safe_off", "shutdown_off"]
    assert err_closed == [True]


def test_cli_run_unconfirmed_off_signal_exits_nonzero_with_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RTSP_USERNAME", "u")
    monkeypatch.setenv("RTSP_PASSWORD", "rtsp-sec")
    monkeypatch.setenv("TAPO_USERNAME", "tu")
    monkeypatch.setenv("TAPO_PASSWORD", "tapo-sec")
    config_file = _write_config(
        tmp_path,
        "camera:\n  host: 192.168.1.25\nactuator:\n  tapo_host: 192.168.1.55\n",
    )
    bird = Detection(
        label="bird",
        confidence=0.9,
        box=BoundingBox(x1=40.0, y1=40.0, x2=60.0, y2=60.0),
    )
    monkeypatch.setattr(
        "anti_bird.cli._build_detector",
        lambda _cfg: ScriptedDetector({0: (bird,), 1: (bird,)}),
    )

    closed: list[bool] = []
    shutdowns: list[bool] = []

    class _UnconfirmedOffActuator:
        def startup_safe_off(self) -> None:
            return None

        def fire(self, _pulse: DeterrencePulse) -> None:
            raise SignalInterruptedError(signal.SIGINT, off_confirmed=False)

        def shutdown_off(self) -> None:
            shutdowns.append(True)

    monkeypatch.setattr(
        "anti_bird.cli._build_tapo_actuator",
        lambda _cfg, _creds: _UnconfirmedOffActuator(),
    )
    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        _make_scripted_rtsp_builder(2, closed_flag=closed),
    )

    result = CliRunner().invoke(app, ["run", "--config", str(config_file)])
    assert result.exit_code == 128 + signal.SIGINT
    assert "could not confirm off" in result.output.lower()
    assert "rtsp-sec" not in result.output
    assert "tapo-sec" not in result.output
    assert closed == [True]
    assert shutdowns == [True]


@pytest.mark.parametrize("saved_handler", [signal.SIG_IGN, signal.SIG_DFL])
def test_cli_run_restores_sig_ign_and_sig_dfl_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved_handler: Any
) -> None:
    monkeypatch.setenv("RTSP_USERNAME", "u")
    monkeypatch.setenv("RTSP_PASSWORD", "sec")
    config_file = _write_config(tmp_path, "camera:\n  host: 192.168.1.25\n")
    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _make_scripted_rtsp_builder(1))

    original = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, saved_handler)
    try:
        result = CliRunner().invoke(app, ["run", "--config", str(config_file), "--dry-run"])
        assert signal.getsignal(signal.SIGTERM) == saved_handler
    finally:
        signal.signal(signal.SIGTERM, original)
    assert result.exit_code == 0, result.output


def test_cli_run_restores_handlers_and_closes_source_when_shutdown_fails_before_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RTSP_USERNAME", "u")
    monkeypatch.setenv("RTSP_PASSWORD", "rtsp-sec")
    monkeypatch.setenv("TAPO_USERNAME", "tu")
    monkeypatch.setenv("TAPO_PASSWORD", "tapo-sec")
    config_file = _write_config(
        tmp_path,
        "camera:\n  host: 192.168.1.25\nactuator:\n  tapo_host: 192.168.1.55\n",
    )

    shutdowns: list[bool] = []

    class _ExplodingShutdownActuator:
        def startup_safe_off(self) -> None:
            return None

        def fire(self, _pulse: DeterrencePulse) -> None:
            return None

        def shutdown_off(self) -> None:
            shutdowns.append(True)
            raise ActuatorConnectionError("shutdown failed safely")

    class _TrackableSource:
        def __init__(self) -> None:
            self.closed = False

        def frames(self) -> Any:
            return iter(())

        def close(self) -> None:
            self.closed = True

    fake_source = _TrackableSource()

    def _boom_pipeline(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("failed to build pipeline")

    monkeypatch.setattr(
        "anti_bird.cli._build_tapo_actuator",
        lambda _cfg, _creds: _ExplodingShutdownActuator(),
    )
    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", lambda *_a, **_k: fake_source)
    monkeypatch.setattr("anti_bird.cli.DetectionPipeline", _boom_pipeline)

    def _custom_prev(_s: int, _f: FrameType | None) -> None:
        return None

    saved = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _custom_prev)
    try:
        result = CliRunner().invoke(app, ["run", "--config", str(config_file)])
        assert signal.getsignal(signal.SIGTERM) is _custom_prev
    finally:
        signal.signal(signal.SIGTERM, saved)

    assert result.exit_code == 1
    assert "failed to build pipeline" in result.output.lower()
    assert fake_source.closed is True
    assert shutdowns == [True]


def test_cli_run_handles_stream_errors_and_disabled_veto_with_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anti_bird.adapters.rtsp_source import RtspStreamError

    monkeypatch.setenv("RTSP_USERNAME", "u")
    monkeypatch.setenv("RTSP_PASSWORD", "rtsp-sec")
    config_file = _write_config(
        tmp_path,
        "camera:\n  host: 192.168.1.25\nsafety_veto:\n  enabled: false\n",
    )
    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _make_scripted_rtsp_builder(1))

    disabled_run = CliRunner().invoke(
        app, ["run", "--config", str(config_file), "--dry-run", "--no-veto"]
    )
    assert disabled_run.exit_code == 0, disabled_run.output
    assert "Safety Veto: disabled\n" in disabled_run.output
    assert "--no-veto" not in disabled_run.output

    def _make_raising_source(exc: Exception) -> Any:
        class _RaisingSource:
            def frames(self) -> Any:
                raise exc
                yield  # pragma: no cover

            def close(self) -> None:
                return None

        return lambda *_args, **_kwargs: _RaisingSource()

    for exc in (RtspStreamError("stream timed out"), OSError("network dropped")):
        monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _make_raising_source(exc))
        failed = CliRunner().invoke(app, ["run", "--config", str(config_file), "--dry-run"])
        assert failed.exit_code == 1
        assert str(exc) in failed.output
        assert "rtsp-sec" not in failed.output


def test_cli_snapshot_handles_directory_output_and_missing_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RTSP_USERNAME", "u")
    monkeypatch.setenv("RTSP_PASSWORD", "snap-sec")
    config_file = _write_config(tmp_path, "camera:\n  host: 192.168.1.25\n")
    runner = CliRunner()

    missing_env = runner.invoke(
        app,
        [
            "snapshot",
            "--config",
            str(config_file),
            "--output",
            str(tmp_path / "out.png"),
            "--env-file",
            str(tmp_path / "nope.env"),
        ],
    )
    assert missing_env.exit_code == 1
    assert "not found" in missing_env.output.lower()
    assert "snap-sec" not in missing_env.output

    out_dir = tmp_path / "existing_dir.png"
    out_dir.mkdir()
    cap = _SingleShotCapture(np.zeros((64, 64, 3), dtype=np.uint8))

    def _ok_source(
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
            capture_factory=lambda _url: cap,
            stop_event=stop_event,
            on_error=on_error,
        )

    monkeypatch.setattr("anti_bird.cli._build_rtsp_source", _ok_source)
    dir_result = runner.invoke(
        app,
        ["snapshot", "--config", str(config_file), "--output", str(out_dir)],
    )
    assert dir_result.exit_code == 1
    assert "unable to write" in dir_result.output.lower()
    assert "snap-sec" not in dir_result.output


def test_cli_run_reports_training_sample_status_and_wires_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.onnx_helpers import write_constant_yolo_model

    monkeypatch.setenv("RTSP_USERNAME", "u")
    monkeypatch.setenv("RTSP_PASSWORD", "run-sec")
    sample_dir = tmp_path / "live_samples"
    raw_out = np.zeros((1, 6, 1), dtype=np.float32)
    raw_out[0, :, 0] = [32.0, 32.0, 20.0, 20.0, 0.20, 0.0]
    model_path = write_constant_yolo_model(tmp_path / "live_uncertain.onnx", raw_out, input_size=64)
    detector_yaml = (
        f"camera:\n  host: 192.168.1.25\n"
        f"detector:\n  model_path: {model_path.name}\n  input_size: 64\n"
        f"  confidence_threshold: 0.5\n  bird_class_ids:\n    0: bird\n"
        f"  veto_class_ids:\n    1: person\n"
    )
    config_file = _write_config(
        tmp_path,
        detector_yaml
        + f"training_samples:\n  enabled: true\n  directory: {sample_dir.name}\n"
        f"  uncertain_min_confidence: 0.15\n  uncertain_cooldown_seconds: 30.0\n",
    )

    class _OneFrameSource:
        def frames(self) -> Any:
            yield Frame(
                image=np.full((64, 64, 3), 80, dtype=np.uint8),
                timestamp=datetime(2026, 6, 1, 10, 0, 0),
                monotonic_time=0.0,
                sequence=0,
            )

        def close(self) -> None:
            pass

    monkeypatch.setattr(
        "anti_bird.cli._build_rtsp_source",
        lambda *_args, **_kwargs: _OneFrameSource(),
    )
    result = CliRunner().invoke(app, ["run", "--config", str(config_file), "--dry-run"])

    assert result.exit_code == 0, result.output
    assert f"Training samples: enabled ({sample_dir.resolve()})" in result.output
    assert "run-sec" not in result.output
    assert len(list(sample_dir.glob("*.jpg"))) == 1
    assert len(list(sample_dir.glob("*.txt"))) == 1
    assert len(list(sample_dir.glob("*.json"))) == 1

    off_dir = tmp_path / "off_samples"
    disabled_cfg = _write_config(
        tmp_path,
        detector_yaml
        + f"training_samples:\n  enabled: false\n  directory: {off_dir.name}\n"
        f"  uncertain_min_confidence: 0.15\n",
    )
    off_result = CliRunner().invoke(app, ["run", "--config", str(disabled_cfg), "--dry-run"])
    assert off_result.exit_code == 0, off_result.output
    assert "Training samples: disabled" in off_result.output
    assert not off_dir.exists()
