from __future__ import annotations

import asyncio
import signal
from pathlib import Path

import pytest
from kasa import AuthenticationError, KasaException
from typer.testing import CliRunner

from anti_bird.adapters.tapo_actuator import TapoDeterrentActuator, TapoDeviceProtocol
from anti_bird.cli import app
from anti_bird.config import AppConfig
from anti_bird.domain import DeterrencePulse, PulseSegment
from anti_bird.ports import DeterrentActuator
from anti_bird.secrets import TapoCredentials

_CONFIG_TEMPLATE = """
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
  min_on_seconds: 3.5
  max_on_seconds: 6.0
  min_off_seconds: 3.0
  max_off_seconds: 4.5
  min_segments: 1
  max_segments: 2
""".lstrip()


def _write_config(tmp_path: Path, extra_yaml: str = "") -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(_CONFIG_TEMPLATE + extra_yaml, encoding="utf-8")
    return path


class _FakeKasaDevice:
    def __init__(
        self,
        *,
        on_update: Exception | None = None,
        on_turn_on: Exception | None = None,
    ) -> None:
        self.events: list[str] = []
        self._on_update = on_update
        self._on_turn_on = on_turn_on

    async def update(self) -> None:
        self.events.append("update")
        if self._on_update is not None:
            raise self._on_update

    async def turn_on(self) -> dict[str, object]:
        self.events.append("turn_on")
        if self._on_turn_on is not None:
            raise self._on_turn_on
        return {}

    async def turn_off(self) -> dict[str, object]:
        self.events.append("turn_off")
        return {}

    async def disconnect(self) -> None:
        self.events.append("disconnect")


def _make_recording_factory(
    device: _FakeKasaDevice,
    *,
    recorded_pulses: list[DeterrencePulse],
    recorded_creds: list[TapoCredentials],
) -> object:
    async def _return_device(_host: str, _creds: TapoCredentials) -> TapoDeviceProtocol:
        return device

    async def _instant_sleep(_seconds: float) -> None:
        return None

    class _SpyActuator:
        def __init__(self, inner: TapoDeterrentActuator) -> None:
            self._inner = inner

        def startup_safe_off(self) -> None:
            self._inner.startup_safe_off()

        def fire(self, pulse: DeterrencePulse) -> None:
            recorded_pulses.append(pulse)
            self._inner.fire(pulse)

        def shutdown_off(self) -> None:
            self._inner.shutdown_off()

    def _builder(config: AppConfig, credentials: TapoCredentials) -> DeterrentActuator:
        assert config.actuator.tapo_host is not None
        recorded_creds.append(credentials)
        inner = TapoDeterrentActuator(
            host=config.actuator.tapo_host,
            credentials=credentials,
            config=config.actuator,
            device_factory=_return_device,
            sleep=_instant_sleep,
        )
        return _SpyActuator(inner)

    return _builder


def test_cli_test_deterrent_fires_default_pulse_without_leaking_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "cli-tapo-secret-999"
    monkeypatch.setenv("TAPO_USERNAME", "homeowner@example.com")
    monkeypatch.setenv("TAPO_PASSWORD", secret)
    config_file = _write_config(
        tmp_path,
        "actuator:\n  tapo_host: 192.168.1.55\n  min_segment_seconds: 3.0\n"
        "  hard_max_on_seconds: 10.0\n",
    )
    device = _FakeKasaDevice()
    pulses: list[DeterrencePulse] = []
    creds_seen: list[TapoCredentials] = []
    monkeypatch.setattr(
        "anti_bird.cli._build_tapo_actuator",
        _make_recording_factory(device, recorded_pulses=pulses, recorded_creds=creds_seen),
    )

    result = CliRunner().invoke(app, ["test-deterrent", "--config", str(config_file)])

    assert result.exit_code == 0, result.output
    assert "192.168.1.55" in result.output
    assert "3.5" in result.output
    assert secret not in result.output
    assert "homeowner@example.com" not in result.output
    assert creds_seen == [TapoCredentials(username="homeowner@example.com", password=secret)]
    assert len(pulses) == 1
    assert pulses[0].segments == (PulseSegment(on_seconds=3.5, off_seconds=3.0),)
    assert device.events == ["turn_off", "turn_on", "turn_off", "turn_off", "disconnect"]


def test_cli_test_deterrent_accepts_env_file_and_on_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "env-file-tapo-secret-111"
    monkeypatch.delenv("TAPO_USERNAME", raising=False)
    monkeypatch.delenv("TAPO_PASSWORD", raising=False)
    env_file = tmp_path / "tapo.env"
    env_file.write_text(
        f"TAPO_USERNAME=env-user@example.com\nTAPO_PASSWORD={secret}\n",
        encoding="utf-8",
    )
    config_file = _write_config(tmp_path, "actuator:\n  tapo_host: 192.168.1.55\n")
    device = _FakeKasaDevice()
    pulses: list[DeterrencePulse] = []
    creds_seen: list[TapoCredentials] = []
    monkeypatch.setattr(
        "anti_bird.cli._build_tapo_actuator",
        _make_recording_factory(device, recorded_pulses=pulses, recorded_creds=creds_seen),
    )

    result = CliRunner().invoke(
        app,
        [
            "test-deterrent",
            "--config",
            str(config_file),
            "--env-file",
            str(env_file),
            "--on-seconds",
            "4.5",
        ],
    )

    assert result.exit_code == 0, result.output
    assert secret not in result.output
    assert pulses[0].segments == (PulseSegment(on_seconds=4.5, off_seconds=3.0),)
    assert creds_seen[0].username == "env-user@example.com"


def test_cli_test_deterrent_fails_for_missing_host_missing_creds_and_bad_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "do-not-echo-secret"
    builder_called = False

    def _fail_if_called(config: AppConfig, credentials: TapoCredentials) -> DeterrentActuator:
        nonlocal builder_called
        builder_called = True
        raise AssertionError("Should not construct actuator")

    monkeypatch.setattr("anti_bird.cli._build_tapo_actuator", _fail_if_called)

    no_host_cfg = _write_config(tmp_path)
    no_host = CliRunner().invoke(app, ["test-deterrent", "--config", str(no_host_cfg)])
    assert no_host.exit_code == 1
    assert "tapo_host" in no_host.output

    host_cfg = _write_config(tmp_path, "actuator:\n  tapo_host: 192.168.1.55\n")
    monkeypatch.delenv("TAPO_USERNAME", raising=False)
    monkeypatch.setenv("TAPO_PASSWORD", secret)
    no_user = CliRunner().invoke(app, ["test-deterrent", "--config", str(host_cfg)])
    assert no_user.exit_code == 1
    assert "TAPO_USERNAME" in no_user.output
    assert secret not in no_user.output

    missing_env = CliRunner().invoke(
        app,
        ["test-deterrent", "--config", str(host_cfg), "--env-file", str(tmp_path / "missing.env")],
    )
    assert missing_env.exit_code == 1
    assert "not found" in missing_env.output.lower()
    assert builder_called is False


@pytest.mark.parametrize("bad_on", ["2.0", "20.0", "nan", "inf"])
def test_cli_test_deterrent_rejects_invalid_on_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_on: str
) -> None:
    monkeypatch.setenv("TAPO_USERNAME", "user@example.com")
    monkeypatch.setenv("TAPO_PASSWORD", "secret")
    config_file = _write_config(
        tmp_path,
        "actuator:\n  tapo_host: 192.168.1.55\n  min_segment_seconds: 3.0\n"
        "  hard_max_on_seconds: 10.0\n",
    )

    def _fail_if_called(config: AppConfig, credentials: TapoCredentials) -> DeterrentActuator:
        raise AssertionError("Should not construct actuator")

    monkeypatch.setattr("anti_bird.cli._build_tapo_actuator", _fail_if_called)

    result = CliRunner().invoke(
        app, ["test-deterrent", "--config", str(config_file), "--on-seconds", bad_on]
    )

    assert result.exit_code == 1
    assert "on-seconds" in result.output.lower()


def test_cli_test_deterrent_reports_auth_and_connection_errors_without_leaking_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "raw-error-secret-555"
    monkeypatch.setenv("TAPO_USERNAME", "user@example.com")
    monkeypatch.setenv("TAPO_PASSWORD", secret)
    config_file = _write_config(tmp_path, "actuator:\n  tapo_host: 192.168.1.55\n")

    auth_device = _FakeKasaDevice(on_turn_on=AuthenticationError(f"bad auth {secret}"))
    monkeypatch.setattr(
        "anti_bird.cli._build_tapo_actuator",
        _make_recording_factory(auth_device, recorded_pulses=[], recorded_creds=[]),
    )
    auth_result = CliRunner().invoke(app, ["test-deterrent", "--config", str(config_file)])
    assert auth_result.exit_code == 1
    assert "authentication" in auth_result.output.lower()
    assert secret not in auth_result.output
    assert auth_device.events == ["turn_off", "turn_on", "turn_off", "turn_off", "disconnect"]

    conn_device = _FakeKasaDevice(on_turn_on=KasaException(f"timeout {secret}"))
    monkeypatch.setattr(
        "anti_bird.cli._build_tapo_actuator",
        _make_recording_factory(conn_device, recorded_pulses=[], recorded_creds=[]),
    )
    conn_result = CliRunner().invoke(app, ["test-deterrent", "--config", str(config_file)])
    assert conn_result.exit_code == 1
    assert "tapo device error" in conn_result.output.lower()
    assert secret not in conn_result.output
    assert conn_device.events == ["turn_off", "turn_on", "turn_off", "turn_off", "disconnect"]


def test_cli_test_deterrent_redacts_secret_in_yaml_error(tmp_path: Path) -> None:
    secret = "yaml-secret-do-not-leak"
    config_file = _write_config(
        tmp_path,
        f"actuator:\n  tapo_host: 192.168.1.55\n  tapo_password: {secret}\n",
    )

    result = CliRunner().invoke(app, ["test-deterrent", "--config", str(config_file)])

    assert result.exit_code == 1
    assert "actuator.tapo_password" in result.output
    assert secret not in result.output


@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM"])
def test_cli_test_deterrent_handles_signals_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sig: str
) -> None:
    signum = getattr(signal, sig)
    secret = "sig-secret-777"
    monkeypatch.setenv("TAPO_USERNAME", "user@example.com")
    monkeypatch.setenv("TAPO_PASSWORD", secret)
    config_file = _write_config(tmp_path, "actuator:\n  tapo_host: 192.168.1.55\n")
    device = _FakeKasaDevice()

    now = 0.0

    async def _signal_sleep(seconds: float) -> None:
        nonlocal now
        if "turn_on" in device.events:
            signal.raise_signal(signum)
            await asyncio.Event().wait()
        now += seconds

    async def _return_device(_host: str, _creds: TapoCredentials) -> TapoDeviceProtocol:
        return device

    def _builder(config: AppConfig, credentials: TapoCredentials) -> DeterrentActuator:
        assert config.actuator.tapo_host is not None
        return TapoDeterrentActuator(
            host=config.actuator.tapo_host,
            credentials=credentials,
            config=config.actuator,
            device_factory=_return_device,
            sleep=_signal_sleep,
            clock=lambda: now,
        )

    monkeypatch.setattr("anti_bird.cli._build_tapo_actuator", _builder)

    result = CliRunner().invoke(app, ["test-deterrent", "--config", str(config_file)])

    assert result.exit_code == 128 + signum
    assert sig.lower() in result.output.lower()
    assert secret not in result.output
    assert device.events == ["turn_off", "turn_on", "turn_off", "turn_off", "disconnect"]


def test_cli_test_deterrent_reports_timeout_with_unconfirmed_off_without_leaking_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "timeout-secret-888"
    monkeypatch.setenv("TAPO_USERNAME", "user@example.com")
    monkeypatch.setenv("TAPO_PASSWORD", secret)
    config_file = _write_config(
        tmp_path,
        "actuator:\n  tapo_host: 192.168.1.55\n  min_segment_seconds: 3.0\n"
        "  hard_max_on_seconds: 3.0\n",
    )

    class _FailOffAfterStartupDevice(_FakeKasaDevice):
        async def turn_off(self) -> dict[str, object]:
            self.events.append("turn_off")
            if "turn_on" in self.events:
                raise KasaException(f"relay stuck {secret}")
            return {}

    device = _FailOffAfterStartupDevice()
    now = 0.0

    async def _hang_on_dwell(seconds: float) -> None:
        nonlocal now
        if "turn_on" in device.events:
            await asyncio.Event().wait()
        now += seconds

    async def _return_device(_host: str, _creds: TapoCredentials) -> TapoDeviceProtocol:
        return device

    def _builder(config: AppConfig, credentials: TapoCredentials) -> DeterrentActuator:
        assert config.actuator.tapo_host is not None
        return TapoDeterrentActuator(
            host=config.actuator.tapo_host,
            credentials=credentials,
            config=config.actuator,
            device_factory=_return_device,
            sleep=_hang_on_dwell,
            clock=lambda: now,
        )

    monkeypatch.setattr("anti_bird.cli._build_tapo_actuator", _builder)

    result = CliRunner().invoke(app, ["test-deterrent", "--config", str(config_file)])

    assert result.exit_code == 1
    assert "forced OFF" not in result.output
    assert "could not confirm OFF" in result.output
    assert secret not in result.output
    assert device.events == ["turn_off", "turn_on", "turn_off", "turn_off", "disconnect"]
