from __future__ import annotations

import asyncio
import signal

import kasa
import pytest
from kasa import AuthenticationError, Credentials, Device, KasaException

from anti_bird.adapters.tapo_actuator import (
    ActuatorAuthError,
    ActuatorConnectionError,
    ActuatorTimeoutError,
    AsyncTapoActuator,
    SignalInterruptedError,
    TapoDeterrentActuator,
    TapoDeviceProtocol,
    _await_shielded,
    _cancel_and_drain,
    connect_tapo_device,
    enforce_relay_safe_pulse,
)
from anti_bird.config import ActuatorConfig
from anti_bird.domain import DeterrencePulse, PulseSegment
from anti_bird.ports import DeterrentActuator
from anti_bird.secrets import TapoCredentials


class FakeTapoDevice:
    """In-memory stand-in matching python-kasa 0.13.0 Device async methods."""

    def __init__(
        self,
        *,
        on_update: BaseException | None = None,
        on_turn_on: Exception | None = None,
        on_turn_off: Exception | None = None,
        on_disconnect: Exception | None = None,
    ) -> None:
        self.events: list[str] = []
        self.is_on: bool = False
        self._on_update = on_update
        self._on_turn_on = on_turn_on
        self._on_turn_off = on_turn_off
        self._on_disconnect = on_disconnect

    async def update(self) -> None:
        self.events.append("update")
        if self._on_update is not None:
            raise self._on_update

    async def turn_on(self) -> dict[str, object]:
        self.events.append("turn_on")
        if self._on_turn_on is not None:
            raise self._on_turn_on
        self.is_on = True
        return {}

    async def turn_off(self) -> dict[str, object]:
        self.events.append("turn_off")
        if self._on_turn_off is not None:
            raise self._on_turn_off
        self.is_on = False
        return {}

    async def disconnect(self) -> None:
        self.events.append("disconnect")
        if self._on_disconnect is not None:
            raise self._on_disconnect


def _make_credentials(password: str = "secret-tapo-pass") -> TapoCredentials:
    return TapoCredentials(username="user@example.com", password=password)


async def _return_device(device: FakeTapoDevice) -> TapoDeviceProtocol:
    return device


@pytest.mark.asyncio
async def test_startup_safe_off_connects_once_and_turns_plug_off() -> None:
    device = FakeTapoDevice()
    device.is_on = True
    factory_calls: list[tuple[str, TapoCredentials]] = []

    async def fake_factory(host: str, creds: TapoCredentials) -> TapoDeviceProtocol:
        factory_calls.append((host, creds))
        return device

    creds = _make_credentials()
    config = ActuatorConfig(tapo_host="192.168.1.50")
    actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=creds,
        config=config,
        device_factory=fake_factory,
    )

    await actuator.startup_safe_off()
    await actuator.startup_safe_off()
    await actuator.shutdown_off()

    assert factory_calls == [("192.168.1.50", creds)]
    assert device.events == ["turn_off", "turn_off", "turn_off", "disconnect"]
    assert device.is_on is False


@pytest.mark.asyncio
async def test_shutdown_off_is_safe_when_never_connected_and_disconnects_if_turn_off_fails() -> (
    None
):
    device = FakeTapoDevice(on_turn_off=KasaException("network drop"))
    unconnected = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(device),
    )
    await unconnected.shutdown_off()
    assert device.events == []

    connected = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(device),
    )
    with pytest.raises(ActuatorConnectionError) as exc_info:
        await connected.startup_safe_off()
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True
    await connected.shutdown_off()
    assert device.events == ["turn_off", "turn_off", "disconnect"]


@pytest.mark.asyncio
async def test_shutdown_off_times_out_when_device_hangs() -> None:
    hang = asyncio.Event()

    class HangingDevice(FakeTapoDevice):
        async def turn_off(self) -> dict[str, object]:
            self.events.append("turn_off_start")
            await hang.wait()
            return {}

        async def disconnect(self) -> None:
            self.events.append("disconnect_start")
            await hang.wait()

    device = HangingDevice()
    actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(device),
        shutdown_timeout_seconds=0.05,
    )
    await actuator._ensure_device()
    await asyncio.wait_for(actuator.shutdown_off(), timeout=1.0)
    assert device.events == ["turn_off_start", "disconnect_start"]


@pytest.mark.asyncio
async def test_connect_tapo_device_discovers_updates_and_sanitizes_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "ultra-secret-tapo-pw"
    captured: list[tuple[str, Credentials | None]] = []
    ok_device = FakeTapoDevice()

    async def discover_ok(
        host: str, *, credentials: Credentials | None = None, **kwargs: object
    ) -> FakeTapoDevice:
        captured.append((host, credentials))
        return ok_device

    monkeypatch.setattr(kasa.Discover, "discover_single", discover_ok)
    connected = await connect_tapo_device("192.168.1.50", _make_credentials(secret))
    assert connected is ok_device
    assert ok_device.events == ["update"]
    assert captured[0][0] == "192.168.1.50"
    assert isinstance(captured[0][1], Credentials)
    assert captured[0][1].username == "user@example.com"
    assert captured[0][1].password == secret

    # Auth failure during update disconnects device and never leaks password or chaining
    auth_device = FakeTapoDevice(on_update=AuthenticationError(f"bad login {secret}"))

    async def discover_auth_fail(
        host: str, *, credentials: Credentials | None = None, **kwargs: object
    ) -> FakeTapoDevice:
        return auth_device

    monkeypatch.setattr(kasa.Discover, "discover_single", discover_auth_fail)
    with pytest.raises(ActuatorAuthError) as auth_exc:
        await connect_tapo_device("192.168.1.50", _make_credentials(secret))
    assert secret not in str(auth_exc.value)
    assert auth_exc.value.__cause__ is None
    assert auth_exc.value.__suppress_context__ is True
    assert auth_device.events == ["update", "disconnect"]

    # CancelledError during update still disconnects device
    cancel_device = FakeTapoDevice(on_update=asyncio.CancelledError())

    async def discover_cancel(
        host: str, *, credentials: Credentials | None = None, **kwargs: object
    ) -> FakeTapoDevice:
        return cancel_device

    monkeypatch.setattr(kasa.Discover, "discover_single", discover_cancel)
    with pytest.raises(asyncio.CancelledError):
        await connect_tapo_device("192.168.1.50", _make_credentials(secret))
    assert cancel_device.events == ["update", "disconnect"]

    # Discovery returning None raises sanitized ActuatorConnectionError
    async def discover_none(
        host: str, *, credentials: Credentials | None = None, **kwargs: object
    ) -> Device | None:
        return None

    monkeypatch.setattr(kasa.Discover, "discover_single", discover_none)
    with pytest.raises(ActuatorConnectionError) as none_exc:
        await connect_tapo_device("192.168.1.50", _make_credentials(secret))
    assert secret not in str(none_exc.value)

    # Generic KasaException during discovery never leaks raw message/secret or cause
    async def discover_error(
        host: str, *, credentials: Credentials | None = None, **kwargs: object
    ) -> Device | None:
        raise KasaException(f"failed with {secret}")

    monkeypatch.setattr(kasa.Discover, "discover_single", discover_error)
    with pytest.raises(ActuatorConnectionError) as conn_exc:
        await connect_tapo_device("192.168.1.50", _make_credentials(secret))
    assert secret not in str(conn_exc.value)
    assert conn_exc.value.__cause__ is None
    assert conn_exc.value.__suppress_context__ is True


def test_enforce_relay_safe_pulse_rejects_empty_segments() -> None:
    pulse = DeterrencePulse(segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),), reason="x")
    object.__setattr__(pulse, "segments", ())
    with pytest.raises(ValueError, match="at least one PulseSegment"):
        enforce_relay_safe_pulse(pulse, ActuatorConfig(tapo_host="192.168.1.50"))


@pytest.mark.asyncio
async def test_fire_clamps_segments_to_relay_safe_bounds_and_hard_max_on() -> None:
    config = ActuatorConfig(
        tapo_host="192.168.1.50",
        min_segment_seconds=3.0,
        hard_max_on_seconds=6.0,
    )
    pulse = DeterrencePulse(
        segments=(
            PulseSegment(on_seconds=0.5, off_seconds=0.0),
            PulseSegment(on_seconds=30.0, off_seconds=1.0),
        ),
        reason="confirmed_bird",
    )

    clamped = enforce_relay_safe_pulse(pulse, config)
    assert clamped == (
        PulseSegment(on_seconds=3.0, off_seconds=3.0),
        PulseSegment(on_seconds=6.0, off_seconds=3.0),
    )

    now = 0.0
    sleeps: list[float] = []
    timeline: list[tuple[str, float]] = []

    class RecordingDevice(FakeTapoDevice):
        async def turn_on(self) -> dict[str, object]:
            timeline.append(("turn_on", now))
            return await super().turn_on()

        async def turn_off(self) -> dict[str, object]:
            timeline.append(("turn_off", now))
            return await super().turn_off()

    rec_device = RecordingDevice()

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=config,
        device_factory=lambda _h, _c: _return_device(rec_device),
        sleep=fake_sleep,
        clock=lambda: now,
    )

    await actuator.startup_safe_off()
    now += 10.0
    await actuator.fire(pulse)

    assert sleeps == [3.0, 3.0, 6.0, 3.0]
    assert timeline == [
        ("turn_off", 0.0),
        ("turn_on", 10.0),
        ("turn_off", 13.0),
        ("turn_on", 16.0),
        ("turn_off", 22.0),
    ]


@pytest.mark.asyncio
async def test_fire_waits_remaining_off_cooldown_across_back_to_back_calls() -> None:
    config = ActuatorConfig(
        tapo_host="192.168.1.50",
        min_segment_seconds=3.0,
        hard_max_on_seconds=10.0,
    )
    now = 0.0
    sleeps: list[float] = []
    timeline: list[tuple[str, float]] = []

    class RecordingDevice(FakeTapoDevice):
        async def turn_on(self) -> dict[str, object]:
            timeline.append(("turn_on", now))
            return await super().turn_on()

        async def turn_off(self) -> dict[str, object]:
            timeline.append(("turn_off", now))
            return await super().turn_off()

    rec_device = RecordingDevice()

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=config,
        device_factory=lambda _h, _c: _return_device(rec_device),
        sleep=fake_sleep,
        clock=lambda: now,
    )

    await actuator.startup_safe_off()
    now += 1.0
    await actuator.fire(
        DeterrencePulse(segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),), reason="test")
    )

    assert sleeps == [2.0, 3.0, 3.0]
    assert timeline == [
        ("turn_off", 0.0),
        ("turn_on", 3.0),
        ("turn_off", 6.0),
    ]


@pytest.mark.asyncio
async def test_fire_enforces_hard_max_on_timeout_and_reports_accurate_off_status() -> None:
    config = ActuatorConfig(
        tapo_host="192.168.1.50",
        min_segment_seconds=3.0,
        hard_max_on_seconds=3.0,
    )
    hang_forever = asyncio.Event()

    async def stalling_sleep(_seconds: float) -> None:
        await hang_forever.wait()

    ok_device = FakeTapoDevice()
    ok_actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=config,
        device_factory=lambda _h, _c: _return_device(ok_device),
        sleep=stalling_sleep,
    )
    with pytest.raises(ActuatorTimeoutError) as ok_exc:
        await ok_actuator.fire(
            DeterrencePulse(
                segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),),
                reason="timeout-test",
            )
        )
    assert "forced OFF" in str(ok_exc.value)
    assert ok_exc.value.__cause__ is None
    assert ok_exc.value.__suppress_context__ is True
    assert ok_device.events == ["turn_on", "turn_off"]

    fail_device = FakeTapoDevice(on_turn_off=KasaException("plug unreachable"))
    fail_actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=config,
        device_factory=lambda _h, _c: _return_device(fail_device),
        sleep=stalling_sleep,
    )
    with pytest.raises(ActuatorTimeoutError) as fail_exc:
        await fail_actuator.fire(
            DeterrencePulse(
                segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),),
                reason="timeout-fail-off",
            )
        )
    assert "forced OFF" not in str(fail_exc.value)
    assert "could not confirm OFF" in str(fail_exc.value)
    assert fail_device.events == ["turn_on", "turn_off"]


@pytest.mark.asyncio
async def test_fire_accounts_for_slow_and_hanging_turn_on_within_hard_max_on() -> None:
    config = ActuatorConfig(
        tapo_host="192.168.1.50",
        min_segment_seconds=3.0,
        hard_max_on_seconds=5.0,
    )
    now = 0.0
    sleeps: list[float] = []

    class SlowTurnOnDevice(FakeTapoDevice):
        async def turn_on(self) -> dict[str, object]:
            nonlocal now
            self.events.append("turn_on")
            now += 1.5
            self.is_on = True
            return {}

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    slow_device = SlowTurnOnDevice()
    slow_actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=config,
        device_factory=lambda _h, _c: _return_device(slow_device),
        sleep=fake_sleep,
        clock=lambda: now,
    )
    await slow_actuator.fire(
        DeterrencePulse(segments=(PulseSegment(on_seconds=5.0, off_seconds=3.0),), reason="slow")
    )
    # 1.5s elapsed during turn_on leaves 3.5s of hard_max_on_seconds=5.0s budget.
    assert sleeps == [3.5, 3.0]
    assert slow_device.events == ["turn_on", "turn_off"]

    # turn_on consuming >= hard_max_on_seconds immediately forces OFF and raises timeout.
    class TooSlowTurnOnDevice(FakeTapoDevice):
        async def turn_on(self) -> dict[str, object]:
            nonlocal now
            self.events.append("turn_on")
            now += 5.0
            self.is_on = True
            return {}

    too_slow_device = TooSlowTurnOnDevice()
    too_slow_actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=config,
        device_factory=lambda _h, _c: _return_device(too_slow_device),
        sleep=fake_sleep,
        clock=lambda: now,
    )
    with pytest.raises(ActuatorTimeoutError, match="forced OFF"):
        await too_slow_actuator.fire(
            DeterrencePulse(
                segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),),
                reason="too-slow",
            )
        )
    assert too_slow_device.events == ["turn_on", "turn_off"]

    # Hanging turn_on triggers hard max-ON timeout and calls turn_off.
    class HangingTurnOnDevice(FakeTapoDevice):
        async def turn_on(self) -> dict[str, object]:
            self.events.append("turn_on_start")
            self.is_on = True
            await asyncio.Event().wait()
            return {}

    hang_device = HangingTurnOnDevice()
    hang_actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(
            tapo_host="192.168.1.50",
            min_segment_seconds=3.0,
            hard_max_on_seconds=3.0,
        ),
        device_factory=lambda _h, _c: _return_device(hang_device),
    )
    with pytest.raises(ActuatorTimeoutError, match="forced OFF"):
        await hang_actuator.fire(
            DeterrencePulse(
                segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),),
                reason="hang-turn-on",
            )
        )
    assert hang_device.events == ["turn_on_start", "turn_off"]
    assert hang_device.is_on is False


@pytest.mark.asyncio
async def test_fire_allows_on_seconds_equal_to_hard_max_on_with_minor_jitter() -> None:
    device = FakeTapoDevice()

    async def jittery_sleep(seconds: float) -> None:
        if "turn_off" not in device.events:
            await asyncio.sleep(seconds + 0.01)

    actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(
            tapo_host="192.168.1.50",
            min_segment_seconds=3.0,
            hard_max_on_seconds=3.0,
        ),
        device_factory=lambda _h, _c: _return_device(device),
        sleep=jittery_sleep,
    )
    await actuator.fire(
        DeterrencePulse(segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),), reason="exact")
    )
    assert device.events == ["turn_on", "turn_off"]


@pytest.mark.asyncio
async def test_fire_turns_off_on_mid_pulse_exception_and_sanitizes_turn_on_errors() -> None:
    pulse = DeterrencePulse(
        segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),),
        reason="error-test",
    )

    device = FakeTapoDevice()

    async def exploding_sleep(_seconds: float) -> None:
        raise RuntimeError("sleep boom")

    actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(device),
        sleep=exploding_sleep,
    )
    with pytest.raises(RuntimeError, match="sleep boom"):
        await actuator.fire(pulse)
    assert device.events == ["turn_on", "turn_off"]
    assert device.is_on is False

    secret = "raw-secret-in-exc"
    auth_fail_device = FakeTapoDevice(on_turn_on=AuthenticationError(f"denied {secret}"))
    auth_actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(secret),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(auth_fail_device),
    )
    with pytest.raises(ActuatorAuthError) as auth_exc:
        await auth_actuator.fire(pulse)
    assert secret not in str(auth_exc.value)
    assert auth_exc.value.__cause__ is None
    assert auth_exc.value.__suppress_context__ is True
    assert auth_fail_device.events == ["turn_on", "turn_off"]

    off_fail_device = FakeTapoDevice(on_turn_off=KasaException(f"off failed {secret}"))

    async def instant_sleep(_seconds: float) -> None:
        return None

    off_actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(secret),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(off_fail_device),
        sleep=instant_sleep,
    )
    with pytest.raises(ActuatorConnectionError) as off_exc:
        await off_actuator.fire(pulse)
    assert secret not in str(off_exc.value)
    assert off_exc.value.__cause__ is None
    assert off_exc.value.__suppress_context__ is True
    assert off_fail_device.events == ["turn_on", "turn_off"]


@pytest.mark.asyncio
async def test_fire_completes_async_turn_off_and_records_clock_on_double_cancellation() -> None:
    turn_off_completed = False
    turn_off_started = asyncio.Event()
    started_on_dwell = asyncio.Event()
    now = 42.0

    class SlowOffDevice(FakeTapoDevice):
        async def turn_off(self) -> dict[str, object]:
            nonlocal turn_off_completed
            self.events.append("turn_off_start")
            turn_off_started.set()
            await asyncio.sleep(0.08)
            self.is_on = False
            turn_off_completed = True
            self.events.append("turn_off_done")
            return {}

    device = SlowOffDevice()

    async def waiting_sleep(_seconds: float) -> None:
        started_on_dwell.set()
        await asyncio.Event().wait()

    actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(device),
        sleep=waiting_sleep,
        clock=lambda: now,
    )

    task = asyncio.create_task(
        actuator.fire(
            DeterrencePulse(
                segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),),
                reason="cancel-test",
            )
        )
    )
    await started_on_dwell.wait()
    task.cancel()
    await turn_off_started.wait()
    # Second and third cancellations arrive while turn_off() is still running.
    task.cancel()
    await asyncio.sleep(0.01)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert turn_off_completed is True
    assert device.is_on is False
    assert device.events == ["turn_on", "turn_off_start", "turn_off_done"]
    assert actuator._last_off_monotonic == 42.0
    assert actuator.last_off_confirmed is True


@pytest.mark.asyncio
async def test_fire_distinguishes_kasa_timeout_and_bounds_recovery_turn_off() -> None:
    pulse = DeterrencePulse(
        segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),),
        reason="kasa-timeout",
    )
    kasa_timeout_device = FakeTapoDevice(on_turn_on=kasa.TimeoutError("rpc timeout"))
    kasa_actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(kasa_timeout_device),
    )
    with pytest.raises(ActuatorConnectionError) as conn_exc:
        await kasa_actuator.fire(pulse)
    assert conn_exc.value.__cause__ is None
    assert conn_exc.value.__suppress_context__ is True
    assert kasa_timeout_device.events == ["turn_on", "turn_off"]

    hang_off_cancelled = False

    class HangOffAfterTurnOnError(FakeTapoDevice):
        async def turn_on(self) -> dict[str, object]:
            self.events.append("turn_on")
            raise KasaException("boom")

        async def turn_off(self) -> dict[str, object]:
            nonlocal hang_off_cancelled
            self.events.append("turn_off_start")
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                hang_off_cancelled = True
                raise
            return {}

    hang_device = HangOffAfterTurnOnError()
    hang_actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(hang_device),
        shutdown_timeout_seconds=0.05,
    )
    with pytest.raises(ActuatorConnectionError):
        await asyncio.wait_for(hang_actuator.fire(pulse), timeout=1.0)
    assert hang_device.events == ["turn_on", "turn_off_start"]
    assert hang_off_cancelled is True
    assert hang_actuator.last_off_confirmed is False


@pytest.mark.parametrize("use_fallback", [False, True])
@pytest.mark.parametrize("handler_kind", ["custom", "sig_ign"])
def test_tapo_deterrent_actuator_preserves_custom_and_sig_ign_handlers(
    monkeypatch: pytest.MonkeyPatch,
    use_fallback: bool,
    handler_kind: str,
) -> None:
    if use_fallback:
        orig_new_event_loop = asyncio.new_event_loop

        def _new_loop_without_signal_handler() -> asyncio.AbstractEventLoop:
            loop = orig_new_event_loop()

            def _raise_not_implemented(*_args: object, **_kwargs: object) -> None:
                raise NotImplementedError("fallback test")

            monkeypatch.setattr(loop, "add_signal_handler", _raise_not_implemented)
            return loop

        monkeypatch.setattr(asyncio, "new_event_loop", _new_loop_without_signal_handler)

    def _custom_handler(_signum: int, _frame: object) -> None:
        return None

    previous = signal.getsignal(signal.SIGTERM)
    if handler_kind == "custom":
        signal.signal(signal.SIGTERM, _custom_handler)
    else:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    initial_handler = signal.getsignal(signal.SIGTERM)
    try:
        device = FakeTapoDevice()
        now = 0.0

        async def fake_sleep(seconds: float) -> None:
            nonlocal now
            now += seconds

        actuator = TapoDeterrentActuator(
            host="192.168.1.50",
            credentials=_make_credentials(),
            config=ActuatorConfig(tapo_host="192.168.1.50"),
            device_factory=lambda _h, _c: _return_device(device),
            sleep=fake_sleep,
            clock=lambda: now,
        )
        try:
            actuator.startup_safe_off()
        finally:
            actuator.shutdown_off()

        assert signal.getsignal(signal.SIGTERM) is initial_handler
    finally:
        signal.signal(signal.SIGTERM, previous)


@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM"])
def test_tapo_deterrent_actuator_turns_off_on_repeated_signal_and_restores_handlers(
    sig: str,
) -> None:
    signum = getattr(signal, sig)
    previous_handler = signal.getsignal(signum)

    class SlowOffDevice(FakeTapoDevice):
        async def turn_off(self) -> dict[str, object]:
            self.events.append("turn_off_start")
            signal.raise_signal(signum)
            await asyncio.sleep(0.03)
            self.is_on = False
            self.events.append("turn_off_done")
            return {}

    device = SlowOffDevice()

    async def signal_during_dwell(_seconds: float) -> None:
        signal.raise_signal(signum)
        await asyncio.Event().wait()

    actuator = TapoDeterrentActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(device),
        sleep=signal_during_dwell,
    )
    typed_port: DeterrentActuator = actuator

    with pytest.raises(SignalInterruptedError) as exc_info:
        try:
            typed_port.fire(
                DeterrencePulse(
                    segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),),
                    reason="signal-test",
                )
            )
        finally:
            typed_port.shutdown_off()

    assert exc_info.value.signum == signum
    assert exc_info.value.off_confirmed is True
    assert "turned OFF" in str(exc_info.value)
    assert signal.getsignal(signum) == previous_handler
    assert device.is_on is False
    assert device.events == [
        "turn_on",
        "turn_off_start",
        "turn_off_done",
        "turn_off_start",
        "turn_off_done",
        "disconnect",
    ]


def test_tapo_deterrent_actuator_reports_unconfirmed_off_when_turn_off_fails_on_signal() -> None:
    device = FakeTapoDevice(on_turn_off=KasaException("relay offline"))

    async def signal_during_dwell(_seconds: float) -> None:
        signal.raise_signal(signal.SIGTERM)
        await asyncio.Event().wait()

    actuator = TapoDeterrentActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(device),
        sleep=signal_during_dwell,
    )

    with pytest.raises(SignalInterruptedError) as exc_info:
        try:
            actuator.fire(
                DeterrencePulse(
                    segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),),
                    reason="signal-off-fail",
                )
            )
        finally:
            actuator.shutdown_off()

    assert exc_info.value.off_confirmed is False
    assert "turned OFF" not in str(exc_info.value)
    assert "could not confirm OFF" in str(exc_info.value)
    assert device.events == ["turn_on", "turn_off", "turn_off", "disconnect"]


def test_tapo_deterrent_actuator_happy_path_and_idempotent_shutdown() -> None:
    device = FakeTapoDevice()
    now = 0.0

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    actuator = TapoDeterrentActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(device),
        sleep=fake_sleep,
        clock=lambda: now,
    )

    try:
        actuator.startup_safe_off()
        actuator.fire(
            DeterrencePulse(
                segments=(PulseSegment(on_seconds=3.0, off_seconds=3.0),),
                reason="sync-test",
            )
        )
    finally:
        actuator.shutdown_off()
        actuator.shutdown_off()

    assert device.events == ["turn_off", "turn_on", "turn_off", "turn_off", "disconnect"]
    assert device.is_on is False


@pytest.mark.asyncio
async def test_await_shielded_preserves_outer_cancel_during_drain_and_before_timeout() -> None:
    # 1) Outer cancellation arriving during _cancel_and_drain keeps draining and returns True.
    drain_started = asyncio.Event()
    drain_finished = False

    async def _slow_cleanup() -> None:
        nonlocal drain_finished
        drain_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.03)
            drain_finished = True
            raise

    drain_target = asyncio.create_task(_slow_cleanup())
    drain_runner = asyncio.create_task(_cancel_and_drain(drain_target))
    await drain_started.wait()
    await asyncio.sleep(0)
    drain_runner.cancel()
    outer_cancelled = await drain_runner
    assert outer_cancelled is True
    assert drain_finished is True
    assert drain_target.done() is True

    # 2) Cancel arriving before timeout in _await_shielded raises CancelledError, not TimeoutError.
    started = asyncio.Event()
    cleanup_done = False

    async def _hang_then_slow_cancel() -> None:
        nonlocal cleanup_done
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.02)
            cleanup_done = True
            raise

    shielded_task = asyncio.create_task(_await_shielded(_hang_then_slow_cancel(), timeout=0.05))
    await started.wait()
    shielded_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await shielded_task
    assert cleanup_done is True

    # 3) Cancel arriving during shutdown_off() propagates CancelledError after disconnecting.
    turn_off_started = asyncio.Event()

    class SlowShutdownDevice(FakeTapoDevice):
        async def turn_off(self) -> dict[str, object]:
            self.events.append("turn_off_start")
            turn_off_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.events.append("turn_off_cancelled")
                raise
            return {}

    device = SlowShutdownDevice()
    actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(device),
        shutdown_timeout_seconds=0.05,
    )
    await actuator._ensure_device()
    shutdown_task = asyncio.create_task(actuator.shutdown_off())
    await turn_off_started.wait()
    shutdown_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await shutdown_task
    assert device.events == ["turn_off_start", "turn_off_cancelled", "disconnect"]


@pytest.mark.asyncio
async def test_await_shielded_no_self_capture_on_timeout_after_cancel() -> None:
    # 1) Task whose cleanup ignores/outlives drain window is cancelled once and exits promptly.
    started = asyncio.Event()
    release_stubborn = asyncio.Event()
    cancel_count = 0

    async def _stubborn_coro() -> None:
        nonlocal cancel_count
        started.set()
        while not release_stubborn.is_set():
            try:
                await release_stubborn.wait()
            except asyncio.CancelledError:
                cancel_count += 1

    stubborn_task = asyncio.create_task(_await_shielded(_stubborn_coro(), timeout=0.05))
    await started.wait()
    stubborn_task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stubborn_task, timeout=0.25)
    finally:
        release_stubborn.set()
    assert cancel_count == 1

    # 2) Task raising non-CancelledError during drain still propagates CancelledError.
    err_started = asyncio.Event()

    async def _raises_on_cancel() -> None:
        err_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("cleanup boom") from None

    err_task = asyncio.create_task(_await_shielded(_raises_on_cancel(), timeout=0.05))
    await err_started.wait()
    err_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(err_task, timeout=0.25)

    # 2b) shutdown_off() also propagates CancelledError when turn_off() raises during drain.
    off_started = asyncio.Event()

    class RaiseOnCancelOffDevice(FakeTapoDevice):
        async def turn_off(self) -> dict[str, object]:
            self.events.append("turn_off_start")
            off_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.events.append("turn_off_kasa_error")
                raise KasaException("off failed during cancel") from None
            return {}

    device = RaiseOnCancelOffDevice()
    actuator = AsyncTapoActuator(
        host="192.168.1.50",
        credentials=_make_credentials(),
        config=ActuatorConfig(tapo_host="192.168.1.50"),
        device_factory=lambda _h, _c: _return_device(device),
        shutdown_timeout_seconds=0.05,
    )
    await actuator._ensure_device()
    shutdown_task = asyncio.create_task(actuator.shutdown_off())
    await off_started.wait()
    shutdown_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(shutdown_task, timeout=0.25)
    assert device.events == ["turn_off_start", "turn_off_kasa_error", "disconnect"]

    # 3) Outer cancellation arriving during _cancel_and_drain inside _await_shielded finishes drain.
    drain_started = asyncio.Event()
    drain_finished = False

    async def _slow_drain_coro() -> None:
        nonlocal drain_finished
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            drain_started.set()
            await asyncio.sleep(0.03)
            drain_finished = True
            raise

    drain_task = asyncio.create_task(_await_shielded(_slow_drain_coro(), timeout=0.03))
    await drain_started.wait()
    drain_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(drain_task, timeout=0.25)
    assert drain_finished is True
