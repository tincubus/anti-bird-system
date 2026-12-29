"""Local-LAN TP-Link Tapo P100/P110 Deterrent actuator adapter (ADR-0002)."""

from __future__ import annotations

import asyncio
import contextlib
import math
import signal
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine
from types import FrameType
from typing import Any, Protocol

from kasa import AuthenticationError, Credentials, Discover, KasaException

from anti_bird.config import ActuatorConfig
from anti_bird.domain import DeterrencePulse, PulseSegment
from anti_bird.secrets import TapoCredentials

SleepFn = Callable[[float], Awaitable[None]]
ClockFn = Callable[[], float]

_ABSOLUTE_MIN_SEGMENT_SECONDS = 3.0


class ActuatorError(RuntimeError):
    """Base error for Deterrent actuator failures (messages are safe to display)."""


class ActuatorAuthError(ActuatorError):
    """Raised when local-LAN authentication with the Tapo smart plug fails."""


class ActuatorConnectionError(ActuatorError):
    """Raised when the Tapo smart plug cannot be reached or controlled."""


class ActuatorTimeoutError(ActuatorError):
    """Raised when an ON segment exceeds the hard max-ON software timeout."""


class SignalInterruptedError(KeyboardInterrupt):
    """Raised when SIGINT or SIGTERM interrupts a running Tapo operation after safe OFF."""

    def __init__(self, signum: int) -> None:
        self.signum = signum
        sig_name = signal.Signals(signum).name
        super().__init__(f"Interrupted by {sig_name}; Deterrent turned OFF.")


class TapoDeviceProtocol(Protocol):
    """Async subset of python-kasa Device used by the Tapo actuator adapter."""

    async def update(self) -> None:
        """Refresh device state from the smart plug."""
        ...

    async def turn_on(self) -> object:
        """Switch the smart plug relay ON."""
        ...

    async def turn_off(self) -> object:
        """Switch the smart plug relay OFF."""
        ...

    async def disconnect(self) -> None:
        """Close underlying device transport resources."""
        ...


TapoDeviceFactory = Callable[[str, TapoCredentials], Awaitable[TapoDeviceProtocol]]


def _translate_device_error(host: str, exc: BaseException, *, action: str) -> ActuatorError:
    if isinstance(exc, AuthenticationError):
        return ActuatorAuthError(
            f"Tapo authentication failed for {host} during {action}. "
            "Verify TAPO_USERNAME and TAPO_PASSWORD."
        )
    return ActuatorConnectionError(
        f"Tapo device error for {host} during {action} ({type(exc).__name__})."
    )


def enforce_relay_safe_pulse(
    pulse: DeterrencePulse,
    config: ActuatorConfig,
) -> tuple[PulseSegment, ...]:
    """Clamp Deterrence Pulse segments to relay-safe minimum and hard max-ON bounds."""
    if not (
        math.isfinite(config.min_segment_seconds) and math.isfinite(config.hard_max_on_seconds)
    ):
        raise ValueError("Actuator duration bounds must be finite numbers.")
    min_seg = max(_ABSOLUTE_MIN_SEGMENT_SECONDS, config.min_segment_seconds)
    max_on = config.hard_max_on_seconds
    if max_on < min_seg:
        raise ValueError("hard_max_on_seconds must be >= min_segment_seconds.")

    clamped: list[PulseSegment] = []
    for segment in pulse.segments:
        if not (math.isfinite(segment.on_seconds) and math.isfinite(segment.off_seconds)):
            raise ValueError("PulseSegment durations must be finite numbers.")
        on_seconds = min(max(segment.on_seconds, min_seg), max_on)
        off_seconds = max(segment.off_seconds, min_seg)
        clamped.append(PulseSegment(on_seconds=on_seconds, off_seconds=off_seconds))
    return tuple(clamped)


async def connect_tapo_device(host: str, credentials: TapoCredentials) -> TapoDeviceProtocol:
    """Discover and initialize a single local-LAN Tapo smart plug via python-kasa."""
    kasa_creds = Credentials(username=credentials.username, password=credentials.password)
    try:
        device = await Discover.discover_single(host, credentials=kasa_creds)
    except (AuthenticationError, KasaException, OSError) as exc:
        raise _translate_device_error(host, exc, action="discovery") from None

    if device is None:
        raise ActuatorConnectionError(
            f"Tapo device at {host} could not be discovered as a supported plug."
        )

    try:
        await device.update()
    except (AuthenticationError, KasaException, OSError) as exc:
        with contextlib.suppress(KasaException, OSError):
            await device.disconnect()
        raise _translate_device_error(host, exc, action="initialization") from None

    return device


class AsyncTapoActuator:
    """Async Tapo smart plug actuator with relay-safe timing and fail-safe OFF guarantees."""

    def __init__(
        self,
        *,
        host: str,
        credentials: TapoCredentials,
        config: ActuatorConfig,
        device_factory: TapoDeviceFactory = connect_tapo_device,
        sleep: SleepFn = asyncio.sleep,
        clock: ClockFn = time.monotonic,
    ) -> None:
        self._host = host
        self._credentials = credentials
        self._config = config
        self._device_factory = device_factory
        self._sleep = sleep
        self._clock = clock
        self._device: TapoDeviceProtocol | None = None
        self._last_off_monotonic: float | None = None

    async def _ensure_device(self) -> TapoDeviceProtocol:
        if self._device is None:
            self._device = await self._device_factory(self._host, self._credentials)
        return self._device

    async def _turn_off_shielded(self, device: TapoDeviceProtocol) -> None:
        task = asyncio.create_task(device.turn_off())
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await task
            raise
        self._last_off_monotonic = self._clock()

    async def _safe_turn_off_best_effort(self, device: TapoDeviceProtocol) -> None:
        with contextlib.suppress(AuthenticationError, KasaException, OSError):
            await self._turn_off_shielded(device)

    async def startup_safe_off(self) -> None:
        """Connect if needed and immediately force the smart plug OFF."""
        device = await self._ensure_device()
        try:
            await self._turn_off_shielded(device)
        except (AuthenticationError, KasaException, OSError) as exc:
            raise _translate_device_error(self._host, exc, action="startup_safe_off") from None

    async def _wait_off_cooldown(self, min_seg: float) -> None:
        if self._last_off_monotonic is None:
            return
        elapsed = self._clock() - self._last_off_monotonic
        if elapsed < min_seg:
            remaining = min_seg - max(0.0, elapsed)
            await self._sleep(remaining)

    async def fire(self, pulse: DeterrencePulse) -> None:
        """Execute a relay-safe Deterrence Pulse with hard max-ON timeout and guaranteed OFF."""
        safe_segments = enforce_relay_safe_pulse(pulse, self._config)
        min_seg = max(_ABSOLUTE_MIN_SEGMENT_SECONDS, self._config.min_segment_seconds)
        device = await self._ensure_device()

        await self._wait_off_cooldown(min_seg)
        for segment in safe_segments:
            off_attempted = False
            try:
                try:
                    await device.turn_on()
                except (AuthenticationError, KasaException, OSError) as exc:
                    raise _translate_device_error(self._host, exc, action="turn_on") from None

                try:
                    await asyncio.wait_for(
                        self._sleep(segment.on_seconds),
                        timeout=self._config.hard_max_on_seconds,
                    )
                except TimeoutError:
                    raise ActuatorTimeoutError(
                        f"Tapo Deterrence Pulse exceeded hard max-ON timeout "
                        f"({self._config.hard_max_on_seconds}s) for {self._host}; forced OFF."
                    ) from None

                off_attempted = True
                try:
                    await self._turn_off_shielded(device)
                except (AuthenticationError, KasaException, OSError) as exc:
                    raise _translate_device_error(self._host, exc, action="turn_off") from None
            finally:
                if not off_attempted:
                    await self._safe_turn_off_best_effort(device)

            await self._sleep(segment.off_seconds)

    async def shutdown_off(self) -> None:
        """Attempt to force the smart plug OFF and always close its connection."""
        device = self._device
        if device is None:
            return
        self._device = None
        try:
            await self._safe_turn_off_best_effort(device)
        finally:
            with contextlib.suppress(AuthenticationError, KasaException, OSError):
                await device.disconnect()


class TapoDeterrentActuator:
    """Synchronous DeterrentActuator wrapper over AsyncTapoActuator with SIGINT/SIGTERM safety."""

    def __init__(
        self,
        *,
        host: str,
        credentials: TapoCredentials,
        config: ActuatorConfig,
        device_factory: TapoDeviceFactory = connect_tapo_device,
        sleep: SleepFn = asyncio.sleep,
        clock: ClockFn = time.monotonic,
    ) -> None:
        self._async = AsyncTapoActuator(
            host=host,
            credentials=credentials,
            config=config,
            device_factory=device_factory,
            sleep=sleep,
            clock=clock,
        )
        self._loop: asyncio.AbstractEventLoop | None = None

    def _get_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
        return self._loop

    def _run_cancellable(
        self,
        coro: Coroutine[Any, Any, None],
        *,
        allow_signal_cancel: bool,
    ) -> None:
        loop = self._get_loop()
        task = loop.create_task(coro)
        received_signal: int | None = None
        is_main = threading.current_thread() is threading.main_thread()
        previous_handlers: dict[signal.Signals, Any] = {}

        def _handle_signal(signum: int, _frame: FrameType | None) -> None:
            nonlocal received_signal
            if received_signal is None:
                received_signal = signum
            if not task.done():
                loop.call_soon_threadsafe(task.cancel)

        if is_main:
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.getsignal(sig)
                handler: Any = _handle_signal if allow_signal_cancel else signal.SIG_IGN
                signal.signal(sig, handler)

        try:
            loop.run_until_complete(task)
        except asyncio.CancelledError:
            if received_signal is not None:
                raise SignalInterruptedError(received_signal) from None
            raise
        finally:
            if is_main:
                for sig, prev in previous_handlers.items():
                    signal.signal(sig, prev)

    def startup_safe_off(self) -> None:
        """Connect if needed and immediately force the smart plug OFF."""
        self._run_cancellable(self._async.startup_safe_off(), allow_signal_cancel=True)

    def fire(self, pulse: DeterrencePulse) -> None:
        """Execute a relay-safe Deterrence Pulse with signal-safe OFF guarantees."""
        self._run_cancellable(self._async.fire(pulse), allow_signal_cancel=True)

    def shutdown_off(self) -> None:
        """Force the smart plug OFF, disconnect, and close the owned event loop."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            self._run_cancellable(self._async.shutdown_off(), allow_signal_cancel=False)
        finally:
            self._loop = None
            loop.close()
