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
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 10.0


class ActuatorError(RuntimeError):
    """Base error for Deterrent actuator failures (messages are safe to display)."""


class ActuatorAuthError(ActuatorError):
    """Raised when local-LAN authentication with the Tapo smart plug fails."""


class ActuatorConnectionError(ActuatorError):
    """Raised when the Tapo smart plug cannot be reached or controlled."""


class ActuatorTimeoutError(ActuatorError):
    """Raised when an ON segment exceeds the hard max-ON software timeout."""


class SignalInterruptedError(KeyboardInterrupt):
    """Raised when SIGINT or SIGTERM interrupts a running Tapo operation."""

    def __init__(self, signum: int, *, off_confirmed: bool) -> None:
        self.signum = signum
        self.off_confirmed = off_confirmed
        sig_name = signal.Signals(signum).name
        status = (
            "Deterrent turned OFF."
            if off_confirmed
            else "OFF command failed — could not confirm OFF."
        )
        super().__init__(f"Interrupted by {sig_name}; {status}")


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


def _format_timeout_message(host: str, max_on_seconds: float, *, off_confirmed: bool) -> str:
    outcome = "forced OFF." if off_confirmed else "OFF command failed — could not confirm OFF."
    return (
        f"Tapo Deterrence Pulse exceeded hard max-ON timeout "
        f"({max_on_seconds}s) for {host}; {outcome}"
    )


async def _await_shielded(
    coro: Coroutine[Any, Any, Any],
    *,
    timeout: float | None = None,
) -> Any:
    """Run `coro` to completion even if the caller task is cancelled multiple times."""
    task = asyncio.create_task(coro)
    cancelled = False
    deadline = None if timeout is None else time.monotonic() + timeout
    while not task.done():
        try:
            if deadline is None:
                await asyncio.shield(task)
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
                    raise TimeoutError("Timed out awaiting shielded operation.")
                await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
        except asyncio.CancelledError:
            cancelled = True

    if task.cancelled():
        raise asyncio.CancelledError
    exc = task.exception()
    if exc is not None:
        raise exc
    result = task.result()
    if cancelled:
        raise asyncio.CancelledError
    return result


def enforce_relay_safe_pulse(
    pulse: DeterrencePulse,
    config: ActuatorConfig,
) -> tuple[PulseSegment, ...]:
    """Clamp Deterrence Pulse segments to relay-safe minimum and hard max-ON bounds."""
    if not pulse.segments:
        raise ValueError("DeterrencePulse must contain at least one PulseSegment.")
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


async def _disconnect_shielded(
    device: TapoDeviceProtocol,
    *,
    timeout: float | None = None,
) -> None:
    with contextlib.suppress(AuthenticationError, KasaException, OSError, TimeoutError):
        await _await_shielded(device.disconnect(), timeout=timeout)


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
        await _disconnect_shielded(device)
        raise _translate_device_error(host, exc, action="initialization") from None
    except BaseException:
        await _disconnect_shielded(device)
        raise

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
        shutdown_timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
    ) -> None:
        if not math.isfinite(shutdown_timeout_seconds) or shutdown_timeout_seconds <= 0.0:
            raise ValueError("shutdown_timeout_seconds must be a finite positive number.")
        self._host = host
        self._credentials = credentials
        self._config = config
        self._device_factory = device_factory
        self._sleep = sleep
        self._clock = clock
        self._shutdown_timeout_seconds = shutdown_timeout_seconds
        self._device: TapoDeviceProtocol | None = None
        self._last_off_monotonic: float | None = None
        self._last_off_confirmed: bool = False

    @property
    def last_off_confirmed(self) -> bool:
        """Whether the most recent relay state transition confirmed the plug is OFF."""
        return self._last_off_confirmed

    async def _ensure_device(self) -> TapoDeviceProtocol:
        if self._device is None:
            self._device = await self._device_factory(self._host, self._credentials)
        return self._device

    async def _turn_off_shielded(
        self,
        device: TapoDeviceProtocol,
        *,
        timeout: float | None = None,
    ) -> None:
        task = asyncio.create_task(device.turn_off())
        cancelled = False
        deadline = None if timeout is None else time.monotonic() + timeout
        while not task.done():
            try:
                if deadline is None:
                    await asyncio.shield(task)
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await task
                        self._last_off_confirmed = False
                        raise TimeoutError("Timed out turning plug OFF.")
                    await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
            except asyncio.CancelledError:
                cancelled = True

        if task.cancelled():
            self._last_off_confirmed = False
            raise asyncio.CancelledError
        exc = task.exception()
        if exc is not None:
            self._last_off_confirmed = False
            raise exc
        self._last_off_monotonic = self._clock()
        self._last_off_confirmed = True
        if cancelled:
            raise asyncio.CancelledError

    async def _safe_turn_off_best_effort(
        self,
        device: TapoDeviceProtocol,
        *,
        timeout: float | None = None,
    ) -> bool:
        try:
            await self._turn_off_shielded(device, timeout=timeout)
        except (AuthenticationError, KasaException, OSError, TimeoutError):
            self._last_off_confirmed = False
            return False
        return True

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
        max_on = self._config.hard_max_on_seconds
        device = await self._ensure_device()

        await self._wait_off_cooldown(min_seg)
        for segment in safe_segments:
            off_attempted = False
            try:
                on_start = self._clock()
                self._last_off_confirmed = False
                try:
                    await asyncio.wait_for(device.turn_on(), timeout=max_on)
                except TimeoutError:
                    off_attempted = True
                    off_confirmed = await self._safe_turn_off_best_effort(device)
                    raise ActuatorTimeoutError(
                        _format_timeout_message(self._host, max_on, off_confirmed=off_confirmed)
                    ) from None
                except (AuthenticationError, KasaException, OSError) as exc:
                    raise _translate_device_error(self._host, exc, action="turn_on") from None

                elapsed_on = max(0.0, self._clock() - on_start)
                remaining_hard = max_on - elapsed_on
                if remaining_hard <= 0.0:
                    off_attempted = True
                    off_confirmed = await self._safe_turn_off_best_effort(device)
                    raise ActuatorTimeoutError(
                        _format_timeout_message(self._host, max_on, off_confirmed=off_confirmed)
                    ) from None

                dwell = min(segment.on_seconds, remaining_hard)
                watchdog_timeout = remaining_hard + min(0.05, remaining_hard * 0.25)
                try:
                    await asyncio.wait_for(self._sleep(dwell), timeout=watchdog_timeout)
                except TimeoutError:
                    off_attempted = True
                    off_confirmed = await self._safe_turn_off_best_effort(device)
                    raise ActuatorTimeoutError(
                        _format_timeout_message(self._host, max_on, off_confirmed=off_confirmed)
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
            await self._safe_turn_off_best_effort(device, timeout=self._shutdown_timeout_seconds)
        finally:
            await _disconnect_shielded(device, timeout=self._shutdown_timeout_seconds)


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
        shutdown_timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
    ) -> None:
        self._async = AsyncTapoActuator(
            host=host,
            credentials=credentials,
            config=config,
            device_factory=device_factory,
            sleep=sleep,
            clock=clock,
            shutdown_timeout_seconds=shutdown_timeout_seconds,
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
        cancel_requested = False
        is_main = threading.current_thread() is threading.main_thread()
        registered_loop_signals: list[signal.Signals] = []
        previous_handlers: dict[signal.Signals, Any] = {}

        def _handle_signal(signum: int) -> None:
            nonlocal received_signal, cancel_requested
            if received_signal is None:
                received_signal = signum
            if allow_signal_cancel and not cancel_requested and not task.done():
                cancel_requested = True
                task.cancel()

        def _fallback_handler(signum: int, _frame: FrameType | None) -> None:
            loop.call_soon_threadsafe(_handle_signal, signum)

        try:
            if is_main:
                for sig in (signal.SIGINT, signal.SIGTERM):
                    try:
                        loop.add_signal_handler(sig, _handle_signal, sig)
                        registered_loop_signals.append(sig)
                    except NotImplementedError:
                        prev = signal.getsignal(sig)
                        if prev is not None:
                            previous_handlers[sig] = prev
                        handler: Any = _fallback_handler if allow_signal_cancel else signal.SIG_IGN
                        signal.signal(sig, handler)

            loop.run_until_complete(task)
        except asyncio.CancelledError:
            if received_signal is not None:
                raise SignalInterruptedError(
                    received_signal,
                    off_confirmed=self._async.last_off_confirmed,
                ) from None
            raise
        finally:
            if is_main:
                for sig in registered_loop_signals:
                    loop.remove_signal_handler(sig)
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
