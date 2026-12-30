"""Resilient RTSP FrameSource adapter with latest-frame draining, backoff, and watchdog."""

from __future__ import annotations

import contextlib
import math
import threading
import time
from collections.abc import Callable, Iterator
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from anti_bird.config import CameraConfig
from anti_bird.domain import Frame
from anti_bird.ports import Clock
from anti_bird.secrets import RtspEndpoint

StreamErrorCallback = Callable[[str], None]
WaitFn = Callable[[float], bool]

_DEFAULT_POLL_INTERVAL_SECONDS = 0.05
_CLOSE_JOIN_TIMEOUT_SECONDS = 2.0
_MAX_BACKOFF_EXPONENT = 60


class RtspStreamError(RuntimeError):
    """Raised when an RTSP stream operation fails (messages contain redacted URLs only)."""


class VideoCaptureProtocol(Protocol):
    """Subset of OpenCV VideoCapture used by RtspFrameSource."""

    def isOpened(self) -> bool:  # noqa: N802
        """Return True if the capture backend opened successfully."""
        ...

    def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
        """Read the next frame from the stream."""
        ...

    def release(self) -> None:
        """Release underlying capture resources."""
        ...


VideoCaptureFactory = Callable[[str], VideoCaptureProtocol]


class _Cv2CaptureAdapter:
    """Thin adapter around cv2.VideoCapture matching VideoCaptureProtocol."""

    def __init__(self, capture: cv2.VideoCapture) -> None:
        self._capture = capture

    def isOpened(self) -> bool:  # noqa: N802
        return bool(self._capture.isOpened())

    def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
        ok, frame = self._capture.read()
        if not ok or frame is None:
            return False, None
        return True, np.asarray(frame, dtype=np.uint8)

    def release(self) -> None:
        self._capture.release()


def _open_cv2_capture(url: str) -> VideoCaptureProtocol:
    capture = cv2.VideoCapture(url)
    buffer_prop = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
    if buffer_prop is not None:
        with contextlib.suppress(Exception):
            capture.set(buffer_prop, 1)
    return _Cv2CaptureAdapter(capture)


def _is_valid_frame(image: object) -> bool:
    return (
        isinstance(image, np.ndarray)
        and image.size > 0
        and image.dtype == np.uint8
    )


class RtspFrameSource:
    """Reads live frames from an RTSP stream while draining stale buffered frames."""

    def __init__(
        self,
        endpoint: RtspEndpoint,
        config: CameraConfig,
        clock: Clock,
        *,
        capture_factory: VideoCaptureFactory = _open_cv2_capture,
        on_error: StreamErrorCallback | None = None,
        wait_fn: WaitFn | None = None,
        stop_event: threading.Event | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._config = config
        self._clock = clock
        self._capture_factory = capture_factory
        self._on_error = on_error
        self._wait_fn = wait_fn
        self._stop_event = stop_event if stop_event is not None else threading.Event()

        self._cond = threading.Condition(threading.Lock())
        self._latest_frame: Frame | None = None
        self._latest_sequence: int = 0
        self._next_frame_sequence: int = 0
        self._last_fresh_monotonic: float = self._clock.monotonic()
        self._attempt: int = 0
        self._generation: int = 0
        self._active_gen_stop: threading.Event | None = None
        self._reader_thread: threading.Thread | None = None
        self._closed: bool = False

    def _emit_error(self, message: str) -> None:
        if self._on_error is not None:
            with contextlib.suppress(Exception):
                self._on_error(message)

    def _backoff_delay(self, attempt: int) -> float:
        exponent = min(attempt, _MAX_BACKOFF_EXPONENT)
        return min(
            self._config.reconnect_initial_seconds * (2**exponent),
            self._config.reconnect_max_seconds,
        )

    def _should_stop(self, gen_stop: threading.Event) -> bool:
        return self._closed or self._stop_event.is_set() or gen_stop.is_set()

    def _wait_interruptible(self, delay: float, gen_stop: threading.Event | None) -> bool:
        if delay <= 0.0:
            return self._closed or self._stop_event.is_set() or (
                gen_stop is not None and gen_stop.is_set()
            )
        if self._wait_fn is not None:
            interrupted = bool(self._wait_fn(delay))
            return (
                interrupted
                or self._closed
                or self._stop_event.is_set()
                or (gen_stop is not None and gen_stop.is_set())
            )
        if gen_stop is not None:
            return gen_stop.wait(delay) or self._closed or self._stop_event.is_set()
        return self._stop_event.wait(delay) or self._closed

    def _start_reader_locked(self, *, reset_watchdog: bool) -> None:
        if self._closed or self._stop_event.is_set():
            return
        self._generation += 1
        generation = self._generation
        gen_stop = threading.Event()
        self._active_gen_stop = gen_stop
        if reset_watchdog:
            self._last_fresh_monotonic = self._clock.monotonic()
        thread = threading.Thread(
            target=self._reader_loop,
            args=(generation, gen_stop),
            name=f"anti-bird-rtsp-{generation}",
            daemon=True,
        )
        self._reader_thread = thread
        thread.start()

    def _ensure_started(self) -> None:
        with self._cond:
            if self._reader_thread is None and not self._closed and not self._stop_event.is_set():
                self._start_reader_locked(reset_watchdog=True)

    def _next_backoff_locked(self) -> float:
        delay = self._backoff_delay(self._attempt)
        self._attempt += 1
        return delay

    def _record_fresh_frame(
        self,
        generation: int,
        gen_stop: threading.Event,
        image: NDArray[np.uint8],
    ) -> None:
        now_wall = self._clock.now()
        now_mono = self._clock.monotonic()
        copied = image.copy()
        with self._cond:
            if generation != self._generation or self._should_stop(gen_stop):
                return
            seq = self._next_frame_sequence
            self._next_frame_sequence += 1
            self._latest_frame = Frame(
                image=copied,
                timestamp=now_wall,
                monotonic_time=now_mono,
                sequence=seq,
            )
            self._latest_sequence += 1
            self._last_fresh_monotonic = now_mono
            self._attempt = 0
            self._cond.notify_all()

    def _check_reader_watchdog(self, generation: int, gen_stop: threading.Event) -> float | None:
        now_mono = self._clock.monotonic()
        with self._cond:
            if generation != self._generation or self._should_stop(gen_stop):
                return None
            elapsed = now_mono - self._last_fresh_monotonic
            if elapsed < 0.0:
                self._last_fresh_monotonic = now_mono
                return None
            if elapsed < self._config.stale_frame_timeout_seconds:
                return None
            delay = self._next_backoff_locked()
            self._last_fresh_monotonic = now_mono
        self._emit_error(
            f"RTSP stale-frame watchdog triggered for {self._endpoint.redacted_url} "
            f"after {elapsed:.1f}s without fresh frames; reconnecting in {delay:.1f}s."
        )
        return delay

    def _report_reconnect(
        self, generation: int, gen_stop: threading.Event, detail: str
    ) -> float | None:
        with self._cond:
            if generation != self._generation or self._should_stop(gen_stop):
                return None
            delay = self._next_backoff_locked()
            self._last_fresh_monotonic = self._clock.monotonic()
        self._emit_error(
            f"RTSP stream error for {self._endpoint.redacted_url} "
            f"({detail}); reconnecting in {delay:.1f}s."
        )
        return delay

    def _reader_loop(self, generation: int, gen_stop: threading.Event) -> None:
        while not self._should_stop(gen_stop):
            capture: VideoCaptureProtocol | None = None
            reconnect_delay: float | None = None
            try:
                try:
                    capture = self._capture_factory(self._endpoint.url)
                except Exception as exc:
                    reconnect_delay = self._report_reconnect(
                        generation, gen_stop, type(exc).__name__
                    )
                else:
                    try:
                        opened = capture.isOpened()
                    except Exception as exc:
                        reconnect_delay = self._report_reconnect(
                            generation, gen_stop, type(exc).__name__
                        )
                    else:
                        if not opened:
                            reconnect_delay = self._report_reconnect(
                                generation, gen_stop, "capture failed to open"
                            )
                        else:
                            reconnect_delay = self._drain_capture(
                                capture, generation, gen_stop
                            )
            finally:
                if capture is not None:
                    with contextlib.suppress(Exception):
                        capture.release()

            if self._should_stop(gen_stop):
                return
            if reconnect_delay is not None and self._wait_interruptible(
                reconnect_delay, gen_stop
            ):
                return
            with self._cond:
                if generation == self._generation and not self._should_stop(gen_stop):
                    self._last_fresh_monotonic = self._clock.monotonic()

    def _drain_capture(
        self,
        capture: VideoCaptureProtocol,
        generation: int,
        gen_stop: threading.Event,
    ) -> float | None:
        while not self._should_stop(gen_stop):
            try:
                ok, raw_frame = capture.read()
            except Exception as exc:
                return self._report_reconnect(generation, gen_stop, type(exc).__name__)

            if self._should_stop(gen_stop):
                return None

            if not ok:
                return self._report_reconnect(generation, gen_stop, "stream read failed")

            if raw_frame is not None and _is_valid_frame(raw_frame):
                self._record_fresh_frame(generation, gen_stop, raw_frame)
                continue

            watchdog_delay = self._check_reader_watchdog(generation, gen_stop)
            if watchdog_delay is not None:
                return watchdog_delay
            return self._report_reconnect(generation, gen_stop, "empty or invalid frame")
        return None

    def _handle_consumer_watchdog(self, last_seen_gen: int) -> bool:
        """Retire a hung reader generation if stale timeout elapsed; return True if tripped."""
        now_mono = self._clock.monotonic()
        with self._cond:
            if self._closed or self._stop_event.is_set():
                return False
            if self._generation != last_seen_gen:
                return False
            elapsed = now_mono - self._last_fresh_monotonic
            if elapsed < 0.0:
                self._last_fresh_monotonic = now_mono
                return False
            if elapsed < self._config.stale_frame_timeout_seconds:
                return False
            old_stop = self._active_gen_stop
            if old_stop is not None:
                old_stop.set()
            self._generation += 1
            delay = self._next_backoff_locked()
            self._last_fresh_monotonic = now_mono

        self._emit_error(
            f"RTSP stale-frame watchdog triggered for {self._endpoint.redacted_url} "
            f"after {elapsed:.1f}s without fresh frames; reconnecting in {delay:.1f}s."
        )
        if self._wait_interruptible(delay, None):
            return True
        with self._cond:
            if not self._closed and not self._stop_event.is_set():
                self._start_reader_locked(reset_watchdog=True)
        return True

    def frames(self) -> Iterator[Frame]:
        """Yield only the newest live frame paced by sample_fps until stopped or closed."""
        self._ensure_started()
        sample_interval = 1.0 / self._config.sample_fps
        last_yielded_seq = 0
        last_yield_monotonic: float | None = None

        while True:
            with self._cond:
                if self._closed or self._stop_event.is_set():
                    return
                current_gen = self._generation
                if self._latest_sequence == last_yielded_seq:
                    self._cond.wait(timeout=_DEFAULT_POLL_INTERVAL_SECONDS)
                    if self._closed or self._stop_event.is_set():
                        return
                    if self._latest_sequence == last_yielded_seq:
                        should_check_watchdog = True
                    else:
                        should_check_watchdog = False
                else:
                    should_check_watchdog = False

            if should_check_watchdog:
                self._handle_consumer_watchdog(current_gen)
                continue

            if last_yield_monotonic is not None:
                now_mono = self._clock.monotonic()
                elapsed = now_mono - last_yield_monotonic
                if elapsed < 0.0:
                    last_yield_monotonic = now_mono
                elif elapsed < sample_interval:
                    remaining = sample_interval - elapsed
                    if self._wait_interruptible(remaining, None):
                        return

            with self._cond:
                if self._closed or self._stop_event.is_set():
                    return
                frame = self._latest_frame
                seq = self._latest_sequence
                if frame is None or seq == last_yielded_seq:
                    continue
                last_yielded_seq = seq
                last_yield_monotonic = self._clock.monotonic()
            yield frame

    def read_one(self, timeout_seconds: float = 10.0) -> Frame:
        """Grab the first valid live frame within timeout_seconds and close cleanly."""
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be a finite positive number.")

        deadline = time.monotonic() + timeout_seconds
        try:
            self._ensure_started()
            while True:
                remaining = deadline - time.monotonic()
                with self._cond:
                    if self._latest_frame is not None:
                        return self._latest_frame
                    if self._closed or self._stop_event.is_set():
                        break
                    if remaining <= 0.0:
                        break
                    current_gen = self._generation
                    self._cond.wait(timeout=min(remaining, _DEFAULT_POLL_INTERVAL_SECONDS))
                    if self._latest_frame is not None:
                        return self._latest_frame
                self._handle_consumer_watchdog(current_gen)
        finally:
            self.close()

        raise RtspStreamError(
            f"Timed out waiting for a live frame from {self._endpoint.redacted_url} "
            f"after {timeout_seconds:.1f}s."
        )

    def close(self) -> None:
        """Stop the reader thread and wake any waiters (idempotent)."""
        with self._cond:
            self._closed = True
            self._stop_event.set()
            if self._active_gen_stop is not None:
                self._active_gen_stop.set()
            thread = self._reader_thread
            self._reader_thread = None
            self._cond.notify_all()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=_CLOSE_JOIN_TIMEOUT_SECONDS)
