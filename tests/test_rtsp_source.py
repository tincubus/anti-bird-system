from __future__ import annotations

import threading
from collections.abc import Callable
from datetime import datetime

import numpy as np
import pytest
from numpy.typing import NDArray

from anti_bird.adapters.rtsp_source import RtspFrameSource, RtspStreamError
from anti_bird.config import CameraConfig
from anti_bird.secrets import RtspEndpoint
from tests.fakes import VirtualClock


def _frame_image(value: int) -> NDArray[np.uint8]:
    return np.full((4, 4, 3), value, dtype=np.uint8)


def _endpoint(
    raw_url: str = "rtsp://camuser:super-secret-pw@192.168.1.25:554/stream2",
    redacted_url: str = "rtsp://***:***@192.168.1.25:554/stream2",
) -> RtspEndpoint:
    return RtspEndpoint(url=raw_url, redacted_url=redacted_url)


def _make_wait_recorder(delays: list[float]) -> Callable[[float], bool]:
    def _wait(delay: float) -> bool:
        delays.append(delay)
        return False

    return _wait


def test_rtsp_source_drains_stale_frames_and_keeps_capture_owner_thread_safe() -> None:
    first_delivered = threading.Event()
    backlog_loaded = threading.Event()
    release_tail = threading.Event()
    owner_violations: list[str] = []

    class _BurstCapture:
        def __init__(self) -> None:
            self._owner_thread: int | None = None
            self._index = 0
            self.released = False

        def _check_owner(self, op: str) -> None:
            tid = threading.get_ident()
            if self._owner_thread is None:
                self._owner_thread = tid
            elif self._owner_thread != tid:
                owner_violations.append(
                    f"{op} called from thread {tid}, owner {self._owner_thread}"
                )

        def isOpened(self) -> bool:  # noqa: N802
            self._check_owner("isOpened")
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            self._check_owner("read")
            if self._index == 0:
                self._index += 1
                return True, _frame_image(10)
            if self._index == 1:
                assert first_delivered.wait(timeout=2.0)
            if 1 <= self._index <= 4:
                val = self._index * 10
                self._index += 1
                if self._index == 5:
                    backlog_loaded.set()
                return True, _frame_image(val)
            release_tail.wait(timeout=2.0)
            return False, None

        def release(self) -> None:
            self._check_owner("release")
            self.released = True

    cap = _BurstCapture()
    seen_urls: list[str] = []

    def _factory(url: str) -> _BurstCapture:
        seen_urls.append(url)
        return cap

    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)
    config = CameraConfig(
        host="192.168.1.25",
        sample_fps=100.0,
        reconnect_initial_seconds=0.05,
        reconnect_max_seconds=0.1,
        stale_frame_timeout_seconds=5.0,
    )
    stop_event = threading.Event()
    source = RtspFrameSource(
        endpoint=_endpoint(),
        config=config,
        clock=clock,
        capture_factory=_factory,
        stop_event=stop_event,
    )

    received: list[int] = []
    try:
        for frame in source.frames():
            received.append(int(frame.image[0, 0, 0]))
            if len(received) == 1:
                first_delivered.set()
                assert backlog_loaded.wait(timeout=2.0)
                # Give reader thread a moment to settle latest frame into mailbox.
                threading.Event().wait(0.02)
                clock.advance(0.05)
            else:
                break
    finally:
        release_tail.set()
        source.close()
        source.close()  # idempotent

    assert seen_urls == ["rtsp://camuser:super-secret-pw@192.168.1.25:554/stream2"]
    assert received == [10, 40]
    assert cap.released is True
    assert owner_violations == []


def test_rtsp_source_reconnects_with_exponential_backoff_redacts_errors_and_resets() -> None:
    secret_pw = "super-secret-pw"
    secret_url = f"rtsp://camuser:{secret_pw}@192.168.1.25:554/stream2"
    redacted_url = "rtsp://***:***@192.168.1.25:554/stream2"
    backoff_delays: list[float] = []
    errors: list[str] = []
    released_caps: list[str] = []
    call_count = 0
    stop_event = threading.Event()
    first_frame_seen = threading.Event()
    wait_after_second_frame = threading.Event()

    class _ScriptedCapture:
        def __init__(
            self,
            name: str,
            *,
            opened: bool = True,
            reads: list[tuple[bool, NDArray[np.uint8] | None] | Exception],
            wait_before_second_read: bool = False,
        ) -> None:
            self._name = name
            self._opened = opened
            self._reads = list(reads)
            self._wait_before_second_read = wait_before_second_read
            self._read_count = 0

        def isOpened(self) -> bool:  # noqa: N802
            return self._opened

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            if self._wait_before_second_read and self._read_count == 1:
                assert first_frame_seen.wait(timeout=2.0)
            self._read_count += 1
            if not self._reads:
                wait_after_second_frame.wait(timeout=2.0)
                return False, None
            item = self._reads.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        def release(self) -> None:
            released_caps.append(self._name)

    def _factory(_url: str) -> _ScriptedCapture:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError(f"connect failed for {secret_url}")
        if call_count == 2:
            return _ScriptedCapture("unopened", opened=False, reads=[])
        if call_count == 3:
            return _ScriptedCapture(
                "empty_read",
                reads=[(True, np.empty((0, 0, 3), dtype=np.uint8))],
            )
        if call_count == 4:
            return _ScriptedCapture(
                "exc_read",
                reads=[OSError(f"reset on {secret_url}")],
            )
        if call_count == 5:
            # First valid frame resets attempt counter, then fails to verify reset backoff.
            return _ScriptedCapture(
                "recover_then_drop",
                reads=[
                    (True, _frame_image(77)),
                    (False, None),
                ],
                wait_before_second_read=True,
            )
        return _ScriptedCapture(
            "final",
            reads=[(True, _frame_image(99))],
        )

    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)
    config = CameraConfig(
        host="192.168.1.25",
        sample_fps=1000.0,
        reconnect_initial_seconds=1.0,
        reconnect_max_seconds=5.0,
        stale_frame_timeout_seconds=10.0,
    )
    source = RtspFrameSource(
        endpoint=_endpoint(secret_url, redacted_url),
        config=config,
        clock=clock,
        capture_factory=_factory,
        on_error=errors.append,
        wait_fn=_make_wait_recorder(backoff_delays),
        stop_event=stop_event,
    )

    received: list[int] = []
    try:
        for frame in source.frames():
            received.append(int(frame.image[0, 0, 0]))
            clock.advance(0.01)
            if len(received) == 1:
                first_frame_seen.set()
            elif len(received) == 2:
                break
    finally:
        first_frame_seen.set()
        wait_after_second_frame.set()
        source.close()

    assert received == [77, 99]
    # Attempt sequence: 1.0, 2.0, 4.0, 5.0 (capped), valid frame resets -> 1.0!
    assert backoff_delays[:5] == [1.0, 2.0, 4.0, 5.0, 1.0]
    assert len(errors) >= 5
    for msg in errors:
        assert redacted_url in msg
        assert secret_pw not in msg
        assert "camuser" not in msg
        assert secret_url not in msg
        assert "connect failed" not in msg
        assert "reset on" not in msg
    assert set(released_caps) == {
        "unopened",
        "empty_read",
        "exc_read",
        "recover_then_drop",
        "final",
    }


def test_rtsp_source_watchdog_recovers_from_hung_capture_and_ignores_backwards_clock() -> None:
    hung_started = threading.Event()
    unblock_hung = threading.Event()
    hung_released = threading.Event()
    recovered_done = threading.Event()
    errors: list[str] = []
    backoff_delays: list[float] = []
    redacted_url = "rtsp://***:***@192.168.1.25:554/stream2"
    call_count = 0

    class _HungThenHealthyCapture:
        def __init__(self, is_hung: bool) -> None:
            self._is_hung = is_hung
            self._sent = False

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            if self._is_hung:
                hung_started.set()
                unblock_hung.wait(timeout=3.0)
                return True, _frame_image(1)
            if not self._sent:
                self._sent = True
                return True, _frame_image(88)
            recovered_done.wait(timeout=2.0)
            return False, None

        def release(self) -> None:
            if self._is_hung:
                hung_released.set()

    def _factory(_url: str) -> _HungThenHealthyCapture:
        nonlocal call_count
        call_count += 1
        return _HungThenHealthyCapture(is_hung=(call_count == 1))

    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=10.0)
    config = CameraConfig(
        host="192.168.1.25",
        sample_fps=100.0,
        reconnect_initial_seconds=0.5,
        reconnect_max_seconds=4.0,
        stale_frame_timeout_seconds=5.0,
    )
    source = RtspFrameSource(
        endpoint=_endpoint(redacted_url=redacted_url),
        config=config,
        clock=clock,
        capture_factory=_factory,
        on_error=errors.append,
        wait_fn=_make_wait_recorder(backoff_delays),
    )

    frame_values: list[int] = []

    def _advance_clock() -> None:
        assert hung_started.wait(timeout=2.0)
        # Non-monotonic backwards jump must NOT trip watchdog.
        clock.advance_monotonic_only(-3.0)
        threading.Event().wait(0.08)
        assert not errors
        # Jump past stale_frame_timeout_seconds to trigger watchdog recovery.
        clock.advance_monotonic_only(6.0)

    advancer = threading.Thread(target=_advance_clock, daemon=True)
    advancer.start()
    try:
        for frame in source.frames():
            frame_values.append(int(frame.image[0, 0, 0]))
            break
    finally:
        recovered_done.set()
        unblock_hung.set()
        source.close()
        advancer.join(timeout=2.0)

    assert hung_released.wait(timeout=2.0)
    assert frame_values == [88]
    assert call_count >= 2
    assert backoff_delays == [0.5]
    assert any("stale-frame watchdog" in msg and redacted_url in msg for msg in errors)
    assert all("super-secret-pw" not in msg for msg in errors)


def test_rtsp_source_reader_watchdog_triggers_on_stale_invalid_reads() -> None:
    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)
    errors: list[str] = []
    call_count = 0
    done = threading.Event()

    class _StaleThenValidCapture:
        def __init__(self, idx: int) -> None:
            self._idx = idx
            self._sent = False

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            if self._idx == 1:
                clock.advance_monotonic_only(12.0)
                return True, None
            if not self._sent:
                self._sent = True
                return True, _frame_image(55)
            done.wait(timeout=2.0)
            return False, None

        def release(self) -> None:
            return None

    def _factory(_url: str) -> _StaleThenValidCapture:
        nonlocal call_count
        call_count += 1
        return _StaleThenValidCapture(call_count)

    config = CameraConfig(
        host="192.168.1.25",
        sample_fps=100.0,
        reconnect_initial_seconds=0.2,
        reconnect_max_seconds=2.0,
        stale_frame_timeout_seconds=10.0,
    )
    source = RtspFrameSource(
        endpoint=_endpoint(),
        config=config,
        clock=clock,
        capture_factory=_factory,
        on_error=errors.append,
        wait_fn=lambda _d: False,
    )
    try:
        frame = next(source.frames())
        assert int(frame.image[0, 0, 0]) == 55
    finally:
        done.set()
        source.close()

    assert any("stale-frame watchdog" in msg for msg in errors)
    assert all("super-secret-pw" not in msg for msg in errors)


def test_rtsp_source_sample_pacing_and_close_interrupts_backoff() -> None:
    waits: list[float] = []
    first_seen = threading.Event()
    done = threading.Event()

    class _TwoFrameCapture:
        def __init__(self) -> None:
            self._sent = 0

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            if self._sent == 0:
                self._sent += 1
                return True, _frame_image(10)
            if self._sent == 1:
                assert first_seen.wait(timeout=2.0)
                self._sent += 1
                return True, _frame_image(20)
            done.wait(timeout=2.0)
            return False, None

        def release(self) -> None:
            return None

    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)
    pacing_config = CameraConfig(host="192.168.1.25", sample_fps=2.0)
    pacing_source = RtspFrameSource(
        endpoint=_endpoint(),
        config=pacing_config,
        clock=clock,
        capture_factory=lambda _url: _TwoFrameCapture(),
        wait_fn=_make_wait_recorder(waits),
    )
    try:
        frames = []
        for frame in pacing_source.frames():
            frames.append(int(frame.image[0, 0, 0]))
            if len(frames) == 1:
                first_seen.set()
                clock.advance(0.1)  # < 0.5s pacing interval -> waits 0.4s
            else:
                break
    finally:
        first_seen.set()
        done.set()
        pacing_source.close()

    assert frames == [10, 20]
    assert waits == [pytest.approx(0.4)]

    # close() interrupts long backoff immediately instead of waiting 30s.
    failed_once = threading.Event()
    collected: list[int] = []

    def _always_fail(_url: str) -> _TwoFrameCapture:
        failed_once.set()
        raise RuntimeError("offline")

    backoff_source = RtspFrameSource(
        endpoint=_endpoint(),
        config=CameraConfig(
            host="192.168.1.25",
            reconnect_initial_seconds=30.0,
            reconnect_max_seconds=30.0,
        ),
        clock=clock,
        capture_factory=_always_fail,
    )
    consumer = threading.Thread(
        target=lambda: collected.extend(int(f.image[0, 0, 0]) for f in backoff_source.frames()),
        daemon=True,
    )
    consumer.start()
    try:
        assert failed_once.wait(timeout=2.0)
    finally:
        backoff_source.close()
        consumer.join(timeout=2.0)
    assert not consumer.is_alive()
    assert collected == []


def test_rtsp_source_read_one_succeeds_times_out_and_validates_timeout() -> None:
    released = threading.Event()

    class _RepeatingFrameCapture:
        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            return True, _frame_image(42)

        def release(self) -> None:
            released.set()

    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)
    ok_source = RtspFrameSource(
        endpoint=_endpoint(),
        config=CameraConfig(host="192.168.1.25"),
        clock=clock,
        capture_factory=lambda _url: _RepeatingFrameCapture(),
    )
    frame = ok_source.read_one(timeout_seconds=2.0)
    assert int(frame.image[0, 0, 0]) == 42
    assert released.wait(timeout=2.0)

    secret_pw = "read-one-secret"
    secret_url = f"rtsp://cam:{secret_pw}@192.168.1.25:554/stream2"
    redacted_url = "rtsp://***:***@192.168.1.25:554/stream2"
    timeout_source = RtspFrameSource(
        endpoint=_endpoint(secret_url, redacted_url),
        config=CameraConfig(
            host="192.168.1.25",
            reconnect_initial_seconds=0.5,
            reconnect_max_seconds=1.0,
        ),
        clock=clock,
        capture_factory=lambda _url: (_ for _ in ()).throw(RuntimeError(secret_url)),
    )
    with pytest.raises(RtspStreamError) as exc_info:
        timeout_source.read_one(timeout_seconds=0.1)
    assert redacted_url in str(exc_info.value)
    assert secret_pw not in str(exc_info.value)
    assert secret_url not in str(exc_info.value)

    for bad_timeout in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout_seconds"):
            timeout_source.read_one(timeout_seconds=bad_timeout)
