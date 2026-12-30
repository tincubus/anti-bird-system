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
                return True, _frame_image(val)
            # Reaching the next read guarantees frame 40 was already recorded in the mailbox.
            backlog_loaded.set()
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

    backward_polled = threading.Event()
    backward_active = threading.Event()
    backward_polls = 0

    class _PollingClock(VirtualClock):
        def monotonic(self) -> float:
            nonlocal backward_polls
            value = super().monotonic()
            if backward_active.is_set():
                backward_polls += 1
                if backward_polls >= 2:
                    backward_polled.set()
            return value

    clock = _PollingClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=10.0)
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
        backward_active.set()
        assert backward_polled.wait(timeout=2.0)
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
    timeout_clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)
    wait_calls: list[float] = []
    factory_calls = 0

    def _advancing_wait(delay: float) -> bool:
        wait_calls.append(delay)
        timeout_clock.advance_monotonic_only(delay)
        return False

    def _always_fail(_url: str) -> _RepeatingFrameCapture:
        nonlocal factory_calls
        factory_calls += 1
        raise RuntimeError(secret_url)

    timeout_source = RtspFrameSource(
        endpoint=_endpoint(secret_url, redacted_url),
        config=CameraConfig(
            host="192.168.1.25",
            reconnect_initial_seconds=0.5,
            reconnect_max_seconds=1.0,
            stale_frame_timeout_seconds=10.0,
        ),
        clock=timeout_clock,
        capture_factory=_always_fail,
        wait_fn=_advancing_wait,
    )
    with pytest.raises(RtspStreamError) as exc_info:
        timeout_source.read_one(timeout_seconds=0.1)
    assert redacted_url in str(exc_info.value)
    assert secret_pw not in str(exc_info.value)
    assert secret_url not in str(exc_info.value)
    assert factory_calls >= 1

    # Calling read_one() on an already-closed source must raise immediately.
    with pytest.raises(RtspStreamError, match="closed"):
        timeout_source.read_one(timeout_seconds=1.0)

    for bad_timeout in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="timeout_seconds"):
            timeout_source.read_one(timeout_seconds=bad_timeout)


def test_rtsp_source_read_one_respects_deadline_without_overrunning_watchdog() -> None:
    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)
    hung_started = threading.Event()
    unblock = threading.Event()
    factory_calls = 0
    errors: list[str] = []
    waits: list[float] = []

    class _HungCapture:
        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            hung_started.set()
            unblock.wait(timeout=2.0)
            return False, None

        def release(self) -> None:
            return None

    def _factory(_url: str) -> _HungCapture:
        nonlocal factory_calls
        factory_calls += 1
        return _HungCapture()

    def _wait_advancing_clock(delay: float) -> bool:
        waits.append(delay)
        clock.advance_monotonic_only(delay)
        return False

    source = RtspFrameSource(
        endpoint=_endpoint(),
        config=CameraConfig(
            host="192.168.1.25",
            reconnect_initial_seconds=5.0,
            reconnect_max_seconds=30.0,
            stale_frame_timeout_seconds=1.0,
        ),
        clock=clock,
        capture_factory=_factory,
        on_error=errors.append,
        wait_fn=_wait_advancing_clock,
    )

    def _expire_clock() -> None:
        assert hung_started.wait(timeout=2.0)
        clock.advance_monotonic_only(1.5)

    advancer = threading.Thread(target=_expire_clock, daemon=True)
    advancer.start()
    try:
        with pytest.raises(RtspStreamError):
            source.read_one(timeout_seconds=1.2)
    finally:
        unblock.set()
        source.close()
        advancer.join(timeout=2.0)

    # Deadline (1.2s) already expired before watchdog could spawn a second capture.
    assert factory_calls == 1
    assert waits == []


def test_rtsp_source_read_one_skips_respawn_when_backoff_meets_remaining_deadline() -> None:
    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)
    hung_started = threading.Event()
    unblock = threading.Event()
    factory_calls = 0
    waits: list[float] = []

    class _HungCapture:
        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            hung_started.set()
            unblock.wait(timeout=2.0)
            return False, None

        def release(self) -> None:
            return None

    def _factory(_url: str) -> _HungCapture:
        nonlocal factory_calls
        factory_calls += 1
        return _HungCapture()

    def _wait_advancing_clock(delay: float) -> bool:
        waits.append(delay)
        clock.advance_monotonic_only(delay)
        return False

    source = RtspFrameSource(
        endpoint=_endpoint(),
        config=CameraConfig(
            host="192.168.1.25",
            reconnect_initial_seconds=0.4,
            reconnect_max_seconds=2.0,
            stale_frame_timeout_seconds=1.0,
        ),
        clock=clock,
        capture_factory=_factory,
        wait_fn=_wait_advancing_clock,
    )

    def _trip_before_deadline() -> None:
        assert hung_started.wait(timeout=2.0)
        # Advance to 1.1s (< 1.5s deadline, >= 1.0s stale timeout -> remaining == 0.4 == delay).
        clock.advance_monotonic_only(1.1)

    advancer = threading.Thread(target=_trip_before_deadline, daemon=True)
    advancer.start()
    try:
        with pytest.raises(RtspStreamError):
            source.read_one(timeout_seconds=1.5)
    finally:
        unblock.set()
        source.close()
        advancer.join(timeout=2.0)

    assert waits == [pytest.approx(0.4)]
    assert factory_calls == 1


def test_rtsp_source_caps_retired_threads_on_repeated_watchdog_trips() -> None:
    unblock = threading.Event()
    started_count = 0
    started_lock = threading.Lock()
    first_started = threading.Event()
    second_started = threading.Event()
    third_poll_after_cap = threading.Event()
    cap_message_seen = threading.Event()
    errors: list[str] = []

    class _AlwaysHungCapture:
        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            nonlocal started_count
            with started_lock:
                started_count += 1
                if started_count == 1:
                    first_started.set()
                elif started_count == 2:
                    second_started.set()
            unblock.wait(timeout=3.0)
            return False, None

        def release(self) -> None:
            return None

    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)

    def _on_error(msg: str) -> None:
        errors.append(msg)
        if "retired-thread cap" in msg:
            cap_message_seen.set()

    def _wait_and_signal(_delay: float) -> bool:
        return False

    source = RtspFrameSource(
        endpoint=_endpoint(),
        config=CameraConfig(
            host="192.168.1.25",
            reconnect_initial_seconds=0.01,
            reconnect_max_seconds=0.01,
            stale_frame_timeout_seconds=1.0,
        ),
        clock=clock,
        capture_factory=lambda _url: _AlwaysHungCapture(),
        on_error=_on_error,
        wait_fn=_wait_and_signal,
    )

    def _drive_trips() -> None:
        assert first_started.wait(timeout=2.0)
        # Trip watchdog -> retires gen 1 (retired=1) and spawns gen 2.
        clock.advance_monotonic_only(2.0)
        assert second_started.wait(timeout=2.0)
        # Trip watchdog again -> gen 2 retired (retired=2 == cap), must NOT spawn gen 3.
        clock.advance_monotonic_only(2.0)
        assert cap_message_seen.wait(timeout=2.0)
        # Trip watchdog a third time to prove cap holds and no duplicate spam/spawn happens.
        clock.advance_monotonic_only(2.0)
        third_poll_after_cap.set()
        source.close()

    driver = threading.Thread(target=_drive_trips, daemon=True)
    driver.start()
    try:
        assert list(source.frames()) == []
    finally:
        unblock.set()
        source.close()
        driver.join(timeout=2.0)

    assert third_poll_after_cap.is_set()
    assert started_count == 2
    assert sum("retired-thread cap" in msg for msg in errors) == 1
    assert all("super-secret-pw" not in msg for msg in errors)


def test_rtsp_source_skips_consumer_watchdog_during_backoff_sleep() -> None:
    in_backoff = threading.Event()
    release_backoff = threading.Event()
    backoff_polls = 0
    backoff_polled = threading.Event()
    errors: list[str] = []
    factory_calls = 0

    class _PollingClock(VirtualClock):
        def monotonic(self) -> float:
            nonlocal backoff_polls
            val = super().monotonic()
            if in_backoff.is_set():
                backoff_polls += 1
                if backoff_polls >= 3:
                    backoff_polled.set()
            return val

    clock_obj = _PollingClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)

    def _wait_fn(delay: float) -> bool:
        if delay >= 1.0:
            in_backoff.set()
            release_backoff.wait(timeout=2.0)
        return False

    class _HealthyCapture:
        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            return True, _frame_image(66)

        def release(self) -> None:
            return None

    def _factory(_url: str) -> _HealthyCapture:
        nonlocal factory_calls
        factory_calls += 1
        if factory_calls == 1:
            raise RuntimeError("transient outage")
        return _HealthyCapture()

    source = RtspFrameSource(
        endpoint=_endpoint(),
        config=CameraConfig(
            host="192.168.1.25",
            reconnect_initial_seconds=30.0,
            reconnect_max_seconds=30.0,
            stale_frame_timeout_seconds=10.0,
        ),
        clock=clock_obj,
        capture_factory=_factory,
        on_error=errors.append,
        wait_fn=_wait_fn,
    )

    def _advance_during_backoff() -> None:
        assert in_backoff.wait(timeout=2.0)
        # Advance past stale_frame_timeout_seconds while reader is legitimately sleeping backoff.
        clock_obj.advance_monotonic_only(25.0)
        assert backoff_polled.wait(timeout=2.0)
        release_backoff.set()

    driver = threading.Thread(target=_advance_during_backoff, daemon=True)
    driver.start()
    try:
        frame = next(source.frames())
        assert int(frame.image[0, 0, 0]) == 66
    finally:
        release_backoff.set()
        source.close()
        driver.join(timeout=2.0)

    assert factory_calls == 2
    assert not any("stale-frame watchdog" in msg for msg in errors)


def test_rtsp_source_rejects_invalid_frame_shapes_and_survives_raising_on_error() -> None:
    calls = 0
    done = threading.Event()

    class _BadShapeThenGoodCapture:
        def __init__(self, payload: NDArray[np.uint8]) -> None:
            self._payload = payload
            self._sent = False

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            if not self._sent:
                self._sent = True
                return True, self._payload
            done.wait(timeout=2.0)
            return False, None

        def release(self) -> None:
            return None

    bad_payloads = (
        np.zeros((4,), dtype=np.uint8),  # 1D
        np.zeros((1, 4, 4, 3), dtype=np.uint8),  # 4D
        np.zeros((4, 4, 2), dtype=np.uint8),  # 2 channels
    )
    error_calls = 0

    def _raising_on_error(_msg: str) -> None:
        nonlocal error_calls
        error_calls += 1
        raise RuntimeError("broken stderr pipe")

    def _factory(_url: str) -> _BadShapeThenGoodCapture:
        nonlocal calls
        idx = calls
        calls += 1
        if idx < len(bad_payloads):
            return _BadShapeThenGoodCapture(bad_payloads[idx])
        return _BadShapeThenGoodCapture(_frame_image(91))

    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=0.0)
    source = RtspFrameSource(
        endpoint=_endpoint(),
        config=CameraConfig(
            host="192.168.1.25",
            reconnect_initial_seconds=0.01,
            reconnect_max_seconds=0.05,
        ),
        clock=clock,
        capture_factory=_factory,
        on_error=_raising_on_error,
        wait_fn=lambda _d: False,
    )
    try:
        frame = next(source.frames())
        assert int(frame.image[0, 0, 0]) == 91
    finally:
        done.set()
        source.close()

    assert calls == 4
    assert error_calls == 3


def test_rtsp_source_handles_backwards_clock_jump_during_sample_pacing() -> None:
    first_seen = threading.Event()
    done = threading.Event()
    waits: list[float] = []

    class _TwoFrameCapture:
        def __init__(self) -> None:
            self._sent = 0

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, NDArray[np.uint8] | None]:
            if self._sent == 0:
                self._sent += 1
                return True, _frame_image(11)
            if self._sent == 1:
                assert first_seen.wait(timeout=2.0)
                self._sent += 1
                return True, _frame_image(22)
            done.wait(timeout=2.0)
            return False, None

        def release(self) -> None:
            return None

    clock = VirtualClock(start_wall=datetime(2026, 12, 30, 9, 0, 0), start_monotonic=10.0)
    source = RtspFrameSource(
        endpoint=_endpoint(),
        config=CameraConfig(host="192.168.1.25", sample_fps=2.0),
        clock=clock,
        capture_factory=lambda _url: _TwoFrameCapture(),
        wait_fn=_make_wait_recorder(waits),
    )
    received: list[int] = []
    try:
        for frame in source.frames():
            received.append(int(frame.image[0, 0, 0]))
            if len(received) == 1:
                clock.advance_monotonic_only(-5.0)
                first_seen.set()
            else:
                break
    finally:
        first_seen.set()
        done.set()
        source.close()

    assert received == [11, 22]
    assert waits == []


def test_open_cv2_capture_sets_buffer_and_timeout_properties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cv2

    from anti_bird.adapters.rtsp_source import _open_cv2_capture

    props: list[tuple[int, float]] = []
    calls: list[tuple[object, ...]] = []

    class _FakeCv2Cap:
        def set(self, prop: int, value: float) -> bool:
            props.append((prop, value))
            return True

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, None]:
            return False, None

        def release(self) -> None:
            return None

    def _fake_video_capture(*args: object) -> _FakeCv2Cap:
        calls.append(args)
        return _FakeCv2Cap()

    monkeypatch.setattr(cv2, "VideoCapture", _fake_video_capture)
    cap = _open_cv2_capture("rtsp://example/stream2", timeout_ms=4500)
    assert cap.isOpened() is True
    assert dict(props)[cv2.CAP_PROP_BUFFERSIZE] == 1

    expected_params: list[int] = []
    open_prop = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
    read_prop = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
    if open_prop is not None:
        expected_params.extend([open_prop, 4500])
    if read_prop is not None:
        expected_params.extend([read_prop, 4500])
    if expected_params:
        assert calls == [("rtsp://example/stream2", getattr(cv2, "CAP_ANY", 0), expected_params)]
    else:
        assert calls == [("rtsp://example/stream2",)]

    # Open/read timeout params are NOT passed via post-open capture.set().
    if open_prop is not None:
        assert open_prop not in dict(props)
    if read_prop is not None:
        assert read_prop not in dict(props)

    # Without timeout_ms, falls back cleanly to 1-arg VideoCapture(url).
    calls.clear()
    _open_cv2_capture("rtsp://example/stream2")
    assert calls == [("rtsp://example/stream2",)]

    # Extremely large timeout_ms is clamped to signed 32-bit int max.
    calls.clear()
    _open_cv2_capture("rtsp://example/stream2", timeout_ms=9_999_999_999)
    if expected_params:
        params = calls[0][2]
        assert isinstance(params, list)
        assert params[1] == 2_147_483_647
        if len(params) >= 4:
            assert params[3] == 2_147_483_647
