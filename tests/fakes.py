"""Deterministic test fakes for the four external pipeline boundary seams."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta

import numpy as np
from numpy.typing import NDArray

from anti_bird.domain import Detection, Frame


class VirtualClock:
    """Deterministic Clock with independent wall-clock and monotonic controls."""

    def __init__(self, start_wall: datetime, start_monotonic: float = 0.0) -> None:
        self._wall = start_wall
        self._monotonic = start_monotonic

    def now(self) -> datetime:
        return self._wall

    def monotonic(self) -> float:
        return self._monotonic

    def set(self, wall: datetime, monotonic: float) -> None:
        self._wall = wall
        self._monotonic = monotonic

    def advance(self, seconds: float) -> None:
        self._wall = self._wall + timedelta(seconds=seconds)
        self._monotonic += seconds

    def advance_wall_only(self, seconds: float) -> None:
        self._wall = self._wall + timedelta(seconds=seconds)

    def advance_monotonic_only(self, seconds: float) -> None:
        self._monotonic += seconds


class FakeFrameSource:
    """Yields frames at scripted wall/monotonic timestamps."""

    def __init__(
        self,
        clock: VirtualClock,
        steps: Sequence[tuple[datetime, float]],
        *,
        fail_on_step: int | None = None,
        fail_on_close: bool = False,
    ) -> None:
        self._clock = clock
        self._steps = tuple(steps)
        self._fail_on_step = fail_on_step
        self._fail_on_close = fail_on_close
        self.closed = False

    def frames(self) -> Iterator[Frame]:
        blank: NDArray[np.uint8] = np.zeros((4, 4, 3), dtype=np.uint8)
        for seq, (wall, mono) in enumerate(self._steps):
            if self._fail_on_step == seq:
                raise RuntimeError(f"Frame source failure at frame {seq}")
            self._clock.set(wall, mono)
            yield Frame(image=blank, timestamp=wall, monotonic_time=mono, sequence=seq)

    def close(self) -> None:
        self.closed = True
        if self._fail_on_close:
            raise RuntimeError("Frame source close failure")


class ScriptedDetector:
    """Returns scripted detections keyed by frame sequence number."""

    def __init__(
        self,
        detections_by_seq: dict[int, Sequence[Detection]],
        *,
        fail_on_seq: int | None = None,
    ) -> None:
        self._detections_by_seq = detections_by_seq
        self._fail_on_seq = fail_on_seq

    def detect(self, frame: Frame) -> Sequence[Detection]:
        if self._fail_on_seq == frame.sequence:
            raise RuntimeError(f"Detector failure at frame {frame.sequence}")
        return self._detections_by_seq.get(frame.sequence, ())
