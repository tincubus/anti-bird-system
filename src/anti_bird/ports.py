"""External boundary Protocol interfaces (seams) for the detection pipeline."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import datetime
from typing import Protocol

from anti_bird.domain import Detection, DeterrencePulse, Frame


class Clock(Protocol):
    """Time source providing local wall-clock time and monotonic elapsed seconds."""

    def now(self) -> datetime:
        """Return the current local wall-clock timestamp."""
        ...

    def monotonic(self) -> float:
        """Return monotonically increasing elapsed time in seconds."""
        ...


class FrameSource(Protocol):
    """Stream or replay source yielding camera frames."""

    def frames(self) -> Iterator[Frame]:
        """Yield frames sequentially until exhaustion or interruption."""
        ...

    def close(self) -> None:
        """Release underlying capture resources."""
        ...


class ObjectDetector(Protocol):
    """Detector producing labeled bounding boxes for a frame."""

    def detect(self, frame: Frame) -> Sequence[Detection]:
        """Run detection on the provided frame."""
        ...


class DeterrentActuator(Protocol):
    """Hardware or dry-run actuator executing Deterrence Pulse commands (ADR-0002)."""

    def startup_safe_off(self) -> None:
        """Ensure the Deterrent starts in a safe OFF state."""
        ...

    def fire(self, pulse: DeterrencePulse) -> None:
        """Execute a Deterrence Pulse command."""
        ...

    def shutdown_off(self) -> None:
        """Force the Deterrent OFF during shutdown or failure handling."""
        ...
