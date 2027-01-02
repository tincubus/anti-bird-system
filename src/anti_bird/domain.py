"""Core domain value objects for the anti-bird system."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

_EPSILON = 1e-9


@dataclass(frozen=True)
class Point:
    """2D coordinate in pixel or normalized [0, 1] space."""

    x: float
    y: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.x) and math.isfinite(self.y)):
            raise ValueError("Point coordinates must be finite numbers.")


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned detection bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(coord) for coord in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("BoundingBox coordinates must be finite numbers.")
        if self.x2 < self.x1:
            raise ValueError(f"BoundingBox x2 ({self.x2}) must be >= x1 ({self.x1}).")
        if self.y2 < self.y1:
            raise ValueError(f"BoundingBox y2 ({self.y2}) must be >= y1 ({self.y1}).")

    @property
    def center(self) -> Point:
        """Return the geometric center of the bounding box."""
        return Point(x=(self.x1 + self.x2) / 2.0, y=(self.y1 + self.y2) / 2.0)


def _point_on_segment(point: Point, a: Point, b: Point) -> bool:
    cross = (point.y - a.y) * (b.x - a.x) - (point.x - a.x) * (b.y - a.y)
    if abs(cross) > _EPSILON * max(1.0, abs(b.x - a.x) + abs(b.y - a.y)):
        return False
    min_x, max_x = (a.x, b.x) if a.x <= b.x else (b.x, a.x)
    min_y, max_y = (a.y, b.y) if a.y <= b.y else (b.y, a.y)
    return (min_x - _EPSILON <= point.x <= max_x + _EPSILON) and (
        min_y - _EPSILON <= point.y <= max_y + _EPSILON
    )


def _validate_frame_dimensions(width: int, height: int) -> None:
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
    ):
        raise ValueError("Frame width and height must be positive integers.")


@dataclass(frozen=True)
class Polygon:
    """Closed polygon defining a Protected Zone."""

    vertices: tuple[Point, ...]
    normalized: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.normalized, bool):
            raise ValueError("Polygon normalized flag must be a boolean.")
        if len(self.vertices) < 3:
            raise ValueError("Protected Zone polygon must have at least 3 vertices.")
        if self.normalized:
            for vertex in self.vertices:
                if not (0.0 <= vertex.x <= 1.0 and 0.0 <= vertex.y <= 1.0):
                    raise ValueError(
                        "Normalized Protected Zone coordinates must be in [0, 1]."
                    )

    def area(self) -> float:
        """Return the absolute polygon area computed via the shoelace formula."""
        total = 0.0
        count = len(self.vertices)
        for index in range(count):
            a = self.vertices[index]
            b = self.vertices[(index + 1) % count]
            total += a.x * b.y - b.x * a.y
        return abs(total) * 0.5

    def to_pixel_polygon(self, width: int, height: int) -> Polygon:
        """Return this polygon expressed in pixel coordinates for a width x height frame."""
        _validate_frame_dimensions(width, height)
        if not self.normalized:
            return self
        return Polygon(
            vertices=tuple(
                Point(x=vertex.x * width, y=vertex.y * height) for vertex in self.vertices
            ),
            normalized=False,
        )

    def to_normalized_polygon(self, width: int, height: int) -> Polygon:
        """Return this polygon expressed in normalized [0, 1] coordinates for a frame."""
        _validate_frame_dimensions(width, height)
        if self.normalized:
            return self
        return Polygon(
            vertices=tuple(
                Point(x=vertex.x / width, y=vertex.y / height) for vertex in self.vertices
            ),
            normalized=True,
        )

    def contains(self, point: Point) -> bool:
        """Return True if point (in the same coordinate space) is inside or on the boundary."""
        inside = False
        count = len(self.vertices)
        for index in range(count):
            a = self.vertices[index]
            b = self.vertices[(index + 1) % count]
            if _point_on_segment(point, a, b):
                return True
            if (a.y > point.y) != (b.y > point.y):
                x_intersect = a.x + (point.y - a.y) * (b.x - a.x) / (b.y - a.y)
                if point.x < x_intersect:
                    inside = not inside
        return inside

    def contains_box_center(self, box: BoundingBox) -> bool:
        """Return True if the pixel bounding box center lies inside a pixel Protected Zone."""
        if self.normalized:
            raise ValueError(
                "Convert normalized Protected Zone to pixel coordinates before testing a "
                "pixel BoundingBox."
            )
        return self.contains(box.center)


@dataclass(frozen=True)
class Detection:
    """Object detection emitted by an ObjectDetector."""

    label: str
    confidence: float
    box: BoundingBox

    def __post_init__(self) -> None:
        if not math.isfinite(self.confidence):
            raise ValueError("Detection confidence must be a finite number.")


@dataclass(frozen=True)
class Frame:
    """Single camera or replayed image frame paired with wall and monotonic timestamps."""

    image: NDArray[np.uint8]
    timestamp: datetime
    monotonic_time: float
    sequence: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.monotonic_time):
            raise ValueError("Frame monotonic_time must be a finite number.")


@dataclass(frozen=True)
class PulseSegment:
    """Single ON/OFF segment within a Deterrence Pulse."""

    on_seconds: float
    off_seconds: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.on_seconds) and math.isfinite(self.off_seconds)):
            raise ValueError("PulseSegment durations must be finite numbers.")
        if self.on_seconds <= 0.0:
            raise ValueError(f"PulseSegment on_seconds ({self.on_seconds}) must be > 0.")
        if self.off_seconds < 0.0:
            raise ValueError(f"PulseSegment off_seconds ({self.off_seconds}) must be >= 0.")


@dataclass(frozen=True)
class DeterrencePulse:
    """Bounded, randomized activation command emitted to a Deterrent actuator."""

    segments: tuple[PulseSegment, ...]
    reason: str

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("DeterrencePulse must contain at least one PulseSegment.")


class DecisionKind(StrEnum):
    """Outcome categories produced by the pipeline and trigger policy for a frame."""

    SKIPPED_NO_MOTION = "skipped_no_motion"
    NO_BIRD = "no_bird"
    OUTSIDE_ACTIVE_WINDOW = "outside_active_window"
    UNCONFIRMED_PRESENCE = "unconfirmed_presence"
    SAFETY_VETO = "safety_veto"
    COOLDOWN_ACTIVE = "cooldown_active"
    HOURLY_CAP_REACHED = "hourly_cap_reached"
    TRIGGERED = "triggered"


@dataclass(frozen=True)
class PolicyDecision:
    """Trigger policy evaluation result for a single frame."""

    kind: DecisionKind
    timestamp: datetime
    bird_detections: tuple[Detection, ...]
    veto_detections: tuple[Detection, ...] = ()
    pulse: DeterrencePulse | None = None
    reason: str = ""
