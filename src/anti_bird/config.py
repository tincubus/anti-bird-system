"""Validated YAML configuration loader for the anti-bird system."""

from __future__ import annotations

import re
from datetime import datetime, time
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from anti_bird.domain import Point, Polygon

_HH_MM_PATTERN = re.compile(r"[0-9]{2}:[0-9]{2}")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PointConfig(_StrictModel):
    """Vertex coordinate in YAML configuration."""

    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)

    def to_point(self) -> Point:
        return Point(x=self.x, y=self.y)


class ProtectedZoneConfig(_StrictModel):
    """Protected Zone polygon configuration."""

    vertices: tuple[PointConfig, ...] = Field(min_length=3)

    def to_polygon(self) -> Polygon:
        return Polygon(vertices=tuple(vertex.to_point() for vertex in self.vertices))


class ConfirmedPresenceConfig(_StrictModel):
    """Sliding-window Confirmed Presence thresholds."""

    min_detections: int = Field(ge=1)
    window_seconds: float = Field(gt=0.0, allow_inf_nan=False)


class ActiveWindowConfig(_StrictModel):
    """Local wall-clock Active Window with [start, end) semantics.

    When `start == end`, the window is active 24/7.
    When `start > end`, the window wraps overnight across midnight.
    """

    start: time
    end: time

    @field_validator("start", "end", mode="before")
    @classmethod
    def _parse_hh_mm(cls, value: object) -> time:
        if not isinstance(value, str):
            raise ValueError(
                'Active Window times must be quoted "HH:MM" strings '
                "(unquoted values may be parsed as integers by YAML)."
            )
        if not _HH_MM_PATTERN.fullmatch(value):
            raise ValueError('Active Window time must use "HH:MM" format.')
        hour_str, minute_str = value.split(":")
        hour = int(hour_str)
        minute = int(minute_str)
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError("Active Window time out of range (expected 00:00 to 23:59).")
        return time(hour=hour, minute=minute)

    def contains(self, moment: datetime) -> bool:
        current = moment.time()
        if self.start == self.end:
            return True
        if self.start < self.end:
            return self.start <= current < self.end
        return current >= self.start or current < self.end


class PulseConfig(_StrictModel):
    """Relay-safe Deterrence Pulse duration and segment bounds (ADR-0002)."""

    min_on_seconds: float = Field(ge=3.0, allow_inf_nan=False)
    max_on_seconds: float = Field(ge=3.0, allow_inf_nan=False)
    min_off_seconds: float = Field(ge=3.0, allow_inf_nan=False)
    max_off_seconds: float = Field(ge=3.0, allow_inf_nan=False)
    min_segments: int = Field(ge=1)
    max_segments: int = Field(ge=1)

    @model_validator(mode="after")
    def _check_bounds(self) -> PulseConfig:
        if self.max_on_seconds < self.min_on_seconds:
            raise ValueError("max_on_seconds must be >= min_on_seconds.")
        if self.max_off_seconds < self.min_off_seconds:
            raise ValueError("max_off_seconds must be >= min_off_seconds.")
        if self.max_segments < self.min_segments:
            raise ValueError("max_segments must be >= min_segments.")
        return self


def _normalize_non_empty_labels(labels: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    stripped = tuple(label.strip() for label in labels)
    if any(not label for label in stripped):
        raise ValueError(f"{field_name} must not contain blank strings.")
    return stripped


class DetectorConfig(_StrictModel):
    """Detector class label configuration."""

    bird_labels: tuple[str, ...] = Field(default=("bird",), min_length=1)

    @field_validator("bird_labels")
    @classmethod
    def _non_empty_labels(cls, labels: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_non_empty_labels(labels, "bird_labels")


class SafetyVetoConfig(_StrictModel):
    """Full-frame Safety Veto class configuration."""

    enabled: bool = True
    veto_labels: tuple[str, ...] = Field(default=("person", "cat", "dog"), min_length=1)

    @field_validator("veto_labels")
    @classmethod
    def _non_empty_labels(cls, labels: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_non_empty_labels(labels, "veto_labels")


_KERNEL_SIZE_ERROR = "blur_kernel_size must be an odd integer >= 1."


class MotionGateConfig(_StrictModel):
    """Protected Zone motion gating and periodic heartbeat scan configuration.

    Note: confirming a motionless perched bird across periodic heartbeats requires
    `confirmed_presence.window_seconds >= heartbeat_seconds * (min_detections - 1)`.
    """

    enabled: bool = True
    diff_threshold: float = Field(default=20.0, gt=0.0, le=255.0, allow_inf_nan=False)
    min_changed_ratio: float = Field(default=0.01, gt=0.0, le=1.0, allow_inf_nan=False)
    heartbeat_seconds: float = Field(default=10.0, gt=0.0, allow_inf_nan=False)
    blur_kernel_size: int = Field(default=5, ge=1)

    @field_validator(
        "diff_threshold",
        "min_changed_ratio",
        "heartbeat_seconds",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Must be a numeric value, not a boolean.")
        return value

    @field_validator("blur_kernel_size", mode="before")
    @classmethod
    def _reject_bool_kernel_size(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError(_KERNEL_SIZE_ERROR)
        return value

    @field_validator("blur_kernel_size")
    @classmethod
    def _validate_odd_kernel_size(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError(_KERNEL_SIZE_ERROR)
        return value


class AppConfig(_StrictModel):
    """Top-level validated application configuration."""

    protected_zone: ProtectedZoneConfig
    confirmed_presence: ConfirmedPresenceConfig
    active_window: ActiveWindowConfig
    cooldown_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    max_activations_per_hour: int = Field(ge=1)
    pulse: PulseConfig
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    safety_veto: SafetyVetoConfig = Field(default_factory=SafetyVetoConfig)
    motion_gate: MotionGateConfig = Field(default_factory=MotionGateConfig)

    def with_veto_disabled(self) -> AppConfig:
        """Return a copy of this configuration with Safety Veto disabled."""
        return self.model_copy(
            update={"safety_veto": self.safety_veto.model_copy(update={"enabled": False})}
        )


def format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic validation errors without echoing potentially sensitive input values."""
    parts: list[str] = []
    for error in exc.errors(include_input=False):
        location = ".".join(str(segment) for segment in error["loc"])
        prefix = f"{location}: " if location else ""
        parts.append(f"{prefix}{error['msg']}")
    return "; ".join(parts)


def format_yaml_error(exc: yaml.YAMLError) -> str:
    """Format YAML syntax errors using only line/column metadata (never raw text or problem)."""
    if isinstance(exc, yaml.MarkedYAMLError) and exc.problem_mark is not None:
        line = exc.problem_mark.line + 1
        column = exc.problem_mark.column + 1
        return f"Invalid YAML syntax (line {line}, column {column})."
    return "Invalid YAML syntax."


def load_config(path: Path) -> AppConfig:
    """Load and validate non-secret YAML configuration from disk."""
    raw_text = path.read_text(encoding="utf-8")
    try:
        parsed = yaml.safe_load(raw_text)
    except (ValueError, KeyError, AttributeError) as exc:
        raise ValueError("Invalid YAML value in configuration.") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Configuration file {path} must contain a YAML mapping at the root.")
    return AppConfig.model_validate(parsed)
