"""Validated YAML configuration loader for the anti-bird system."""

from __future__ import annotations

import ipaddress
import math
import re
from datetime import datetime, time
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from anti_bird.domain import Point, Polygon

_HH_MM_PATTERN = re.compile(r"[0-9]{2}:[0-9]{2}")
_MIN_NORMALIZED_ZONE_AREA = 1e-9


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PointConfig(_StrictModel):
    """Vertex coordinate in YAML configuration."""

    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)

    @field_validator("x", "y", mode="before")
    @classmethod
    def _reject_non_numeric_coordinates(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Coordinate must be a finite non-boolean number.")
        return value

    def to_point(self) -> Point:
        return Point(x=self.x, y=self.y)


class ProtectedZoneConfig(_StrictModel):
    """Protected Zone polygon configuration."""

    vertices: tuple[PointConfig, ...] = Field(min_length=3)
    normalized: bool = False

    @field_validator("normalized", mode="before")
    @classmethod
    def _validate_normalized_flag(cls, value: object) -> bool:
        if not isinstance(value, bool):
            raise ValueError("normalized must be a boolean.")
        return value

    @model_validator(mode="after")
    def _validate_normalized_zone(self) -> ProtectedZoneConfig:
        if not self.normalized:
            return self
        if self.to_polygon().area() <= _MIN_NORMALIZED_ZONE_AREA:
            raise ValueError(
                "Normalized Protected Zone polygon must have non-degenerate area (> 1e-9)."
            )
        return self

    def to_polygon(self) -> Polygon:
        return Polygon(
            vertices=tuple(vertex.to_point() for vertex in self.vertices),
            normalized=self.normalized,
        )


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


_DEFAULT_BIRD_CLASS_IDS: dict[int, str] = {14: "bird"}
_DEFAULT_VETO_CLASS_IDS: dict[int, str] = {0: "person", 15: "cat", 16: "dog"}


def _validate_class_id_map(value: object, *, allow_empty: bool) -> dict[int, str]:
    if not isinstance(value, dict):
        raise ValueError(
            "Class ID mapping must be a mapping of non-negative integer IDs to labels."
        )
    if not allow_empty and not value:
        raise ValueError("Class ID mapping must contain at least one entry.")
    normalized: dict[int, str] = {}
    for key, raw_label in value.items():
        if isinstance(key, bool) or not isinstance(key, int) or key < 0:
            raise ValueError("Class IDs must be non-negative integers.")
        if not isinstance(raw_label, str):
            raise ValueError("Class labels must be non-empty strings.")
        label = raw_label.strip()
        if not label:
            raise ValueError("Class labels must be non-empty strings.")
        normalized[key] = label
    return normalized


def _reject_bool_numeric(value: object) -> object:
    if isinstance(value, bool):
        raise ValueError("Must be a numeric value, not a boolean.")
    return value


def _reject_non_int(value: object, message: str) -> object:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(message)
    return value


def _validate_non_blank_path(value: object, field_name: str) -> Path:
    if isinstance(value, Path):
        if not str(value).strip():
            raise ValueError(f"{field_name} must not be blank.")
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must not be blank.")
        return Path(stripped)
    raise ValueError(f"{field_name} must be a non-empty path string.")


def _resolve_config_path(raw: Path, base_dir: Path) -> Path:
    expanded = raw.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (base_dir / expanded).resolve()


def _resolve_override_path(raw: Path, base_dir: Path) -> Path:
    expanded = raw.expanduser()
    joined = expanded if expanded.is_absolute() else base_dir / expanded
    # Resolve intermediate symlinks/.. per OS semantics while keeping any trailing leaf symlink.
    if joined.name in ("", ".", ".."):
        return joined.resolve()
    return joined.parent.resolve() / joined.name


class DetectorConfig(_StrictModel):
    """ONNX YOLO detector model, threshold, and class mapping configuration."""

    model_path: Path | None = None
    input_size: int = Field(default=640, gt=0)
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0, allow_inf_nan=False)
    iou_threshold: float = Field(default=0.45, gt=0.0, le=1.0, allow_inf_nan=False)
    bird_class_ids: dict[int, str] = Field(default_factory=lambda: dict(_DEFAULT_BIRD_CLASS_IDS))
    veto_class_ids: dict[int, str] = Field(default_factory=lambda: dict(_DEFAULT_VETO_CLASS_IDS))
    bird_labels: tuple[str, ...] = Field(default=("bird",), min_length=1)

    @field_validator("model_path", mode="before")
    @classmethod
    def _validate_model_path(cls, value: object) -> Path | None:
        if value is None:
            return None
        return _validate_non_blank_path(value, "model_path")

    @field_validator("input_size", mode="before")
    @classmethod
    def _reject_non_int_input_size(cls, value: object) -> object:
        return _reject_non_int(value, "input_size must be a positive integer.")

    @field_validator("confidence_threshold", "iou_threshold", mode="before")
    @classmethod
    def _reject_bool_thresholds(cls, value: object) -> object:
        return _reject_bool_numeric(value)

    @field_validator("bird_class_ids", mode="before")
    @classmethod
    def _validate_bird_class_ids(cls, value: object) -> dict[int, str]:
        return _validate_class_id_map(value, allow_empty=False)

    @field_validator("veto_class_ids", mode="before")
    @classmethod
    def _validate_veto_class_ids(cls, value: object) -> dict[int, str]:
        return _validate_class_id_map(value, allow_empty=True)

    @field_validator("bird_labels")
    @classmethod
    def _non_empty_labels(cls, labels: tuple[str, ...]) -> tuple[str, ...]:
        return _normalize_non_empty_labels(labels, "bird_labels")

    @model_validator(mode="after")
    def _validate_and_sync(self) -> DetectorConfig:
        if set(self.bird_class_ids) & set(self.veto_class_ids):
            raise ValueError("bird_class_ids and veto_class_ids must not share the same class ID.")
        if set(self.bird_class_ids.values()) & set(self.veto_class_ids.values()):
            raise ValueError("bird_class_ids and veto_class_ids must not share the same label.")
        if "bird_class_ids" in self.model_fields_set and "bird_labels" not in self.model_fields_set:
            synced_labels = tuple(dict.fromkeys(self.bird_class_ids.values()))
            object.__setattr__(self, "bird_labels", synced_labels)
        return self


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
        return _reject_bool_numeric(value)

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


def _validate_host(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a hostname or IP address string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank.")
    if (
        "://" in stripped
        or any(ch in stripped for ch in "@/?#%;\\\x00")
        or any(ch.isspace() for ch in stripped)
    ):
        raise ValueError(
            f"{field_name} must be a bare IP address or hostname without credentials, "
            "URL scheme, or path."
        )
    if "[" in stripped or "]" in stripped:
        if not (stripped.startswith("[") and stripped.endswith("]")):
            raise ValueError(f"{field_name} contains invalid bracket notation.")
        inner = stripped[1:-1]
        try:
            ipaddress.IPv6Address(inner)
        except ValueError:
            raise ValueError(
                f"{field_name} must be a valid bare hostname, IPv4, or IPv6 address."
            ) from None
        return inner
    if ":" in stripped:
        try:
            ipaddress.IPv6Address(stripped)
        except ValueError:
            raise ValueError(
                f"{field_name} must be a valid bare hostname, IPv4, or IPv6 address "
                "(without port or credentials)."
            ) from None
    return stripped


class CameraConfig(_StrictModel):
    """RTSP camera ingest configuration (non-secret settings only)."""

    host: str | None = None
    port: int = Field(default=554, ge=1, le=65535)
    stream_path: str = "stream2"
    sample_fps: float = Field(default=2.0, gt=0.0, allow_inf_nan=False)
    reconnect_initial_seconds: float = Field(default=1.0, gt=0.0, allow_inf_nan=False)
    reconnect_max_seconds: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    stale_frame_timeout_seconds: float = Field(default=10.0, gt=0.0, allow_inf_nan=False)

    @field_validator("host", mode="before")
    @classmethod
    def _validate_camera_host(cls, value: object) -> str | None:
        return _validate_host(value, "host")

    @field_validator("port", mode="before")
    @classmethod
    def _reject_non_int_port(cls, value: object) -> object:
        return _reject_non_int(value, "port must be an integer between 1 and 65535.")

    @field_validator("stream_path", mode="before")
    @classmethod
    def _validate_stream_path(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("stream_path must be a non-empty path string.")
        cleaned = value.strip().lstrip("/")
        if not cleaned:
            raise ValueError("stream_path must not be blank.")
        if (
            "://" in cleaned
            or any(ch in cleaned for ch in "?#@")
            or any(ch.isspace() for ch in cleaned)
        ):
            raise ValueError(
                "stream_path must not contain URL schemes, credentials, query strings, "
                "fragments, or whitespace."
            )
        return cleaned

    @field_validator(
        "sample_fps",
        "reconnect_initial_seconds",
        "reconnect_max_seconds",
        "stale_frame_timeout_seconds",
        mode="before",
    )
    @classmethod
    def _reject_bool_float_fields(cls, value: object) -> object:
        return _reject_bool_numeric(value)

    @model_validator(mode="after")
    def _check_reconnect_bounds(self) -> CameraConfig:
        if self.reconnect_max_seconds < self.reconnect_initial_seconds:
            raise ValueError("reconnect_max_seconds must be >= reconnect_initial_seconds.")
        return self


class ActuatorConfig(_StrictModel):
    """Local-LAN Deterrent actuator configuration (non-secret settings only)."""

    tapo_host: str | None = None
    min_segment_seconds: float = Field(default=3.0, ge=3.0, allow_inf_nan=False)
    hard_max_on_seconds: float = Field(default=15.0, gt=0.0, allow_inf_nan=False)

    @field_validator("tapo_host", mode="before")
    @classmethod
    def _validate_tapo_host(cls, value: object) -> str | None:
        return _validate_host(value, "tapo_host")

    @field_validator("min_segment_seconds", "hard_max_on_seconds", mode="before")
    @classmethod
    def _reject_bool_durations(cls, value: object) -> object:
        return _reject_bool_numeric(value)

    @model_validator(mode="after")
    def _check_duration_bounds(self) -> ActuatorConfig:
        if self.hard_max_on_seconds < self.min_segment_seconds:
            raise ValueError("hard_max_on_seconds must be >= min_segment_seconds.")
        return self


def _validate_retention_limits(max_age_days: float, max_total_mb: float) -> None:
    if not math.isfinite(max_age_days * 86400.0):
        raise ValueError("max_age_days is too large (exceeds finite second range).")
    if not math.isfinite(max_total_mb * 1024.0 * 1024.0):
        raise ValueError("max_total_mb is too large (exceeds finite byte range).")


class SnapshotConfig(_StrictModel):
    """Opt-in local annotated JPEG snapshot retention settings (disabled by default)."""

    enabled: bool = False
    directory: Path = Field(default_factory=lambda: Path("snapshots"))
    max_age_days: float = Field(default=7.0, gt=0.0, allow_inf_nan=False)
    max_total_mb: float = Field(default=200.0, gt=0.0, allow_inf_nan=False)
    jpeg_quality: int = Field(default=85, ge=1, le=100)

    @field_validator("directory", mode="before")
    @classmethod
    def _validate_directory(cls, value: object) -> Path:
        return _validate_non_blank_path(value, "directory")

    @field_validator("max_age_days", "max_total_mb", mode="before")
    @classmethod
    def _reject_bool_limits(cls, value: object) -> object:
        return _reject_bool_numeric(value)

    @field_validator("jpeg_quality", mode="before")
    @classmethod
    def _reject_non_int_quality(cls, value: object) -> object:
        return _reject_non_int(value, "jpeg_quality must be an integer between 1 and 100.")

    @model_validator(mode="after")
    def _check_finite_scaled_limits(self) -> SnapshotConfig:
        _validate_retention_limits(self.max_age_days, self.max_total_mb)
        return self


class TrainingSampleConfig(_StrictModel):
    """Opt-in local Training Sample harvesting and retention settings (disabled by default)."""

    enabled: bool = False
    directory: Path = Field(default_factory=lambda: Path("training_samples"))
    max_age_days: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    max_total_mb: float = Field(default=500.0, gt=0.0, allow_inf_nan=False)
    jpeg_quality: int = Field(default=92, ge=1, le=100)
    uncertain_min_confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    uncertain_cooldown_seconds: float = Field(default=30.0, ge=0.0, allow_inf_nan=False)

    @field_validator("directory", mode="before")
    @classmethod
    def _validate_directory(cls, value: object) -> Path:
        return _validate_non_blank_path(value, "directory")

    @field_validator("max_age_days", "max_total_mb", "uncertain_cooldown_seconds", mode="before")
    @classmethod
    def _reject_bool_limits(cls, value: object) -> object:
        return _reject_bool_numeric(value)

    @field_validator("uncertain_min_confidence", mode="before")
    @classmethod
    def _reject_bool_uncertain_floor(cls, value: object) -> object:
        if value is None:
            return None
        return _reject_bool_numeric(value)

    @field_validator("jpeg_quality", mode="before")
    @classmethod
    def _reject_non_int_quality(cls, value: object) -> object:
        return _reject_non_int(value, "jpeg_quality must be an integer between 1 and 100.")

    @model_validator(mode="after")
    def _check_finite_scaled_limits(self) -> TrainingSampleConfig:
        _validate_retention_limits(self.max_age_days, self.max_total_mb)
        return self


class ObservabilityConfig(_StrictModel):
    """Local-only JSONL event log rotation and opt-in snapshot settings."""

    log_path: Path = Field(default_factory=lambda: Path("logs/events.jsonl"))
    log_max_bytes: int = Field(default=5 * 1024 * 1024, ge=1)
    log_backup_count: int = Field(default=3, ge=1)
    snapshots: SnapshotConfig = Field(default_factory=SnapshotConfig)

    @field_validator("log_path", mode="before")
    @classmethod
    def _validate_log_path(cls, value: object) -> Path:
        return _validate_non_blank_path(value, "log_path")

    @field_validator("log_max_bytes", mode="before")
    @classmethod
    def _reject_non_int_max_bytes(cls, value: object) -> object:
        return _reject_non_int(value, "log_max_bytes must be a positive integer.")

    @field_validator("log_backup_count", mode="before")
    @classmethod
    def _reject_non_int_backup_count(cls, value: object) -> object:
        return _reject_non_int(value, "log_backup_count must be a positive integer.")


class AppConfig(_StrictModel):
    """Top-level validated application configuration."""

    protected_zone: ProtectedZoneConfig
    confirmed_presence: ConfirmedPresenceConfig
    active_window: ActiveWindowConfig
    cooldown_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    max_activations_per_hour: int = Field(ge=1)
    pulse: PulseConfig
    camera: CameraConfig = Field(default_factory=CameraConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    safety_veto: SafetyVetoConfig = Field(default_factory=SafetyVetoConfig)
    motion_gate: MotionGateConfig = Field(default_factory=MotionGateConfig)
    actuator: ActuatorConfig = Field(default_factory=ActuatorConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    training_samples: TrainingSampleConfig = Field(default_factory=TrainingSampleConfig)
    zone_override_path: Path = Field(default_factory=lambda: Path("zone_override.yaml"))

    @field_validator("zone_override_path", mode="before")
    @classmethod
    def _validate_zone_override_path(cls, value: object) -> Path:
        return _validate_non_blank_path(value, "zone_override_path")

    def _validate_detector_labels(self) -> AppConfig:
        safety_veto = self.safety_veto
        if (
            "veto_class_ids" in self.detector.model_fields_set
            and "veto_labels" not in safety_veto.model_fields_set
            and self.detector.veto_class_ids
        ):
            synced_veto_labels = tuple(dict.fromkeys(self.detector.veto_class_ids.values()))
            safety_veto = safety_veto.model_copy(update={"veto_labels": synced_veto_labels})
            object.__setattr__(self, "safety_veto", safety_veto)

        if self.detector.model_path is not None:
            if safety_veto.enabled and not (
                set(safety_veto.veto_labels) & set(self.detector.veto_class_ids.values())
            ):
                raise ValueError(
                    "safety_veto.veto_labels must include at least one label from "
                    "detector.veto_class_ids when Safety Veto is enabled and "
                    "detector.model_path is set."
                )
            if not (set(self.detector.bird_labels) & set(self.detector.bird_class_ids.values())):
                raise ValueError(
                    "detector.bird_labels must include at least one label from "
                    "detector.bird_class_ids when detector.model_path is set."
                )
        uncertain_floor = self.training_samples.uncertain_min_confidence
        if (
            uncertain_floor is not None
            and not (0.0 <= uncertain_floor < self.detector.confidence_threshold)
        ):
            raise ValueError(
                "training_samples.uncertain_min_confidence must satisfy "
                "0.0 <= uncertain_min_confidence < detector.confidence_threshold."
            )
        return self

    @model_validator(mode="after")
    def _sync_and_validate_detector_labels(self) -> AppConfig:
        return self._validate_detector_labels()

    def with_veto_disabled(self) -> AppConfig:
        """Return a copy of this configuration with Safety Veto disabled."""
        return self.model_copy(
            update={"safety_veto": self.safety_veto.model_copy(update={"enabled": False})}
        )

    def with_model_path(self, model_path: Path) -> AppConfig:
        """Return a copy targeting model_path with bird/Safety Veto label checks enforced."""
        updated = self.model_copy(
            update={"detector": self.detector.model_copy(update={"model_path": model_path})}
        )
        return updated._validate_detector_labels()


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


def _load_base_config(path: Path) -> AppConfig:
    raw_text = path.read_text(encoding="utf-8")
    try:
        parsed = yaml.safe_load(raw_text)
    except (ValueError, KeyError, AttributeError) as exc:
        raise ValueError("Invalid YAML value in configuration.") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Configuration file {path} must contain a YAML mapping at the root.")
    config = AppConfig.model_validate(parsed)
    base_dir = path.parent.resolve()
    updates: dict[str, object] = {}
    if config.detector.model_path is not None:
        updates["detector"] = config.detector.model_copy(
            update={"model_path": _resolve_config_path(config.detector.model_path, base_dir)}
        )
    resolved_log = _resolve_config_path(config.observability.log_path, base_dir)
    resolved_snap_dir = _resolve_config_path(config.observability.snapshots.directory, base_dir)
    updates["observability"] = config.observability.model_copy(
        update={
            "log_path": resolved_log,
            "snapshots": config.observability.snapshots.model_copy(
                update={"directory": resolved_snap_dir}
            ),
        }
    )
    updates["training_samples"] = config.training_samples.model_copy(
        update={
            "directory": _resolve_config_path(config.training_samples.directory, base_dir)
        }
    )
    updates["zone_override_path"] = _resolve_override_path(config.zone_override_path, base_dir)
    return config.model_copy(update=updates)


def load_config_with_base(path: Path) -> tuple[AppConfig, AppConfig, bool]:
    """Load base configuration and layer any existing Zone Override on top.

    Returns `(effective_config, base_config, override_active)`.
    """
    from anti_bird.zone_override import ZoneOverrideStore

    base_config = _load_base_config(path)
    store = ZoneOverrideStore(
        override_path=base_config.zone_override_path,
        base_zone=base_config.protected_zone,
    )
    override_zone = store.load()
    if override_zone is None:
        return base_config, base_config, False
    effective = base_config.model_copy(update={"protected_zone": override_zone})
    return effective, base_config, True


def load_config(path: Path, *, apply_override: bool = True) -> AppConfig:
    """Load and validate non-secret YAML configuration from disk."""
    if not apply_override:
        return _load_base_config(path)
    effective, _base, _active = load_config_with_base(path)
    return effective
