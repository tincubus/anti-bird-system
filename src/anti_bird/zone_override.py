"""Atomic, validated persistence for writable Zone Override YAML files."""

from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml
from pydantic import ValidationError, field_validator

from anti_bird.config import (
    PointConfig,
    ProtectedZoneConfig,
    _StrictModel,
    format_validation_error,
    format_yaml_error,
)
from anti_bird.domain import Point


class ZoneOverrideError(ValueError):
    """Raised when a Zone Override file is corrupt, unreadable, or invalid."""


class ZoneOverrideConfig(_StrictModel):
    """Schema for writable Zone Override YAML files (normalized [0, 1] coordinates)."""

    protected_zone: ProtectedZoneConfig

    @field_validator("protected_zone", mode="before")
    @classmethod
    def _default_and_require_normalized(cls, value: object) -> object:
        if isinstance(value, ProtectedZoneConfig):
            if not value.normalized:
                raise ValueError("Zone Override protected_zone.normalized must be true.")
            return value
        if not isinstance(value, dict):
            raise ValueError("protected_zone must be a mapping.")
        if "normalized" not in value:
            return {**value, "normalized": True}
        if value["normalized"] is not True:
            raise ValueError("Zone Override protected_zone.normalized must be true.")
        return value


def format_zone_yaml(zone: ProtectedZoneConfig) -> str:
    """Serialize a Protected Zone configuration to clean, round-trippable YAML."""
    payload = {
        "protected_zone": {
            "normalized": zone.normalized,
            "vertices": [
                {"x": float(vertex.x), "y": float(vertex.y)} for vertex in zone.vertices
            ],
        }
    }
    return yaml.safe_dump(payload, sort_keys=False)


def _normalize_vertex_inputs(vertices: object) -> list[object]:
    if not isinstance(vertices, Sequence) or isinstance(vertices, (str, bytes, bytearray)):
        raise ZoneOverrideError("Invalid Zone Override: vertices must be a sequence.")
    normalized: list[object] = []
    for vertex in vertices:
        if isinstance(vertex, (Point, PointConfig)):
            normalized.append({"x": vertex.x, "y": vertex.y})
        elif isinstance(vertex, Mapping):
            normalized.append(dict(vertex))
        else:
            normalized.append(vertex)
    return normalized


class ZoneOverrideStore:
    """Manages atomic reads, validated writes, and resets for a Zone Override YAML file."""

    def __init__(self, override_path: Path, base_zone: ProtectedZoneConfig) -> None:
        self._override_path = override_path
        self._base_zone = base_zone

    @property
    def override_path(self) -> Path:
        """Return the configured filesystem path for the Zone Override file."""
        return self._override_path

    @property
    def base_zone(self) -> ProtectedZoneConfig:
        """Return the read-only base Protected Zone configuration."""
        return self._base_zone

    def is_active(self) -> bool:
        """Return True if a Zone Override path entry (including a symlink) exists on disk."""
        try:
            os.lstat(self._override_path)
        except FileNotFoundError:
            return False
        except OSError:
            return True
        return True

    def load(self) -> ProtectedZoneConfig | None:
        """Load and validate the Zone Override file, or return None when absent."""
        try:
            entry_stat = os.lstat(self._override_path)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise ZoneOverrideError("Zone Override file could not be accessed.") from exc

        if stat.S_ISLNK(entry_stat.st_mode):
            try:
                target_stat = os.stat(self._override_path)
            except FileNotFoundError as exc:
                raise ZoneOverrideError("Zone Override file is a broken symlink.") from exc
            except OSError as exc:
                raise ZoneOverrideError("Zone Override file could not be accessed.") from exc
            if not stat.S_ISREG(target_stat.st_mode):
                raise ZoneOverrideError("Zone Override path must be a regular file.")
        elif not stat.S_ISREG(entry_stat.st_mode):
            raise ZoneOverrideError("Zone Override path must be a regular file.")

        try:
            raw_text = self._override_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ZoneOverrideError("Zone Override file is not valid UTF-8.") from exc
        except OSError as exc:
            raise ZoneOverrideError("Zone Override file could not be read.") from exc

        try:
            parsed = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ZoneOverrideError(f"Invalid Zone Override: {format_yaml_error(exc)}") from exc
        except (ValueError, KeyError, AttributeError) as exc:
            raise ZoneOverrideError("Invalid Zone Override YAML value.") from exc

        if not isinstance(parsed, dict):
            raise ZoneOverrideError("Zone Override file must contain a YAML mapping at the root.")

        try:
            override_config = ZoneOverrideConfig.model_validate(parsed)
        except ValidationError as exc:
            raise ZoneOverrideError(
                f"Invalid Zone Override: {format_validation_error(exc)}"
            ) from exc

        return override_config.protected_zone

    def save(
        self,
        vertices: Sequence[PointConfig | Point | Mapping[str, object]],
    ) -> ProtectedZoneConfig:
        """Validate normalized vertices and atomically persist the Zone Override YAML."""
        raw_vertices = _normalize_vertex_inputs(vertices)
        try:
            override_config = ZoneOverrideConfig.model_validate(
                {"protected_zone": {"normalized": True, "vertices": raw_vertices}}
            )
        except ValidationError as exc:
            raise ZoneOverrideError(
                f"Invalid Zone Override: {format_validation_error(exc)}"
            ) from exc

        zone = override_config.protected_zone
        rendered = format_zone_yaml(zone)

        parent = self._override_path.parent
        tmp_path: Path | None = None
        try:
            parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent,
                prefix=".tmp_zone_",
                suffix=".yaml.part",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(rendered)
                tmp_file.flush()
                os.fsync(tmp_file.fileno())
            os.replace(tmp_path, self._override_path)
            tmp_path = None
        except OSError as exc:
            raise ZoneOverrideError("Failed to write Zone Override file.") from exc
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        return zone

    def reset(self) -> ProtectedZoneConfig:
        """Remove the Zone Override file if present and return the base Protected Zone."""
        try:
            self._override_path.unlink(missing_ok=True)
        except OSError as exc:
            raise ZoneOverrideError("Failed to remove Zone Override file.") from exc
        return self._base_zone
