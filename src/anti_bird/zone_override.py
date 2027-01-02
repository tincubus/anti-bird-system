"""Atomic, validated persistence for writable Zone Override YAML files."""

from __future__ import annotations

import contextlib
import errno
import os
import stat
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError, field_validator

from anti_bird.config import (
    PointConfig,
    ProtectedZoneConfig,
    _StrictModel,
    format_yaml_error,
)
from anti_bird.domain import Point
from anti_bird.secrets import redact_urls_in_text

_MAX_OVERRIDE_BYTES = 64 * 1024
_ALLOWED_LOC_SEGMENTS = frozenset({"protected_zone", "normalized", "vertices", "x", "y"})


@dataclass(frozen=True)
class ZoneOverrideIssue:
    """Structured, secret-free validation or load error detail for a Zone Override."""

    field: str
    code: str
    message: str

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serializable dictionary describing this issue."""
        return {"field": self.field, "code": self.code, "message": self.message}


class ZoneOverrideError(ValueError):
    """Raised when a Zone Override file is corrupt, unreadable, or invalid."""

    def __init__(
        self,
        message: str,
        *,
        issues: Sequence[ZoneOverrideIssue] = (),
    ) -> None:
        super().__init__(message)
        self.issues: tuple[ZoneOverrideIssue, ...] = tuple(issues)


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate keys in any mapping."""


def _construct_unique_mapping(
    loader: _UniqueKeySafeLoader,
    node: yaml.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            duplicate = key in mapping
        except TypeError as exc:
            raise yaml.constructor.ConstructorError(
                problem="unhashable mapping key",
                problem_mark=key_node.start_mark,
            ) from exc
        if duplicate:
            raise yaml.constructor.ConstructorError(
                problem="duplicate mapping key",
                problem_mark=key_node.start_mark,
            )
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


class ZoneOverrideConfig(_StrictModel):
    """Schema for writable Zone Override YAML files (normalized [0, 1] coordinates)."""

    protected_zone: ProtectedZoneConfig

    @field_validator("protected_zone", mode="before")
    @classmethod
    def _default_and_require_normalized(cls, value: object) -> object:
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


def _sanitize_loc(loc: tuple[int | str, ...], *, redact_last: bool) -> str:
    parts: list[str] = []
    last_index = len(loc) - 1
    for index, segment in enumerate(loc):
        if redact_last and index == last_index:
            parts.append("<unknown>")
        elif isinstance(segment, int) and not isinstance(segment, bool) and segment >= 0:
            parts.append(str(segment))
        elif isinstance(segment, str) and segment in _ALLOWED_LOC_SEGMENTS:
            parts.append(segment)
        else:
            parts.append("<unknown>")
    return ".".join(parts)


def _issues_from_validation_error(exc: ValidationError) -> tuple[ZoneOverrideIssue, ...]:
    raw_errors = exc.errors(include_input=False)
    has_vertex_item_error = any(
        len(error["loc"]) >= 3
        and error["loc"][0] == "protected_zone"
        and error["loc"][1] == "vertices"
        for error in raw_errors
    )
    issues: list[ZoneOverrideIssue] = []
    for error in raw_errors:
        loc = error["loc"]
        err_type = error["type"]
        if (
            has_vertex_item_error
            and err_type == "too_short"
            and loc == ("protected_zone", "vertices")
        ):
            continue
        field = _sanitize_loc(loc, redact_last=(err_type == "extra_forbidden"))
        message = redact_urls_in_text(error["msg"])
        issues.append(ZoneOverrideIssue(field=field, code=err_type, message=message))
    return tuple(issues)


def _format_issues(issues: Sequence[ZoneOverrideIssue]) -> str:
    parts = [
        f"{issue.field}: {issue.message}" if issue.field else issue.message
        for issue in issues
    ]
    return "; ".join(parts)


def _validate_override_payload(payload: object) -> ProtectedZoneConfig:
    try:
        override_config = ZoneOverrideConfig.model_validate(payload)
    except ValidationError as exc:
        issues = _issues_from_validation_error(exc)
        raise ZoneOverrideError(
            f"Invalid Zone Override: {_format_issues(issues)}",
            issues=issues,
        ) from None
    return override_config.protected_zone


def _normalize_vertex_inputs(vertices: object) -> list[object]:
    if not isinstance(vertices, Sequence) or isinstance(vertices, (str, bytes, bytearray)):
        issue = ZoneOverrideIssue(
            field="protected_zone.vertices",
            code="sequence_type",
            message="vertices must be a sequence.",
        )
        raise ZoneOverrideError(f"Invalid Zone Override: {issue.message}", issues=(issue,))
    normalized: list[object] = []
    for vertex in vertices:
        if isinstance(vertex, (Point, PointConfig)):
            normalized.append({"x": vertex.x, "y": vertex.y})
        elif isinstance(vertex, Mapping):
            normalized.append(dict(vertex))
        else:
            normalized.append(vertex)
    return normalized


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    dir_fd = os.open(directory, flags)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _read_regular_file_bounded(path: Path) -> bytes | None:
    """Open path once without blocking on FIFOs, verify regular file, and cap read size."""
    open_flags = os.O_RDONLY
    if hasattr(os, "O_NONBLOCK"):
        open_flags |= os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        open_flags |= os.O_CLOEXEC

    try:
        fd = os.open(path, open_flags)
    except FileNotFoundError:
        try:
            entry_stat = os.lstat(path)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            raise ZoneOverrideError(
                "Zone Override file could not be accessed.",
                issues=(
                    ZoneOverrideIssue(
                        field="",
                        code="access_error",
                        message="Zone Override file could not be accessed.",
                    ),
                ),
            ) from None
        if stat.S_ISLNK(entry_stat.st_mode):
            raise ZoneOverrideError(
                "Zone Override file is a broken symlink.",
                issues=(
                    ZoneOverrideIssue(
                        field="",
                        code="broken_symlink",
                        message="Zone Override file is a broken symlink.",
                    ),
                ),
            ) from None
        return None
    except ValueError:
        raise ZoneOverrideError(
            "Zone Override path is invalid.",
            issues=(
                ZoneOverrideIssue(
                    field="",
                    code="invalid_path",
                    message="Zone Override path is invalid.",
                ),
            ),
        ) from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            message = "Zone Override symlink loop detected."
            code = "symlink_loop"
        elif exc.errno == errno.EISDIR:
            message = "Zone Override path must be a regular file."
            code = "not_regular_file"
        else:
            message = "Zone Override file could not be read."
            code = "read_error"
        raise ZoneOverrideError(
            message,
            issues=(ZoneOverrideIssue(field="", code=code, message=message),),
        ) from None

    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            message = "Zone Override path must be a regular file."
            raise ZoneOverrideError(
                message,
                issues=(ZoneOverrideIssue(field="", code="not_regular_file", message=message),),
            )
        if file_stat.st_size > _MAX_OVERRIDE_BYTES:
            message = f"Zone Override file exceeds maximum size ({_MAX_OVERRIDE_BYTES} bytes)."
            raise ZoneOverrideError(
                message,
                issues=(ZoneOverrideIssue(field="", code="file_too_large", message=message),),
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, _MAX_OVERRIDE_BYTES + 1 - total)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > _MAX_OVERRIDE_BYTES:
                message = (
                    f"Zone Override file exceeds maximum size ({_MAX_OVERRIDE_BYTES} bytes)."
                )
                raise ZoneOverrideError(
                    message,
                    issues=(ZoneOverrideIssue(field="", code="file_too_large", message=message),),
                )
        return b"".join(chunks)
    except OSError:
        message = "Zone Override file could not be read."
        raise ZoneOverrideError(
            message,
            issues=(ZoneOverrideIssue(field="", code="read_error", message=message),),
        ) from None
    finally:
        os.close(fd)


class ZoneOverrideStore:
    """Manages atomic reads, validated writes, and resets for a Zone Override YAML file.

    Symlink behavior: `load()` follows a valid leaf symlink pointing to a regular file
    (and fails loudly on broken symlinks or non-regular targets). `save()` atomically
    replaces the path entry itself in its parent directory rather than writing through
    a symlink target, and `reset()` unlinks only the path entry itself.
    """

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
        except (OSError, ValueError):
            return True
        return True

    def load(self) -> ProtectedZoneConfig | None:
        """Load and validate the Zone Override file, or return None when absent."""
        raw_bytes = _read_regular_file_bounded(self._override_path)
        if raw_bytes is None:
            return None

        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            message = "Zone Override file is not valid UTF-8."
            raise ZoneOverrideError(
                message,
                issues=(ZoneOverrideIssue(field="", code="invalid_utf8", message=message),),
            ) from None

        try:
            parsed = yaml.load(raw_text, Loader=_UniqueKeySafeLoader)
        except yaml.YAMLError as exc:
            detail = format_yaml_error(exc)
            raise ZoneOverrideError(
                f"Invalid Zone Override: {detail}",
                issues=(ZoneOverrideIssue(field="", code="yaml_syntax", message=detail),),
            ) from None
        except RecursionError:
            message = "YAML nesting is too deep."
            raise ZoneOverrideError(
                f"Invalid Zone Override: {message}",
                issues=(ZoneOverrideIssue(field="", code="yaml_depth", message=message),),
            ) from None
        except (ValueError, KeyError, AttributeError):
            message = "Invalid Zone Override YAML value."
            raise ZoneOverrideError(
                message,
                issues=(ZoneOverrideIssue(field="", code="yaml_value", message=message),),
            ) from None

        if not isinstance(parsed, dict):
            message = "Zone Override file must contain a YAML mapping at the root."
            raise ZoneOverrideError(
                message,
                issues=(ZoneOverrideIssue(field="", code="mapping_type", message=message),),
            )

        return _validate_override_payload(parsed)

    def save(
        self,
        vertices: Sequence[PointConfig | Point | Mapping[str, object]],
    ) -> ProtectedZoneConfig:
        """Validate normalized vertices and atomically persist the Zone Override YAML."""
        raw_vertices = _normalize_vertex_inputs(vertices)
        zone = _validate_override_payload(
            {"protected_zone": {"normalized": True, "vertices": raw_vertices}}
        )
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
            _fsync_directory(parent)
        except (OSError, ValueError):
            message = "Failed to write Zone Override file."
            raise ZoneOverrideError(
                message,
                issues=(ZoneOverrideIssue(field="", code="write_error", message=message),),
            ) from None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)

        return zone

    def reset(self) -> ProtectedZoneConfig:
        """Remove the Zone Override file if present and return the base Protected Zone."""
        try:
            os.unlink(self._override_path)
        except FileNotFoundError:
            return self._base_zone
        except (OSError, ValueError):
            message = "Failed to remove Zone Override file."
            raise ZoneOverrideError(
                message,
                issues=(ZoneOverrideIssue(field="", code="remove_error", message=message),),
            ) from None
        try:
            _fsync_directory(self._override_path.parent)
        except OSError:
            message = "Failed to sync Zone Override directory after removal."
            raise ZoneOverrideError(
                message,
                issues=(ZoneOverrideIssue(field="", code="sync_error", message=message),),
            ) from None
        return self._base_zone
