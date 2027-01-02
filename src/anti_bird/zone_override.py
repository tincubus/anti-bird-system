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
_KNOWN_YAML_PROBLEMS = frozenset(
    {
        "duplicate mapping key",
        "unhashable mapping key",
        "YAML aliases are not allowed",
    }
)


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


def _single_issue_error(
    code: str,
    message: str,
    *,
    field: str = "",
) -> ZoneOverrideError:
    return ZoneOverrideError(
        message,
        issues=(ZoneOverrideIssue(field=field, code=code, message=message),),
    )


class _StrictOverrideLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys and YAML aliases."""

    def compose_node(self, parent: yaml.Node | None, index: Any) -> yaml.Node:
        if self.check_event(yaml.AliasEvent):
            event = self.peek_event()  # type: ignore[no-untyped-call]
            raise yaml.constructor.ConstructorError(
                problem="YAML aliases are not allowed",
                problem_mark=event.start_mark,
            )
        return super().compose_node(parent, index)


def _construct_unique_mapping(
    loader: _StrictOverrideLoader,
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


_StrictOverrideLoader.add_constructor(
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


def _is_vertex_index_segment(loc: tuple[int | str, ...], index: int, segment: object) -> bool:
    return (
        index == 2
        and len(loc) >= 3
        and loc[0] == "protected_zone"
        and loc[1] == "vertices"
        and isinstance(segment, int)
        and not isinstance(segment, bool)
        and segment >= 0
    )


def _sanitize_loc(loc: tuple[int | str, ...], *, redact_last: bool) -> str:
    parts: list[str] = []
    last_index = len(loc) - 1
    for index, segment in enumerate(loc):
        if redact_last and index == last_index:
            parts.append("<unknown>")
        elif _is_vertex_index_segment(loc, index, segment):
            parts.append(str(segment))
        elif isinstance(segment, str) and segment in _ALLOWED_LOC_SEGMENTS:
            parts.append(segment)
        else:
            parts.append("<unknown>")
    return ".".join(parts)


def _raw_vertex_count(payload: object) -> int | None:
    if not isinstance(payload, Mapping):
        return None
    zone = payload.get("protected_zone")
    if not isinstance(zone, Mapping):
        return None
    vertices = zone.get("vertices")
    if isinstance(vertices, Sequence) and not isinstance(vertices, (str, bytes, bytearray)):
        return len(vertices)
    return None


def _issues_from_validation_error(
    exc: ValidationError,
    *,
    vertex_count: int | None,
) -> tuple[ZoneOverrideIssue, ...]:
    raw_errors = exc.errors(include_input=False)
    has_vertex_item_error = any(
        len(error["loc"]) >= 3
        and error["loc"][0] == "protected_zone"
        and error["loc"][1] == "vertices"
        for error in raw_errors
    )
    suppress_too_short = has_vertex_item_error and vertex_count is not None and vertex_count >= 3
    issues: list[ZoneOverrideIssue] = []
    for error in raw_errors:
        loc = error["loc"]
        err_type = error["type"]
        if suppress_too_short and err_type == "too_short" and loc == ("protected_zone", "vertices"):
            continue
        field = _sanitize_loc(loc, redact_last=(err_type in {"extra_forbidden", "invalid_key"}))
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
        issues = _issues_from_validation_error(exc, vertex_count=_raw_vertex_count(payload))
        raise ZoneOverrideError(
            f"Invalid Zone Override: {_format_issues(issues)}",
            issues=issues,
        ) from None
    return override_config.protected_zone


def _format_override_yaml_error(exc: yaml.YAMLError) -> str:
    if (
        isinstance(exc, yaml.constructor.ConstructorError)
        and exc.problem in _KNOWN_YAML_PROBLEMS
        and exc.problem_mark is not None
    ):
        line = exc.problem_mark.line + 1
        column = exc.problem_mark.column + 1
        return f"Invalid YAML ({exc.problem} at line {line}, column {column})."
    return format_yaml_error(exc)


def _normalize_vertex_inputs(vertices: object) -> list[object]:
    if not isinstance(vertices, Sequence) or isinstance(vertices, (str, bytes, bytearray)):
        raise _single_issue_error(
            "sequence_type",
            "Invalid Zone Override: vertices must be a sequence.",
            field="protected_zone.vertices",
        )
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


def _open_override_fd(path: Path) -> int | None:
    open_flags = os.O_RDONLY
    if hasattr(os, "O_NONBLOCK"):
        open_flags |= os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        open_flags |= os.O_CLOEXEC

    for attempt in range(2):
        try:
            return os.open(path, open_flags)
        except FileNotFoundError:
            try:
                entry_stat = os.lstat(path)
            except FileNotFoundError:
                return None
            except (OSError, ValueError):
                raise _single_issue_error(
                    "access_error", "Zone Override file could not be accessed."
                ) from None
            if stat.S_ISLNK(entry_stat.st_mode):
                raise _single_issue_error(
                    "broken_symlink", "Zone Override file is a broken symlink."
                ) from None
            if attempt == 1:
                raise _single_issue_error(
                    "access_error", "Zone Override file could not be accessed."
                ) from None
        except ValueError:
            raise _single_issue_error("invalid_path", "Zone Override path is invalid.") from None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise _single_issue_error(
                    "symlink_loop", "Zone Override symlink loop detected."
                ) from None
            if exc.errno == errno.EISDIR:
                raise _single_issue_error(
                    "not_regular_file", "Zone Override path must be a regular file."
                ) from None
            raise _single_issue_error(
                "read_error", "Zone Override file could not be read."
            ) from None
    raise _single_issue_error("access_error", "Zone Override file could not be accessed.")


def _read_regular_file_bounded(path: Path) -> bytes | None:
    """Open path once without blocking on FIFOs, verify regular file, and cap read size."""
    fd = _open_override_fd(path)
    if fd is None:
        return None
    too_large_msg = f"Zone Override file exceeds maximum size ({_MAX_OVERRIDE_BYTES} bytes)."
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise _single_issue_error(
                "not_regular_file", "Zone Override path must be a regular file."
            )
        if file_stat.st_size > _MAX_OVERRIDE_BYTES:
            raise _single_issue_error("file_too_large", too_large_msg)
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, _MAX_OVERRIDE_BYTES + 1 - total)
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > _MAX_OVERRIDE_BYTES:
                raise _single_issue_error("file_too_large", too_large_msg)
        return b"".join(chunks)
    except OSError:
        raise _single_issue_error("read_error", "Zone Override file could not be read.") from None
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
        """Return True if a Zone Override entry exists or cannot be inspected safely."""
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
            raise _single_issue_error(
                "invalid_utf8", "Zone Override file is not valid UTF-8."
            ) from None

        try:
            parsed = yaml.load(raw_text, Loader=_StrictOverrideLoader)
        except yaml.YAMLError as exc:
            detail = _format_override_yaml_error(exc)
            raise ZoneOverrideError(
                f"Invalid Zone Override: {detail}",
                issues=(ZoneOverrideIssue(field="", code="yaml_syntax", message=detail),),
            ) from None
        except RecursionError:
            detail = "YAML nesting is too deep."
            raise ZoneOverrideError(
                f"Invalid Zone Override: {detail}",
                issues=(ZoneOverrideIssue(field="", code="yaml_depth", message=detail),),
            ) from None
        except (ValueError, KeyError, AttributeError):
            raise _single_issue_error("yaml_value", "Invalid Zone Override YAML value.") from None

        if not isinstance(parsed, dict):
            raise _single_issue_error(
                "mapping_type",
                "Zone Override file must contain a YAML mapping at the root.",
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
        except (OSError, ValueError):
            raise _single_issue_error(
                "write_error", "Failed to write Zone Override file."
            ) from None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)

        try:
            _fsync_directory(parent)
        except OSError:
            raise _single_issue_error(
                "sync_error", "Failed to sync Zone Override directory after write."
            ) from None

        return zone

    def reset(self) -> ProtectedZoneConfig:
        """Remove the Zone Override file if present and return the base Protected Zone."""
        try:
            os.unlink(self._override_path)
        except FileNotFoundError:
            return self._base_zone
        except (OSError, ValueError):
            raise _single_issue_error(
                "remove_error", "Failed to remove Zone Override file."
            ) from None
        try:
            _fsync_directory(self._override_path.parent)
        except OSError:
            raise _single_issue_error(
                "sync_error", "Failed to sync Zone Override directory after removal."
            ) from None
        return self._base_zone
