"""Local-only rotating JSONL event logs and opt-in auto-pruned annotated JPEG snapshots."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Protocol

import cv2

from anti_bird.annotate import annotate_frame
from anti_bird.config import SnapshotConfig
from anti_bird.domain import Detection, DeterrencePulse, Frame, Polygon
from anti_bird.ports import Clock
from anti_bird.secrets import redact_urls_in_text

DEFAULT_LOG_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_LOG_BACKUP_COUNT = 3
_SECONDS_PER_DAY = 86400.0
_BYTES_PER_MB = 1024.0 * 1024.0


class EventKind(StrEnum):
    """Structured local event types recorded in the rotating JSONL log."""

    TRIGGER = "trigger"
    SAFETY_VETO = "safety_veto"
    HOURLY_CAP_SUPPRESSED = "hourly_cap_suppressed"
    STREAM_ERROR = "stream_error"
    ACTUATOR_ERROR = "actuator_error"
    TRAINING_SAMPLE_ERROR = "training_sample_error"


def serialize_detection(detection: Detection) -> dict[str, object]:
    """Convert a domain Detection to a JSON-serializable dictionary."""
    return {
        "label": detection.label,
        "confidence": detection.confidence,
        "box": {
            "x1": detection.box.x1,
            "y1": detection.box.y1,
            "x2": detection.box.x2,
            "y2": detection.box.y2,
        },
    }


def serialize_pulse(pulse: DeterrencePulse) -> dict[str, object]:
    """Convert a domain DeterrencePulse to a JSON-serializable dictionary."""
    return {
        "segments": [
            {"on_seconds": segment.on_seconds, "off_seconds": segment.off_seconds}
            for segment in pulse.segments
        ],
        "reason": pulse.reason,
    }


@dataclass(frozen=True)
class EventRecord:
    """Single structured audit record written to the local JSONL event log."""

    timestamp: str
    event: EventKind
    reason: str = ""
    bird_detections: tuple[dict[str, object], ...] = ()
    veto_detections: tuple[dict[str, object], ...] = ()
    pulse: dict[str, object] | None = None
    snapshot_path: str | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.reason:
            object.__setattr__(self, "reason", redact_urls_in_text(self.reason))
        if self.error is not None:
            object.__setattr__(self, "error", redact_urls_in_text(self.error))
        if self.pulse is not None:
            raw_reason = self.pulse.get("reason")
            if isinstance(raw_reason, str):
                redacted_reason = redact_urls_in_text(raw_reason)
                if redacted_reason != raw_reason:
                    copied_pulse = dict(self.pulse)
                    copied_pulse["reason"] = redacted_reason
                    object.__setattr__(self, "pulse", copied_pulse)

    def to_json_line(self) -> str:
        """Serialize this record to a deterministic single-line JSON string."""
        payload: dict[str, object] = {
            "timestamp": self.timestamp,
            "event": self.event.value,
            "reason": self.reason,
            "bird_detections": list(self.bird_detections),
            "veto_detections": list(self.veto_detections),
            "pulse": self.pulse,
            "snapshot_path": self.snapshot_path,
            "error": self.error,
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


class EventSink(Protocol):
    """Port interface for structured local event sinks."""

    def emit(self, record: EventRecord) -> None:
        """Persist a single event record."""
        ...

    def close(self) -> None:
        """Release any resources owned by the sink."""
        ...


class JsonlEventSink:
    """Thread-safe local JSONL event sink with deterministic size-based rotation."""

    def __init__(
        self,
        log_path: Path,
        *,
        max_bytes: int = DEFAULT_LOG_MAX_BYTES,
        backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
        clock: Clock | None = None,
    ) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer.")
        if isinstance(backup_count, bool) or not isinstance(backup_count, int) or backup_count < 1:
            raise ValueError("backup_count must be a positive integer.")
        self._log_path = log_path
        self._max_bytes = max_bytes
        self._backup_count = backup_count
        self._clock = clock
        self._lock = threading.Lock()

    def _backup_path(self, index: int) -> Path:
        return Path(f"{self._log_path}.{index}")

    def _rotate_locked(self) -> None:
        oldest = self._backup_path(self._backup_count)
        oldest.unlink(missing_ok=True)
        for index in range(self._backup_count - 1, 0, -1):
            src = self._backup_path(index)
            if src.exists():
                src.replace(self._backup_path(index + 1))
        if self._log_path.exists():
            self._log_path.replace(self._backup_path(1))

    def emit(self, record: EventRecord) -> None:
        """Append one validated JSONL line, rotating backups before exceeding max_bytes."""
        line_bytes = (record.to_json_line() + "\n").encode("utf-8")
        with self._lock:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            if self._log_path.exists():
                current_size = self._log_path.stat().st_size
                if current_size > 0 and current_size + len(line_bytes) > self._max_bytes:
                    self._rotate_locked()
            with self._log_path.open("ab") as handle:
                handle.write(line_bytes)

    def emit_error(
        self,
        kind: EventKind,
        message: str,
        *,
        timestamp: datetime | None = None,
    ) -> None:
        """Record a stream or actuator error with embedded URL credentials redacted."""
        now = (
            timestamp
            if timestamp is not None
            else (self._clock.now() if self._clock is not None else datetime.now().astimezone())
        )
        self.emit(
            EventRecord(
                timestamp=now.isoformat(),
                event=kind,
                error=redact_urls_in_text(message),
            )
        )

    def close(self) -> None:
        """Idempotent close hook (writes open and close per append under lock)."""


def _to_utc_datetime(moment: datetime) -> datetime:
    # `astimezone(UTC)` interprets naive datetimes as system local time (matching .timestamp()).
    return moment.astimezone(UTC)


def _list_managed_snapshots(directory: Path) -> list[tuple[Path, float, int]]:
    entries: list[tuple[Path, float, int]] = []
    for entry in directory.iterdir():
        if entry.suffix.lower() != ".jpg":
            continue
        try:
            info = entry.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode):
            continue
        entries.append((entry, info.st_mtime, info.st_size))
    return entries


class SnapshotStore:
    """Opt-in local annotated JPEG store with deterministic age and size retention pruning."""

    def __init__(self, config: SnapshotConfig, zone: Polygon, clock: Clock) -> None:
        self._config = config
        self._zone = zone
        self._clock = clock
        self._lock = threading.Lock()
        self._sequence = 0

    def update_zone(self, zone: Polygon) -> None:
        """Thread-safely swap the Protected Zone polygon rendered on future snapshots."""
        with self._lock:
            self._zone = zone

    def _prune_locked(
        self,
        *,
        now_ts: float,
        max_age_seconds: float,
        max_total_bytes: float,
        protected: Path | None = None,
    ) -> None:
        directory = self._config.directory
        if not directory.is_dir():
            return
        survivors: list[tuple[Path, float, int]] = []
        for path, mtime, size in _list_managed_snapshots(directory):
            if path != protected and (now_ts - mtime) > max_age_seconds:
                path.unlink(missing_ok=True)
            else:
                survivors.append((path, mtime, size))

        survivors.sort(key=lambda item: (item[0] == protected, item[1], item[0].name))
        total_bytes = sum(item[2] for item in survivors)
        for path, _mtime, size in survivors:
            if total_bytes <= max_total_bytes:
                break
            path.unlink(missing_ok=True)
            total_bytes -= size

    def _write_atomic(self, dest: Path, payload: bytes, now_ts: float) -> None:
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=dest.parent,
                prefix=".tmp_",
                suffix=".jpg.part",
                delete=False,
            ) as tmp_file:
                tmp_path = Path(tmp_file.name)
                tmp_file.write(payload)
            os.utime(tmp_path, (now_ts, now_ts))
            tmp_path.replace(dest)
            tmp_path = None
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    def _next_unique_path_locked(self, directory: Path, ts_slug: str, event: EventKind) -> Path:
        while True:
            self._sequence += 1
            candidate = directory / f"{ts_slug}_{event.value}_{self._sequence:06d}.jpg"
            if not (candidate.exists() or candidate.is_symlink()):
                return candidate

    def save_annotated(
        self,
        frame: Frame,
        event: EventKind,
        detections: Sequence[Detection],
        *,
        zone: Polygon | None = None,
    ) -> Path | None:
        """Save an annotated JPEG and prune old snapshots; no-op returning None when disabled."""
        if not self._config.enabled:
            return None

        if zone is None:
            with self._lock:
                active_zone = self._zone
        else:
            active_zone = zone
        annotated = annotate_frame(frame.image, active_zone, detections)
        try:
            ok, encoded = cv2.imencode(
                ".jpg",
                annotated,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self._config.jpeg_quality)],
            )
        except cv2.error:
            raise RuntimeError("JPEG encoding failed.") from None
        if not ok:
            raise RuntimeError("Failed to encode annotated JPEG snapshot.")
        payload = encoded.tobytes()
        max_age_seconds = self._config.max_age_days * _SECONDS_PER_DAY
        max_total_bytes = self._config.max_total_mb * _BYTES_PER_MB

        with self._lock:
            utc_now = _to_utc_datetime(self._clock.now())
            now_ts = utc_now.timestamp()
            if len(payload) > max_total_bytes:
                self._prune_locked(
                    now_ts=now_ts,
                    max_age_seconds=max_age_seconds,
                    max_total_bytes=max_total_bytes,
                )
                return None

            directory = self._config.directory
            directory.mkdir(parents=True, exist_ok=True)
            ts_slug = utc_now.strftime("%Y%m%dT%H%M%S_%fZ")
            dest = self._next_unique_path_locked(directory, ts_slug, event)
            self._write_atomic(dest, payload, now_ts)
            self._prune_locked(
                now_ts=now_ts,
                max_age_seconds=max_age_seconds,
                max_total_bytes=max_total_bytes,
                protected=dest,
            )
            return dest
