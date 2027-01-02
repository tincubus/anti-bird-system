"""Opt-in local Training Sample store for clean frames, YOLO pre-labels, and metadata."""

from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import re
import stat
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import TypeGuard

import cv2

from anti_bird.annotate import to_bgr_copy
from anti_bird.config import DetectorConfig, TrainingSampleConfig
from anti_bird.domain import Detection, Frame
from anti_bird.ports import Clock
from anti_bird.secrets import redact_urls_in_text

_SAMPLE_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_IMAGE_SUFFIX = ".jpg"
_LABEL_SUFFIX = ".txt"
_METADATA_SUFFIX = ".json"
_TRIPLET_SUFFIXES = (_IMAGE_SUFFIX, _LABEL_SUFFIX, _METADATA_SUFFIX)
_SECONDS_PER_DAY = 86400.0
_BYTES_PER_MB = 1024.0 * 1024.0
_MAX_METADATA_BYTES = 1024 * 1024
_MAX_LABEL_BYTES = 1024 * 1024
_MAX_IMAGE_BYTES = 64 * 1024 * 1024
_READ_CHUNK_BYTES = 65536


class InvalidSampleIdError(ValueError):
    """Raised when a Training Sample ID is malformed or attempts path traversal."""


class SampleCategory(StrEnum):
    """Capture reason for a harvested Training Sample."""

    TRIGGER = "trigger"
    SAFETY_VETO = "safety_veto"
    UNCERTAIN = "uncertain"


class CurationStatus(StrEnum):
    """Review status assigned to a harvested Training Sample."""

    UNREVIEWED = "unreviewed"
    CONFIRMED = "confirmed"
    FALSE_POSITIVE = "false_positive"


@dataclass(frozen=True)
class TrainingSampleRecord:
    """Immutable metadata view of a single harvested Training Sample triplet."""

    sample_id: str
    timestamp: str
    category: SampleCategory
    status: CurationStatus
    image_width: int
    image_height: int
    model_path: str | None
    detections: tuple[dict[str, object], ...]
    image_filename: str
    label_filename: str
    metadata_filename: str
    model_input_size: int | None = None
    confidence_threshold: float | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize this record to a deterministic JSON-compatible dictionary."""
        return {
            "sample_id": self.sample_id,
            "timestamp": self.timestamp,
            "category": self.category.value,
            "status": self.status.value,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "model_path": self.model_path,
            "model_input_size": self.model_input_size,
            "confidence_threshold": self.confidence_threshold,
            "detections": list(self.detections),
            "image_filename": self.image_filename,
            "label_filename": self.label_filename,
            "metadata_filename": self.metadata_filename,
        }


@dataclass(frozen=True)
class _PruningEntry:
    sample_id: str
    sample_ts: float
    status: CurationStatus
    total_bytes: int


def validate_sample_id(sample_id: object) -> str:
    """Validate that a sample ID is safe and cannot traverse outside the store directory."""
    if not isinstance(sample_id, str):
        raise InvalidSampleIdError("Sample ID must be a string.")
    if ".." in sample_id or not _SAMPLE_ID_PATTERN.fullmatch(sample_id):
        raise InvalidSampleIdError("Invalid Training Sample ID.")
    return sample_id


def _to_utc_datetime(moment: datetime) -> datetime:
    return moment.astimezone(UTC)


def _timestamp_to_epoch(moment: datetime) -> tuple[datetime, float]:
    try:
        utc = _to_utc_datetime(moment)
        ts = utc.timestamp()
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError("Training Sample timestamp is out of supported range.") from exc
    if not math.isfinite(ts):
        raise ValueError("Training Sample timestamp must be finite.")
    return utc, ts


def _parse_iso_timestamp(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
        ts = _to_utc_datetime(parsed).timestamp()
    except (ValueError, OverflowError, OSError):
        return None
    return ts if math.isfinite(ts) else None


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _is_finite_int(value: object) -> TypeGuard[int]:
    return _is_non_bool_int(value) and _is_finite_number(value)


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}.")


def _build_label_to_class_id(detector_config: DetectorConfig) -> dict[str, int]:
    combined = {**detector_config.bird_class_ids, **detector_config.veto_class_ids}
    mapping: dict[str, int] = {}
    for class_id in sorted(combined):
        mapping.setdefault(combined[class_id], class_id)
    return mapping


def _format_yolo_line(
    class_id: int,
    raw_x1: float,
    raw_y1: float,
    raw_x2: float,
    raw_y2: float,
    image_width: int,
    image_height: int,
) -> str | None:
    max_w = float(image_width)
    max_h = float(image_height)
    x1 = max(0.0, min(max_w, raw_x1))
    y1 = max(0.0, min(max_h, raw_y1))
    x2 = max(0.0, min(max_w, raw_x2))
    y2 = max(0.0, min(max_h, raw_y2))
    if x2 <= x1 or y2 <= y1:
        return None
    cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / max_w))
    cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / max_h))
    width = max(0.0, min(1.0, (x2 - x1) / max_w))
    height = max(0.0, min(1.0, (y2 - y1) / max_h))
    return f"{class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}"


def _format_detection_and_label(
    detections: Sequence[Detection],
    label_to_class_id: dict[str, int],
    image_width: int,
    image_height: int,
) -> tuple[tuple[dict[str, object], ...], str]:
    serialized: list[dict[str, object]] = []
    yolo_lines: list[str] = []

    for detection in detections:
        class_id = label_to_class_id.get(detection.label)
        if class_id is None:
            raise ValueError(f"Unmapped detection label for Training Sample: {detection.label!r}.")
        box = detection.box
        serialized.append(
            {
                "label": detection.label,
                "class_id": class_id,
                "confidence": detection.confidence,
                "box": {
                    "x1": box.x1,
                    "y1": box.y1,
                    "x2": box.x2,
                    "y2": box.y2,
                },
            }
        )
        line = _format_yolo_line(
            class_id,
            box.x1,
            box.y1,
            box.x2,
            box.y2,
            image_width,
            image_height,
        )
        if line is not None:
            yolo_lines.append(line)

    label_text = ("\n".join(yolo_lines) + "\n") if yolo_lines else ""
    return tuple(serialized), label_text


def _render_labels_from_record(record: TrainingSampleRecord) -> bytes:
    """Regenerate YOLO label bytes from serialized detection metadata."""
    yolo_lines: list[str] = []
    for item in record.detections:
        class_id = item.get("class_id")
        box = item.get("box")
        if not _is_non_bool_int(class_id) or class_id < 0 or not isinstance(box, dict):
            raise ValueError("Training Sample detection metadata is invalid for label restore.")
        raw_x1, raw_y1, raw_x2, raw_y2 = box.get("x1"), box.get("y1"), box.get("x2"), box.get("y2")
        if not (
            _is_finite_number(raw_x1)
            and _is_finite_number(raw_y1)
            and _is_finite_number(raw_x2)
            and _is_finite_number(raw_y2)
        ):
            raise ValueError("Training Sample bounding box metadata is invalid for label restore.")
        x1, y1, x2, y2 = float(raw_x1), float(raw_y1), float(raw_x2), float(raw_y2)
        if x2 < x1 or y2 < y1:
            raise ValueError("Training Sample bounding box metadata is inverted.")
        line = _format_yolo_line(
            class_id,
            x1,
            y1,
            x2,
            y2,
            record.image_width,
            record.image_height,
        )
        if line is not None:
            yolo_lines.append(line)
    return (("\n".join(yolo_lines) + "\n") if yolo_lines else "").encode("utf-8")


def _serialize_metadata(record: TrainingSampleRecord) -> bytes:
    encoded = json.dumps(
        record.to_dict(),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    return (encoded + "\n").encode("utf-8")


def _check_payload_size(label_bytes: bytes, metadata_bytes: bytes) -> None:
    if len(label_bytes) > _MAX_LABEL_BYTES or len(metadata_bytes) > _MAX_METADATA_BYTES:
        raise ValueError("Training Sample label or metadata exceeds maximum allowed size.")


def _validate_detection_dict(item: object) -> dict[str, object]:
    if not isinstance(item, dict):
        raise ValueError("Training Sample detections must be a list of objects.")
    allowed_keys = {"label", "class_id", "confidence", "box"}
    if set(item) != allowed_keys:
        raise ValueError("Training Sample detection object has invalid keys.")
    label = item["label"]
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Training Sample detection label must be a non-empty string.")
    class_id = item["class_id"]
    if not _is_finite_int(class_id) or class_id < 0:
        raise ValueError("Training Sample detection class_id must be a non-negative integer.")
    confidence = item["confidence"]
    if not _is_finite_number(confidence):
        raise ValueError("Training Sample detection confidence must be finite.")
    raw_box = item["box"]
    if not isinstance(raw_box, dict) or set(raw_box) != {"x1", "y1", "x2", "y2"}:
        raise ValueError("Training Sample detection box must contain exactly x1, y1, x2, y2.")
    x1, y1, x2, y2 = raw_box["x1"], raw_box["y1"], raw_box["x2"], raw_box["y2"]
    if not (
        _is_finite_number(x1)
        and _is_finite_number(y1)
        and _is_finite_number(x2)
        and _is_finite_number(y2)
    ):
        raise ValueError("Training Sample detection box coordinates must be finite.")
    fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
    if fx2 < fx1 or fy2 < fy1:
        raise ValueError("Training Sample detection box coordinates are inverted.")
    return {
        "label": label,
        "class_id": class_id,
        "confidence": float(confidence),
        "box": {"x1": fx1, "y1": fy1, "x2": fx2, "y2": fy2},
    }


def _parse_metadata_record(
    payload: object,
    expected_id: str,
) -> tuple[TrainingSampleRecord, float]:
    if not isinstance(payload, dict):
        raise ValueError("Training Sample metadata must be a JSON object.")
    if payload.get("sample_id") != expected_id:
        raise ValueError("Training Sample metadata sample_id does not match filename.")
    timestamp = payload.get("timestamp")
    sample_ts = _parse_iso_timestamp(timestamp)
    if not isinstance(timestamp, str) or sample_ts is None:
        raise ValueError("Training Sample metadata timestamp is invalid.")

    raw_category = payload.get("category")
    raw_status = payload.get("status")
    if not isinstance(raw_category, str) or not isinstance(raw_status, str):
        raise ValueError("Training Sample metadata category/status must be strings.")
    category = SampleCategory(raw_category)
    status = CurationStatus(raw_status)

    width = payload.get("image_width")
    height = payload.get("image_height")
    if not _is_finite_int(width) or not _is_finite_int(height) or width <= 0 or height <= 0:
        raise ValueError("Training Sample image dimensions must be positive finite integers.")

    raw_model_path = payload.get("model_path")
    if raw_model_path is not None and not isinstance(raw_model_path, str):
        raise ValueError("Training Sample model_path must be a string or null.")

    raw_input_size = payload.get("model_input_size")
    if raw_input_size is not None and (not _is_finite_int(raw_input_size) or raw_input_size <= 0):
        raise ValueError("Training Sample model_input_size must be a positive integer or null.")

    raw_threshold = payload.get("confidence_threshold")
    if raw_threshold is not None and not _is_finite_number(raw_threshold):
        raise ValueError("Training Sample confidence_threshold must be a finite number or null.")

    raw_detections = payload.get("detections")
    if not isinstance(raw_detections, list):
        raise ValueError("Training Sample detections must be a list of objects.")
    detections = tuple(_validate_detection_dict(item) for item in raw_detections)

    record = TrainingSampleRecord(
        sample_id=expected_id,
        timestamp=timestamp,
        category=category,
        status=status,
        image_width=width,
        image_height=height,
        model_path=raw_model_path,
        model_input_size=raw_input_size,
        confidence_threshold=float(raw_threshold) if raw_threshold is not None else None,
        detections=detections,
        image_filename=f"{expected_id}{_IMAGE_SUFFIX}",
        label_filename=f"{expected_id}{_LABEL_SUFFIX}",
        metadata_filename=f"{expected_id}{_METADATA_SUFFIX}",
    )
    return record, sample_ts


def _write_temp_file(directory: Path, payload: bytes, mtime_ts: float) -> Path:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=directory,
            prefix=".tmp_",
            suffix=".part",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
        os.utime(tmp_path, (mtime_ts, mtime_ts))
        result = tmp_path
        tmp_path = None
        return result
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _triplet_has_any_entry(directory: Path, sample_id: str) -> bool:
    for suffix in _TRIPLET_SUFFIXES:
        candidate = directory / f"{sample_id}{suffix}"
        try:
            candidate.lstat()
        except FileNotFoundError:
            continue
        return True
    return False


def _remove_files_quietly(paths: Sequence[Path]) -> None:
    for path in paths:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def _check_regular_file_not_symlink(path: Path) -> os.stat_result:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise InvalidSampleIdError("Sample file must be a regular non-symlink file.")
    return info


def _read_regular_file_bounded(path: Path, max_bytes: int) -> tuple[bytes, float]:
    """Open path once without following symlinks or blocking on FIFOs, reading at most max_bytes."""
    flags = os.O_RDONLY
    for flag_name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, flag_name, 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EISDIR):
            raise InvalidSampleIdError("Sample file must be a regular non-symlink file.") from None
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise InvalidSampleIdError("Sample file must be a regular non-symlink file.")
        if info.st_size > max_bytes:
            raise ValueError("Training Sample file exceeds maximum allowed size.")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(_READ_CHUNK_BYTES, max_bytes + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("Training Sample file exceeds maximum allowed size.")
        return b"".join(chunks), info.st_mtime
    finally:
        os.close(fd)


def _validate_pagination_arg(value: int, name: str) -> int:
    if not _is_non_bool_int(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


class TrainingSampleStore:
    """Thread-safe, opt-in local store for clean Training Sample triplets."""

    def __init__(
        self,
        config: TrainingSampleConfig,
        detector_config: DetectorConfig,
        clock: Clock,
    ) -> None:
        self._config = config
        self._clock = clock
        self._label_to_class_id = _build_label_to_class_id(detector_config)
        self._model_path = (
            redact_urls_in_text(detector_config.model_path.name)
            if detector_config.model_path is not None
            else None
        )
        self._model_input_size = detector_config.input_size
        self._confidence_threshold = detector_config.confidence_threshold
        self._lock = threading.Lock()
        self._sequence = 0
        self._last_uncertain_monotonic: float | None = None

    @property
    def enabled(self) -> bool:
        """Return True when Training Sample harvesting is enabled."""
        return self._config.enabled

    @property
    def uncertain_min_confidence(self) -> float | None:
        """Return the configured sub-threshold uncertain floor, or None if disabled."""
        return self._config.uncertain_min_confidence

    def _uncertain_cooldown_active_locked(self, mono_now: float) -> bool:
        if self._last_uncertain_monotonic is None:
            return False
        elapsed = mono_now - self._last_uncertain_monotonic
        return 0.0 <= elapsed < self._config.uncertain_cooldown_seconds

    def _resolve_sample_path(self, sample_id: str, suffix: str) -> Path:
        validated = validate_sample_id(sample_id)
        root = self._config.directory.resolve()
        candidate = root / f"{validated}{suffix}"
        if candidate.is_symlink():
            raise InvalidSampleIdError("Sample path must not be a symlink.")
        resolved = candidate.resolve()
        if resolved.parent != root:
            raise InvalidSampleIdError("Sample path escapes store directory.")
        return resolved

    def _resolve_triplet_paths(self, sample_id: str) -> tuple[Path, Path, Path]:
        return (
            self._resolve_sample_path(sample_id, _IMAGE_SUFFIX),
            self._resolve_sample_path(sample_id, _LABEL_SUFFIX),
            self._resolve_sample_path(sample_id, _METADATA_SUFFIX),
        )

    def _next_sample_id_locked(
        self,
        directory: Path,
        utc_sample: datetime,
        category: SampleCategory,
    ) -> str:
        ts_slug = utc_sample.strftime("%Y%m%dT%H%M%S_%fZ")
        dir_exists = directory.is_dir()
        while True:
            self._sequence += 1
            candidate_id = f"{ts_slug}_{self._sequence:06d}_{category.value}"
            if not dir_exists or not _triplet_has_any_entry(directory, candidate_id):
                return candidate_id

    def _commit_triplet_atomic(
        self,
        directory: Path,
        sample_id: str,
        image_bytes: bytes,
        label_bytes: bytes,
        metadata_bytes: bytes,
        sample_ts: float,
    ) -> None:
        staged: list[tuple[Path, Path]] = []
        committed: list[Path] = []
        try:
            for suffix, payload in (
                (_IMAGE_SUFFIX, image_bytes),
                (_LABEL_SUFFIX, label_bytes),
                (_METADATA_SUFFIX, metadata_bytes),
            ):
                tmp_path = _write_temp_file(directory, payload, sample_ts)
                staged.append((tmp_path, directory / f"{sample_id}{suffix}"))
            for tmp_path, dest in staged:
                tmp_path.replace(dest)
                committed.append(dest)
        except Exception:
            _remove_files_quietly([tmp for tmp, _dest in staged])
            _remove_files_quietly(committed)
            raise

    def _iter_sample_ids_locked(self, directory: Path) -> list[str]:
        sample_ids: list[str] = []
        for entry in directory.iterdir():
            if entry.name.startswith(".") or entry.suffix != _METADATA_SUFFIX:
                continue
            sample_id = entry.stem
            try:
                validate_sample_id(sample_id)
                _check_regular_file_not_symlink(entry)
            except (InvalidSampleIdError, FileNotFoundError):
                continue
            sample_ids.append(sample_id)
        return sample_ids

    def _load_record_from_meta_locked(
        self,
        sample_id: str,
        meta_path: Path,
    ) -> tuple[TrainingSampleRecord, float]:
        raw_bytes, _mtime = _read_regular_file_bounded(meta_path, _MAX_METADATA_BYTES)
        try:
            payload = json.loads(
                raw_bytes.decode("utf-8"),
                parse_constant=_reject_json_constant,
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Corrupt Training Sample metadata.") from exc
        return _parse_metadata_record(payload, sample_id)

    def _validate_triplet_paths_locked(self, sample_id: str) -> tuple[Path, Path, Path]:
        img_path, label_path, meta_path = self._resolve_triplet_paths(sample_id)
        for sibling in (img_path, label_path, meta_path):
            with contextlib.suppress(FileNotFoundError):
                _check_regular_file_not_symlink(sibling)
        return img_path, label_path, meta_path

    def _read_pruning_entry_locked(
        self,
        directory: Path,
        sample_id: str,
    ) -> _PruningEntry | None:
        total_size = 0
        meta_mtime: float | None = None
        meta_path = directory / f"{sample_id}{_METADATA_SUFFIX}"
        for suffix in _TRIPLET_SUFFIXES:
            path = directory / f"{sample_id}{suffix}"
            try:
                info = _check_regular_file_not_symlink(path)
            except FileNotFoundError:
                continue
            except InvalidSampleIdError:
                return None
            total_size += info.st_size
            if suffix == _METADATA_SUFFIX:
                meta_mtime = info.st_mtime
        if meta_mtime is None:
            return None
        try:
            record, sample_ts = self._load_record_from_meta_locked(sample_id, meta_path)
            return _PruningEntry(
                sample_id=sample_id,
                sample_ts=sample_ts,
                status=record.status,
                total_bytes=total_size,
            )
        except (OSError, ValueError):
            return _PruningEntry(
                sample_id=sample_id,
                sample_ts=meta_mtime,
                status=CurationStatus.UNREVIEWED,
                total_bytes=total_size,
            )

    def _delete_triplet_files_locked(self, sample_id: str) -> bool:
        paths = self._resolve_triplet_paths(sample_id)
        for path in paths:
            try:
                _check_regular_file_not_symlink(path)
            except FileNotFoundError:
                continue
        deleted = False
        for path in paths:
            try:
                path.unlink()
                deleted = True
            except FileNotFoundError:
                continue
            except IsADirectoryError:
                raise InvalidSampleIdError("Sample path must not be a directory.") from None
        return deleted

    def _prune_locked(self, *, now_ts: float, protected_id: str | None = None) -> None:
        directory = self._config.directory
        if not directory.is_dir():
            return
        max_age_seconds = self._config.max_age_days * _SECONDS_PER_DAY
        max_total_bytes = self._config.max_total_mb * _BYTES_PER_MB

        survivors: list[_PruningEntry] = []
        for sample_id in self._iter_sample_ids_locked(directory):
            entry = self._read_pruning_entry_locked(directory, sample_id)
            if entry is None:
                continue
            if entry.sample_id != protected_id and (now_ts - entry.sample_ts) > max_age_seconds:
                self._delete_triplet_files_locked(entry.sample_id)
            else:
                survivors.append(entry)

        total_bytes = sum(item.total_bytes for item in survivors)
        if total_bytes <= max_total_bytes:
            return

        # Evict unreviewed oldest-first, then curated (confirmed / false_positive) oldest-first.
        survivors.sort(
            key=lambda item: (
                item.sample_id == protected_id,
                item.status is not CurationStatus.UNREVIEWED,
                item.sample_ts,
                item.sample_id,
            )
        )
        for item in survivors:
            if total_bytes <= max_total_bytes or item.sample_id == protected_id:
                break
            self._delete_triplet_files_locked(item.sample_id)
            total_bytes -= item.total_bytes

    def _replace_label_and_metadata_locked(
        self,
        label_path: Path,
        meta_path: Path,
        new_label_bytes: bytes,
        updated: TrainingSampleRecord,
        sample_ts: float,
    ) -> TrainingSampleRecord:
        had_label = False
        original_label_bytes = b""
        original_label_mtime = sample_ts
        try:
            original_label_bytes, original_label_mtime = _read_regular_file_bounded(
                label_path, _MAX_LABEL_BYTES
            )
            had_label = True
        except FileNotFoundError:
            pass

        metadata_bytes = _serialize_metadata(updated)
        _check_payload_size(new_label_bytes, metadata_bytes)
        tmp_label = _write_temp_file(label_path.parent, new_label_bytes, sample_ts)
        tmp_meta: Path | None = None
        label_replaced = False
        try:
            tmp_meta = _write_temp_file(meta_path.parent, metadata_bytes, sample_ts)
            tmp_label.replace(label_path)
            label_replaced = True
            tmp_meta.replace(meta_path)
            return updated
        except Exception as exc:
            _remove_files_quietly([tmp_label] + ([tmp_meta] if tmp_meta is not None else []))
            if label_replaced:
                if had_label:
                    restore_tmp: Path | None = None
                    try:
                        restore_tmp = _write_temp_file(
                            label_path.parent,
                            original_label_bytes,
                            original_label_mtime,
                        )
                        restore_tmp.replace(label_path)
                        restore_tmp = None
                    except OSError as rollback_exc:
                        exc.add_note(f"Label rollback failed ({type(rollback_exc).__name__}).")
                    finally:
                        if restore_tmp is not None:
                            _remove_files_quietly([restore_tmp])
                else:
                    try:
                        label_path.unlink(missing_ok=True)
                    except OSError as rollback_exc:
                        exc.add_note(f"Label rollback failed ({type(rollback_exc).__name__}).")
            raise

    def save_sample(
        self,
        frame: Frame,
        category: SampleCategory,
        detections: Sequence[Detection],
        *,
        timestamp: datetime | None = None,
    ) -> TrainingSampleRecord | None:
        """Save a clean frame, YOLO pre-label file, and metadata JSON; no-op when disabled."""
        if not self._config.enabled:
            return None

        if category is SampleCategory.UNCERTAIN:
            with self._lock:
                if self._uncertain_cooldown_active_locked(self._clock.monotonic()):
                    return None

        clean_bgr = to_bgr_copy(frame.image)
        image_height, image_width = int(clean_bgr.shape[0]), int(clean_bgr.shape[1])
        serialized_dets, label_text = _format_detection_and_label(
            detections,
            self._label_to_class_id,
            image_width,
            image_height,
        )

        try:
            ok, encoded = cv2.imencode(
                ".jpg",
                clean_bgr,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self._config.jpeg_quality)],
            )
        except cv2.error:
            raise RuntimeError("Training Sample JPEG encoding failed.") from None
        if not ok:
            raise RuntimeError("Failed to encode clean Training Sample JPEG.")

        image_bytes = encoded.tobytes()
        label_bytes = label_text.encode("utf-8")
        max_total_bytes = self._config.max_total_mb * _BYTES_PER_MB

        with self._lock:
            mono_now = self._clock.monotonic()
            if (
                category is SampleCategory.UNCERTAIN
                and self._uncertain_cooldown_active_locked(mono_now)
            ):
                return None

            utc_now, now_ts = _timestamp_to_epoch(self._clock.now())
            if timestamp is not None:
                utc_sample, sample_ts = _timestamp_to_epoch(timestamp)
            else:
                utc_sample, sample_ts = utc_now, now_ts

            directory = self._config.directory
            sample_id = self._next_sample_id_locked(directory, utc_sample, category)
            record = TrainingSampleRecord(
                sample_id=sample_id,
                timestamp=utc_sample.isoformat(),
                category=category,
                status=CurationStatus.UNREVIEWED,
                image_width=image_width,
                image_height=image_height,
                model_path=self._model_path,
                model_input_size=self._model_input_size,
                confidence_threshold=self._confidence_threshold,
                detections=serialized_dets,
                image_filename=f"{sample_id}{_IMAGE_SUFFIX}",
                label_filename=f"{sample_id}{_LABEL_SUFFIX}",
                metadata_filename=f"{sample_id}{_METADATA_SUFFIX}",
            )
            metadata_bytes = _serialize_metadata(record)
            _check_payload_size(label_bytes, metadata_bytes)
            new_triplet_bytes = len(image_bytes) + len(label_bytes) + len(metadata_bytes)
            if new_triplet_bytes > max_total_bytes:
                self._prune_locked(now_ts=now_ts, protected_id=None)
                return None

            directory.mkdir(parents=True, exist_ok=True)
            self._commit_triplet_atomic(
                directory,
                sample_id,
                image_bytes,
                label_bytes,
                metadata_bytes,
                sample_ts,
            )
            if category is SampleCategory.UNCERTAIN:
                self._last_uncertain_monotonic = mono_now
            self._prune_locked(now_ts=now_ts, protected_id=sample_id)
            return record

    def list_samples(
        self,
        *,
        status: CurationStatus | None = None,
        category: SampleCategory | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[TrainingSampleRecord], int]:
        """Return filtered Training Samples sorted newest-first alongside the total match count."""
        checked_offset = _validate_pagination_arg(offset, "offset")
        checked_limit = _validate_pagination_arg(limit, "limit")
        with self._lock:
            directory = self._config.directory
            if not directory.is_dir():
                return [], 0
            entries: list[tuple[float, str, TrainingSampleRecord]] = []
            for sample_id in self._iter_sample_ids_locked(directory):
                try:
                    _img_path, _label_path, meta_path = self._validate_triplet_paths_locked(
                        sample_id
                    )
                    record, sample_ts = self._load_record_from_meta_locked(sample_id, meta_path)
                except (OSError, ValueError):
                    continue
                if status is not None and record.status is not status:
                    continue
                if category is not None and record.category is not category:
                    continue
                entries.append((sample_ts, record.sample_id, record))
        entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
        total = len(entries)
        page = [item[2] for item in entries[checked_offset : checked_offset + checked_limit]]
        return page, total

    def list_all_samples(self) -> list[TrainingSampleRecord]:
        """Return all Training Samples sorted by sample ID, failing on symlinks or corrupt data."""
        with self._lock:
            directory = self._config.directory
            if not directory.is_dir():
                return []
            records: list[TrainingSampleRecord] = []
            for entry in sorted(directory.iterdir(), key=lambda path: path.name):
                if entry.name.startswith(".") or entry.suffix != _METADATA_SUFFIX:
                    continue
                sample_id = validate_sample_id(entry.stem)
                _img_path, _label_path, meta_path = self._validate_triplet_paths_locked(sample_id)
                record, _sample_ts = self._load_record_from_meta_locked(sample_id, meta_path)
                records.append(record)
            records.sort(key=lambda rec: rec.sample_id)
            return records

    def get_sample(self, sample_id: str) -> TrainingSampleRecord | None:
        """Return metadata for a validated sample ID, or None if absent."""
        with self._lock:
            _img_path, _label_path, meta_path = self._validate_triplet_paths_locked(sample_id)
            try:
                record, _sample_ts = self._load_record_from_meta_locked(sample_id, meta_path)
            except FileNotFoundError:
                return None
            return record

    def get_image_path(self, sample_id: str) -> Path:
        """Return the validated regular path to a sample's clean JPEG file."""
        with self._lock:
            img_path, _label_path, _meta_path = self._validate_triplet_paths_locked(sample_id)
            _check_regular_file_not_symlink(img_path)
            return img_path

    def read_sample_files(self, sample_id: str) -> tuple[bytes, bytes]:
        """Read a sample's clean JPEG and YOLO label bytes without following symlinks."""
        with self._lock:
            img_path, label_path, _meta_path = self._validate_triplet_paths_locked(sample_id)
            image_bytes, _img_mtime = _read_regular_file_bounded(img_path, _MAX_IMAGE_BYTES)
            label_bytes, _lbl_mtime = _read_regular_file_bounded(label_path, _MAX_LABEL_BYTES)
            return image_bytes, label_bytes

    def mark_confirmed(self, sample_id: str) -> TrainingSampleRecord:
        """Mark a sample confirmed, restoring YOLO pre-labels when absent or false_positive."""
        with self._lock:
            _img_path, label_path, meta_path = self._validate_triplet_paths_locked(sample_id)
            record, sample_ts = self._load_record_from_meta_locked(sample_id, meta_path)
            updated = replace(record, status=CurationStatus.CONFIRMED)
            label_missing_or_empty = False
            if record.detections:
                try:
                    existing_bytes, _mtime = _read_regular_file_bounded(
                        label_path, _MAX_LABEL_BYTES
                    )
                    label_missing_or_empty = existing_bytes == b""
                except FileNotFoundError:
                    label_missing_or_empty = True
            if record.status is CurationStatus.FALSE_POSITIVE or label_missing_or_empty:
                restored_labels = _render_labels_from_record(record)
                return self._replace_label_and_metadata_locked(
                    label_path,
                    meta_path,
                    restored_labels,
                    updated,
                    sample_ts,
                )
            metadata_bytes = _serialize_metadata(updated)
            _check_payload_size(b"", metadata_bytes)
            tmp_meta = _write_temp_file(meta_path.parent, metadata_bytes, sample_ts)
            try:
                tmp_meta.replace(meta_path)
            except Exception:
                _remove_files_quietly([tmp_meta])
                raise
            return updated

    def mark_false_positive(self, sample_id: str) -> TrainingSampleRecord:
        """Mark a sample false_positive and rewrite its YOLO label as an empty hard negative."""
        with self._lock:
            _img_path, label_path, meta_path = self._validate_triplet_paths_locked(sample_id)
            record, sample_ts = self._load_record_from_meta_locked(sample_id, meta_path)
            updated = replace(record, status=CurationStatus.FALSE_POSITIVE)
            return self._replace_label_and_metadata_locked(
                label_path,
                meta_path,
                b"",
                updated,
                sample_ts,
            )

    def delete_sample(self, sample_id: str) -> bool:
        """Delete a sample's JPEG, YOLO label, and metadata files safely."""
        with self._lock:
            self._resolve_triplet_paths(sample_id)
            if not self._config.directory.is_dir():
                return False
            return self._delete_triplet_files_locked(sample_id)
