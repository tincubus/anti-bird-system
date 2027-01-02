"""Opt-in local Training Sample store for clean frames, YOLO pre-labels, and metadata."""

from __future__ import annotations

import contextlib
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


def validate_sample_id(sample_id: object) -> str:
    """Validate that a sample ID is safe and cannot traverse outside the store directory."""
    if not isinstance(sample_id, str):
        raise InvalidSampleIdError("Sample ID must be a string.")
    if (
        sample_id in ("", ".", "..")
        or ".." in sample_id
        or "/" in sample_id
        or "\\" in sample_id
        or "\x00" in sample_id
        or not _SAMPLE_ID_PATTERN.fullmatch(sample_id)
    ):
        raise InvalidSampleIdError(f"Invalid Training Sample ID: {sample_id!r}")
    return sample_id


def _to_utc_datetime(moment: datetime) -> datetime:
    return moment.astimezone(UTC)


def _parse_iso_timestamp(value: object) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    ts = _to_utc_datetime(parsed).timestamp()
    return ts if math.isfinite(ts) else None


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _build_label_to_class_id(detector_config: DetectorConfig) -> dict[str, int]:
    combined = {**detector_config.bird_class_ids, **detector_config.veto_class_ids}
    mapping: dict[str, int] = {}
    for class_id in sorted(combined):
        mapping.setdefault(combined[class_id], class_id)
    return mapping


def _format_detection_and_label(
    detections: Sequence[Detection],
    label_to_class_id: dict[str, int],
    image_width: int,
    image_height: int,
) -> tuple[tuple[dict[str, object], ...], str]:
    max_w = float(image_width)
    max_h = float(image_height)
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
        x1 = max(0.0, min(max_w, box.x1))
        y1 = max(0.0, min(max_h, box.y1))
        x2 = max(0.0, min(max_w, box.x2))
        y2 = max(0.0, min(max_h, box.y2))
        if x2 <= x1 or y2 <= y1:
            continue
        cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / max_w))
        cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / max_h))
        width = max(0.0, min(1.0, (x2 - x1) / max_w))
        height = max(0.0, min(1.0, (y2 - y1) / max_h))
        if not all(math.isfinite(val) for val in (cx, cy, width, height)):
            raise ValueError("Normalized YOLO coordinates must be finite numbers.")
        yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}")

    label_text = ("\n".join(yolo_lines) + "\n") if yolo_lines else ""
    return tuple(serialized), label_text


def _serialize_metadata(record: TrainingSampleRecord) -> bytes:
    encoded = json.dumps(
        record.to_dict(),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    return (encoded + "\n").encode("utf-8")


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
    if not _is_non_bool_int(width) or not _is_non_bool_int(height) or width <= 0 or height <= 0:
        raise ValueError("Training Sample image dimensions must be positive integers.")

    raw_model_path = payload.get("model_path")
    if raw_model_path is not None and not isinstance(raw_model_path, str):
        raise ValueError("Training Sample model_path must be a string or null.")

    raw_input_size = payload.get("model_input_size")
    if raw_input_size is not None and (not _is_non_bool_int(raw_input_size) or raw_input_size <= 0):
        raise ValueError("Training Sample model_input_size must be a positive integer or null.")

    raw_conf = payload.get("confidence_threshold")
    if raw_conf is not None and (
        isinstance(raw_conf, bool)
        or not isinstance(raw_conf, (int, float))
        or not math.isfinite(raw_conf)
    ):
        raise ValueError("Training Sample confidence_threshold must be a finite number or null.")

    raw_detections = payload.get("detections")
    if not isinstance(raw_detections, list) or not all(
        isinstance(item, dict) for item in raw_detections
    ):
        raise ValueError("Training Sample detections must be a list of objects.")

    record = TrainingSampleRecord(
        sample_id=expected_id,
        timestamp=timestamp,
        category=category,
        status=status,
        image_width=int(width),
        image_height=int(height),
        model_path=raw_model_path,
        model_input_size=int(raw_input_size) if raw_input_size is not None else None,
        confidence_threshold=float(raw_conf) if raw_conf is not None else None,
        detections=tuple(dict(item) for item in raw_detections),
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


def _check_regular_file_not_symlink(path: Path, sample_id: str) -> os.stat_result:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise InvalidSampleIdError(f"Sample file must be a regular non-symlink file: {sample_id}")
    return info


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
            raise InvalidSampleIdError(f"Sample path must not be a symlink: {validated}")
        resolved = candidate.resolve()
        if resolved.parent != root or not resolved.is_relative_to(root):
            raise InvalidSampleIdError(f"Sample path escapes store directory: {validated}")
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
            if entry.name.startswith(".") or entry.suffix.lower() != _METADATA_SUFFIX:
                continue
            sample_id = entry.stem
            try:
                validate_sample_id(sample_id)
                _check_regular_file_not_symlink(entry, sample_id)
            except (InvalidSampleIdError, FileNotFoundError):
                continue
            sample_ids.append(sample_id)
        return sample_ids

    def _load_record_locked(
        self,
        sample_id: str,
    ) -> tuple[TrainingSampleRecord, float, Path]:
        meta_path = self._resolve_sample_path(sample_id, _METADATA_SUFFIX)
        try:
            _check_regular_file_not_symlink(meta_path, sample_id)
        except FileNotFoundError:
            raise
        raw_text = meta_path.read_text(encoding="utf-8")
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt Training Sample metadata: {sample_id}") from exc
        record, sample_ts = _parse_metadata_record(payload, sample_id)
        return record, sample_ts, meta_path

    def _read_pruning_entry_locked(
        self,
        directory: Path,
        sample_id: str,
    ) -> tuple[str, float, CurationStatus, int] | None:
        total_size = 0
        meta_mtime: float | None = None
        for suffix in _TRIPLET_SUFFIXES:
            path = directory / f"{sample_id}{suffix}"
            try:
                info = _check_regular_file_not_symlink(path, sample_id)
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
            record, sample_ts, _meta_path = self._load_record_locked(sample_id)
            return sample_id, sample_ts, record.status, total_size
        except (OSError, ValueError):
            return sample_id, meta_mtime, CurationStatus.UNREVIEWED, total_size

    def _delete_triplet_files_locked(self, directory: Path, sample_id: str) -> bool:
        paths = [self._resolve_sample_path(sample_id, suffix) for suffix in _TRIPLET_SUFFIXES]
        for path in paths:
            try:
                _check_regular_file_not_symlink(path, sample_id)
            except FileNotFoundError:
                continue
        deleted = False
        for path in paths:
            try:
                path.unlink()
                deleted = True
            except FileNotFoundError:
                continue
        return deleted

    def _prune_locked(self, *, now_ts: float, protected_id: str | None = None) -> None:
        directory = self._config.directory
        if not directory.is_dir():
            return
        max_age_seconds = self._config.max_age_days * _SECONDS_PER_DAY
        max_total_bytes = self._config.max_total_mb * _BYTES_PER_MB

        survivors: list[tuple[str, float, CurationStatus, int]] = []
        for sample_id in self._iter_sample_ids_locked(directory):
            entry = self._read_pruning_entry_locked(directory, sample_id)
            if entry is None:
                continue
            sid, sample_ts, status, size = entry
            if sid != protected_id and (now_ts - sample_ts) > max_age_seconds:
                self._delete_triplet_files_locked(directory, sid)
            else:
                survivors.append((sid, sample_ts, status, size))

        total_bytes = sum(item[3] for item in survivors)
        if total_bytes <= max_total_bytes:
            return

        # Evict unreviewed oldest-first, then curated (confirmed / false_positive) oldest-first.
        survivors.sort(
            key=lambda item: (
                item[0] == protected_id,
                item[2] is not CurationStatus.UNREVIEWED,
                item[1],
                item[0],
            )
        )
        for sid, _sample_ts, _status, size in survivors:
            if total_bytes <= max_total_bytes or sid == protected_id:
                break
            self._delete_triplet_files_locked(directory, sid)
            total_bytes -= size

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

            utc_now = _to_utc_datetime(self._clock.now())
            now_ts = utc_now.timestamp()
            utc_sample = _to_utc_datetime(timestamp) if timestamp is not None else utc_now
            sample_ts = utc_sample.timestamp()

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
                    record, sample_ts, _meta_path = self._load_record_locked(sample_id)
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

    def get_sample(self, sample_id: str) -> TrainingSampleRecord | None:
        """Return metadata for a validated sample ID, or None if absent."""
        with self._lock:
            self._resolve_triplet_paths(sample_id)
            try:
                record, _sample_ts, _meta_path = self._load_record_locked(sample_id)
            except FileNotFoundError:
                return None
            return record

    def get_image_path(self, sample_id: str) -> Path:
        """Return the validated regular path to a sample's clean JPEG file."""
        with self._lock:
            img_path = self._resolve_sample_path(sample_id, _IMAGE_SUFFIX)
            _check_regular_file_not_symlink(img_path, sample_id)
            return img_path

    def mark_confirmed(self, sample_id: str) -> TrainingSampleRecord:
        """Mark a sample confirmed while preserving its YOLO pre-label file."""
        with self._lock:
            self._resolve_triplet_paths(sample_id)
            record, sample_ts, meta_path = self._load_record_locked(sample_id)
            updated = replace(record, status=CurationStatus.CONFIRMED)
            tmp_meta = _write_temp_file(meta_path.parent, _serialize_metadata(updated), sample_ts)
            try:
                tmp_meta.replace(meta_path)
            except Exception:
                _remove_files_quietly([tmp_meta])
                raise
            return updated

    def mark_false_positive(self, sample_id: str) -> TrainingSampleRecord:
        """Mark a sample false_positive and rewrite its YOLO label as an empty hard negative."""
        with self._lock:
            _img_path, label_path, meta_path = self._resolve_triplet_paths(sample_id)
            record, sample_ts, meta_path = self._load_record_locked(sample_id)
            had_label = False
            original_label_bytes = b""
            original_label_mtime = sample_ts
            try:
                label_info = _check_regular_file_not_symlink(label_path, sample_id)
                original_label_bytes = label_path.read_bytes()
                original_label_mtime = label_info.st_mtime
                had_label = True
            except FileNotFoundError:
                pass

            updated = replace(record, status=CurationStatus.FALSE_POSITIVE)
            tmp_label = _write_temp_file(label_path.parent, b"", sample_ts)
            tmp_meta: Path | None = None
            label_replaced = False
            try:
                tmp_meta = _write_temp_file(
                    meta_path.parent,
                    _serialize_metadata(updated),
                    sample_ts,
                )
                tmp_label.replace(label_path)
                label_replaced = True
                tmp_meta.replace(meta_path)
                return updated
            except Exception:
                _remove_files_quietly([tmp_label] + ([tmp_meta] if tmp_meta is not None else []))
                if label_replaced:
                    if had_label:
                        with contextlib.suppress(OSError):
                            restore_tmp = _write_temp_file(
                                label_path.parent,
                                original_label_bytes,
                                original_label_mtime,
                            )
                            restore_tmp.replace(label_path)
                    else:
                        _remove_files_quietly([label_path])
                raise

    def delete_sample(self, sample_id: str) -> bool:
        """Delete a sample's JPEG, YOLO label, and metadata files safely."""
        with self._lock:
            self._resolve_triplet_paths(sample_id)
            directory = self._config.directory
            if not directory.is_dir():
                return False
            return self._delete_triplet_files_locked(directory, sample_id)
