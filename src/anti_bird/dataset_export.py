"""Zero-PyTorch YOLO dataset packager for harvested Training Samples."""

from __future__ import annotations

import contextlib
import gzip
import io
import math
import os
import random
import re
import shutil
import tarfile
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import yaml

from anti_bird.config import AppConfig
from anti_bird.model_validator import redact_path_text
from anti_bird.training_samples import (
    CurationStatus,
    InvalidSampleIdError,
    TrainingSampleRecord,
    TrainingSampleStore,
    validate_sample_id,
)

DEFAULT_VAL_RATIO = 0.2
DEFAULT_SEED = 42
_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz")
_DETERMINISTIC_MTIME = 0
_TAR_DIR_MODE = 0o755
_TAR_FILE_MODE = 0o644
_CURATED_STATUSES = (CurationStatus.CONFIRMED, CurationStatus.FALSE_POSITIVE)
_NON_NEG_INT_PATTERN = re.compile(r"[0-9]+")
_UMASK_LOCK = threading.Lock()


class DatasetExportError(ValueError):
    """Raised when dataset export options, source samples, or destination are invalid."""


@dataclass(frozen=True)
class DatasetExportReport:
    """Summary of a completed YOLO dataset export."""

    output_path: Path
    archive_mode: bool
    total_samples: int
    train_count: int
    val_count: int
    curated_count: int
    hard_negative_count: int
    bird_class_ids: Mapping[int, str]
    veto_class_ids: Mapping[int, str]
    class_counts: Mapping[int, int]
    missing_veto_classes: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class _ExportPlan:
    store: TrainingSampleStore
    records_by_id: Mapping[str, TrainingSampleRecord]
    train_ids: tuple[str, ...]
    val_ids: tuple[str, ...]
    configured_class_ids: tuple[int, ...]
    data_yaml_bytes: bytes


class _UnusedClock:
    """Placeholder clock for read-only TrainingSampleStore operations."""

    def now(self) -> datetime:
        return datetime(1970, 1, 1, tzinfo=UTC)

    def monotonic(self) -> float:
        return 0.0


def _current_umask() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            if line.startswith("Umask:"):
                return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    with _UMASK_LOCK:
        mask = os.umask(0o077)
        os.umask(mask)
        return mask


def is_archive_path(path: Path) -> bool:
    """Return True when path uses a supported compressed tar archive suffix."""
    lower_name = path.name.lower()
    return any(lower_name.endswith(suffix) for suffix in _ARCHIVE_SUFFIXES)


def _split_sample_ids(
    sample_ids: list[str],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    ordered = sorted(sample_ids)
    random.Random(seed).shuffle(ordered)
    n = len(ordered)
    val_count = 0 if n == 1 else max(1, min(n - 1, round(n * val_ratio)))
    val_ids = tuple(sorted(ordered[:val_count]))
    train_ids = tuple(sorted(ordered[val_count:]))
    return train_ids, val_ids


def _count_label_instances(
    label_bytes: bytes,
    sample_id: str,
    class_counts: dict[int, int],
) -> None:
    try:
        content = label_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise DatasetExportError(
            f"Unable to decode YOLO label file for sample {sample_id!r} as UTF-8."
        ) from None
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5 or not _NON_NEG_INT_PATTERN.fullmatch(parts[0]):
            raise DatasetExportError(
                f"Malformed YOLO label for sample {sample_id!r} line {line_no}."
            )
        try:
            class_id = int(parts[0])
        except ValueError:
            raise DatasetExportError(
                f"Malformed YOLO class ID for sample {sample_id!r} line {line_no}."
            ) from None
        try:
            cx, cy, box_w, box_h = (float(token) for token in parts[1:])
        except ValueError:
            raise DatasetExportError(
                f"Malformed YOLO label coordinates for sample {sample_id!r} line {line_no}."
            ) from None
        if not all(math.isfinite(val) for val in (cx, cy, box_w, box_h)) or not (
            0.0 <= cx <= 1.0
            and 0.0 <= cy <= 1.0
            and 0.0 < box_w <= 1.0
            and 0.0 < box_h <= 1.0
        ):
            raise DatasetExportError(
                f"Invalid YOLO label bounds for sample {sample_id!r} line {line_no}."
            )
        if class_id not in class_counts:
            raise DatasetExportError(
                f"Unmapped YOLO class ID {class_id} for sample {sample_id!r} line {line_no}."
            )
        class_counts[class_id] += 1


def _read_and_validate_sample(
    store: TrainingSampleStore,
    record: TrainingSampleRecord,
    class_counts: dict[int, int],
) -> tuple[str, bytes, bytes, bool]:
    try:
        safe_id = validate_sample_id(record.sample_id)
        image_bytes, label_bytes = store.read_sample_files(safe_id)
    except (InvalidSampleIdError, OSError, ValueError) as exc:
        raise DatasetExportError(
            f"Failed to read Training Sample {record.sample_id!r}: {redact_path_text(str(exc))}"
        ) from None
    if not image_bytes:
        raise DatasetExportError(f"Empty JPEG image file for Training Sample {safe_id!r}.")
    is_hard_negative = record.status is CurationStatus.FALSE_POSITIVE
    if is_hard_negative:
        if label_bytes != b"":
            raise DatasetExportError(
                f"Hard-negative Training Sample {safe_id!r} must have an empty label file."
            )
    else:
        _count_label_instances(label_bytes, safe_id, class_counts)
    return safe_id, image_bytes, label_bytes, is_hard_negative


def _build_data_yaml_bytes(configured_classes: Mapping[int, str]) -> bytes:
    ordered_names = {
        class_id: configured_classes[class_id] for class_id in sorted(configured_classes)
    }
    payload = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "names": ordered_names,
    }
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True).encode("utf-8")


def _ensure_parent_dir(output_path: Path) -> None:
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DatasetExportError(
            f"Unable to create output parent directory for "
            f"{redact_path_text(str(output_path))}: {redact_path_text(str(exc))}"
        ) from None


def _commit_into_existing_empty_dir(staging_dir: Path, output_path: Path) -> None:
    if os.path.islink(output_path) or not output_path.is_dir():
        raise DatasetExportError(
            f"Output path is no longer a valid directory: {redact_path_text(str(output_path))}"
        )
    if any(output_path.iterdir()):
        raise DatasetExportError(
            f"Output directory must be empty or not yet exist: {redact_path_text(str(output_path))}"
        )
    # Preserve the existing directory inode (e.g., Path(".")) without altering its permissions;
    # roll back any moved entries if a later move or staging rmdir fails.
    moved: list[tuple[Path, Path]] = []
    try:
        for entry in sorted(staging_dir.iterdir(), key=lambda path: path.name):
            dest = output_path / entry.name
            os.replace(entry, dest)
            moved.append((entry, dest))
        staging_dir.rmdir()
    except BaseException as exc:
        for src, dest in reversed(moved):
            try:
                os.replace(dest, src)
            except OSError as rollback_exc:
                exc.add_note(f"Export rollback failed ({type(rollback_exc).__name__}).")
        raise


def _write_directory_dataset_streaming(
    output_path: Path,
    plan: _ExportPlan,
) -> tuple[dict[int, int], int]:
    _ensure_parent_dir(output_path)
    umask = _current_umask()
    staging_dir = Path(tempfile.mkdtemp(dir=output_path.parent, prefix=".tmp_export_"))
    class_counts = {class_id: 0 for class_id in plan.configured_class_ids}
    hard_negative_count = 0
    committed = False
    try:
        for split_name, split_ids in (("train", plan.train_ids), ("val", plan.val_ids)):
            images_dir = staging_dir / "images" / split_name
            labels_dir = staging_dir / "labels" / split_name
            images_dir.mkdir(parents=True, exist_ok=True)
            labels_dir.mkdir(parents=True, exist_ok=True)
            for sample_id in split_ids:
                safe_id, image_bytes, label_bytes, is_hn = _read_and_validate_sample(
                    plan.store,
                    plan.records_by_id[sample_id],
                    class_counts,
                )
                if is_hn:
                    hard_negative_count += 1
                (images_dir / f"{safe_id}.jpg").write_bytes(image_bytes)
                (labels_dir / f"{safe_id}.txt").write_bytes(label_bytes)
        (staging_dir / "data.yaml").write_bytes(plan.data_yaml_bytes)
        if os.path.lexists(output_path):
            _commit_into_existing_empty_dir(staging_dir, output_path)
        else:
            os.chmod(staging_dir, 0o777 & ~umask)
            os.replace(staging_dir, output_path)
        committed = True
    finally:
        if not committed:
            shutil.rmtree(staging_dir, ignore_errors=True)
    return class_counts, hard_negative_count


def _make_tar_info(arcname: str, *, is_dir: bool, size: int = 0) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=arcname)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = _DETERMINISTIC_MTIME
    if is_dir:
        info.type = tarfile.DIRTYPE
        info.mode = _TAR_DIR_MODE
        info.size = 0
    else:
        info.type = tarfile.REGTYPE
        info.mode = _TAR_FILE_MODE
        info.size = size
    return info


def _write_archive_dataset_streaming(
    output_path: Path,
    plan: _ExportPlan,
) -> tuple[dict[int, int], int]:
    _ensure_parent_dir(output_path)
    umask = _current_umask()
    class_counts = {class_id: 0 for class_id in plan.configured_class_ids}
    hard_negative_count = 0
    tmp_path: Path | None = None
    try:
        with (
            tempfile.TemporaryDirectory(
                dir=output_path.parent,
                prefix=".tmp_labels_",
            ) as label_stage_str,
            tempfile.NamedTemporaryFile(
                dir=output_path.parent,
                prefix=".tmp_export_",
                suffix=".tar.gz",
                delete=False,
            ) as raw_file,
        ):
            label_stage = Path(label_stage_str)
            tmp_path = Path(raw_file.name)
            staged_labels: dict[str, list[str]] = {"train": [], "val": []}
            with (
                gzip.GzipFile(
                    filename="",
                    mode="wb",
                    fileobj=raw_file,
                    mtime=_DETERMINISTIC_MTIME,
                ) as gz_file,
                tarfile.open(fileobj=gz_file, mode="w") as tf,
            ):
                tf.addfile(
                    _make_tar_info("data.yaml", is_dir=False, size=len(plan.data_yaml_bytes)),
                    io.BytesIO(plan.data_yaml_bytes),
                )
                tf.addfile(_make_tar_info("images", is_dir=True))
                for split_name, split_ids in (("train", plan.train_ids), ("val", plan.val_ids)):
                    tf.addfile(_make_tar_info(f"images/{split_name}", is_dir=True))
                    ordered_img_ids = sorted(split_ids, key=lambda sid: f"{sid}.jpg")
                    for sample_id in ordered_img_ids:
                        safe_id, image_bytes, label_bytes, is_hn = _read_and_validate_sample(
                            plan.store,
                            plan.records_by_id[sample_id],
                            class_counts,
                        )
                        if is_hn:
                            hard_negative_count += 1
                        tf.addfile(
                            _make_tar_info(
                                f"images/{split_name}/{safe_id}.jpg",
                                is_dir=False,
                                size=len(image_bytes),
                            ),
                            io.BytesIO(image_bytes),
                        )
                        (label_stage / f"{split_name}_{safe_id}.txt").write_bytes(label_bytes)
                        staged_labels[split_name].append(safe_id)

                tf.addfile(_make_tar_info("labels", is_dir=True))
                for split_name in ("train", "val"):
                    tf.addfile(_make_tar_info(f"labels/{split_name}", is_dir=True))
                    for safe_id in sorted(staged_labels[split_name], key=lambda sid: f"{sid}.txt"):
                        label_path = label_stage / f"{split_name}_{safe_id}.txt"
                        with label_path.open("rb") as label_handle:
                            size = os.fstat(label_handle.fileno()).st_size
                            tf.addfile(
                                _make_tar_info(
                                    f"labels/{split_name}/{safe_id}.txt",
                                    is_dir=False,
                                    size=size,
                                ),
                                label_handle,
                            )
        os.chmod(tmp_path, 0o666 & ~umask)
        os.replace(tmp_path, output_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
    return class_counts, hard_negative_count


def _validate_parameters(
    *,
    val_ratio: float,
    seed: int,
    curated_only: bool,
) -> None:
    if isinstance(val_ratio, bool) or not isinstance(val_ratio, (int, float)):
        raise DatasetExportError(
            "val_ratio must be a finite number strictly between 0.0 and 1.0."
        )
    try:
        is_finite = math.isfinite(val_ratio)
    except OverflowError:
        is_finite = False
    if not is_finite or not (0.0 < val_ratio < 1.0):
        raise DatasetExportError(
            "val_ratio must be a finite number strictly between 0.0 and 1.0."
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise DatasetExportError("seed must be an integer.")
    if not isinstance(curated_only, bool):
        raise DatasetExportError("curated_only must be a boolean.")


def _validate_and_resolve_output_path(output_path: Path) -> tuple[Path, bool]:
    if not str(output_path).strip():
        raise DatasetExportError("Output path must not be blank.")
    expanded = output_path.expanduser()
    if os.path.islink(expanded):
        raise DatasetExportError(
            f"Output path must not be a symlink: {redact_path_text(str(expanded))}"
        )
    resolved = (
        expanded.resolve()
        if expanded.name in ("", ".", "..")
        else expanded.parent.resolve() / expanded.name
    )
    if resolved.parent == resolved:
        raise DatasetExportError("Output path cannot be the filesystem root.")
    archive_mode = is_archive_path(resolved)
    if os.path.lexists(resolved):
        if archive_mode:
            if resolved.is_dir():
                raise DatasetExportError(
                    f"Archive output path is an existing directory: "
                    f"{redact_path_text(str(resolved))}"
                )
        else:
            if not resolved.is_dir():
                raise DatasetExportError(
                    f"Directory output path already exists as a file: "
                    f"{redact_path_text(str(resolved))}"
                )
            if any(resolved.iterdir()):
                raise DatasetExportError(
                    f"Output directory must be empty or not yet exist: "
                    f"{redact_path_text(str(resolved))}"
                )
    return resolved, archive_mode


def export_dataset(
    config: AppConfig,
    output_path: Path,
    *,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
    curated_only: bool = False,
) -> DatasetExportReport:
    """Export harvested Training Samples as an Ultralytics YOLO directory or .tar.gz archive."""
    _validate_parameters(val_ratio=val_ratio, seed=seed, curated_only=curated_only)
    resolved_output, archive_mode = _validate_and_resolve_output_path(output_path)

    samples_dir = config.training_samples.directory
    if not os.path.lexists(samples_dir):
        raise DatasetExportError(
            f"Training Sample directory not found: {redact_path_text(str(samples_dir))}"
        )
    if os.path.islink(samples_dir):
        raise DatasetExportError(
            f"Training Sample path must not be a symlink: {redact_path_text(str(samples_dir))}"
        )
    if not samples_dir.is_dir():
        raise DatasetExportError(
            f"Training Sample path is not a directory: {redact_path_text(str(samples_dir))}"
        )

    store = TrainingSampleStore(config.training_samples, config.detector, _UnusedClock())
    try:
        records = store.list_all_samples()
    except (InvalidSampleIdError, OSError, ValueError) as exc:
        raise DatasetExportError(
            f"Failed to scan Training Samples: {redact_path_text(str(exc))}"
        ) from None

    if curated_only:
        records = [rec for rec in records if rec.status in _CURATED_STATUSES]
        if not records:
            raise DatasetExportError(
                "No curated Training Samples found to export "
                "(expected confirmed or false_positive)."
            )
    elif not records:
        raise DatasetExportError("No Training Samples found to export.")

    records_by_id = {record.sample_id: record for record in records}
    train_ids, val_ids = _split_sample_ids(
        list(records_by_id),
        val_ratio=val_ratio,
        seed=seed,
    )

    configured_classes: dict[int, str] = {
        **config.detector.bird_class_ids,
        **config.detector.veto_class_ids,
    }
    plan = _ExportPlan(
        store=store,
        records_by_id=records_by_id,
        train_ids=train_ids,
        val_ids=val_ids,
        configured_class_ids=tuple(sorted(configured_classes)),
        data_yaml_bytes=_build_data_yaml_bytes(configured_classes),
    )

    if archive_mode:
        class_counts, hard_negative_count = _write_archive_dataset_streaming(resolved_output, plan)
    else:
        class_counts, hard_negative_count = _write_directory_dataset_streaming(
            resolved_output, plan
        )

    curated_count = sum(1 for rec in records_by_id.values() if rec.status in _CURATED_STATUSES)
    missing_veto_classes = tuple(
        (class_id, config.detector.veto_class_ids[class_id])
        for class_id in sorted(config.detector.veto_class_ids)
        if class_counts.get(class_id, 0) == 0
    )
    return DatasetExportReport(
        output_path=resolved_output,
        archive_mode=archive_mode,
        total_samples=len(records_by_id),
        train_count=len(train_ids),
        val_count=len(val_ids),
        curated_count=curated_count,
        hard_negative_count=hard_negative_count,
        bird_class_ids=MappingProxyType(dict(config.detector.bird_class_ids)),
        veto_class_ids=MappingProxyType(dict(config.detector.veto_class_ids)),
        class_counts=MappingProxyType(class_counts),
        missing_veto_classes=missing_veto_classes,
    )
