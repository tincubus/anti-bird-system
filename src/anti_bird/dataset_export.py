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
_LIST_PAGE_SIZE = 200
_NON_NEG_INT_PATTERN = re.compile(r"[0-9]+")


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
    class_counts: Mapping[int, int]
    missing_veto_classes: tuple[tuple[int, str], ...]


class _StaticClock:
    def now(self) -> datetime:
        return datetime.now(tz=UTC)

    def monotonic(self) -> float:
        return 0.0


def _collect_all_samples(store: TrainingSampleStore) -> list[TrainingSampleRecord]:
    records_by_id: dict[str, TrainingSampleRecord] = {}
    offset = 0
    while True:
        page, total = store.list_samples(offset=offset, limit=_LIST_PAGE_SIZE)
        if not page:
            break
        for record in page:
            records_by_id[record.sample_id] = record
        offset += len(page)
        if offset >= total:
            break
    return [records_by_id[sid] for sid in sorted(records_by_id)]


def _split_sample_ids(
    sample_ids: list[str],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    ordered = sorted(sample_ids)
    random.Random(seed).shuffle(ordered)
    n = len(ordered)
    val_count = 0 if n == 1 else max(1, min(n - 1, round(n * val_ratio)))
    val_ids = sorted(ordered[:val_count])
    train_ids = sorted(ordered[val_count:])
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
        class_id = int(parts[0])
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
        if class_id in class_counts:
            class_counts[class_id] += 1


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


def _write_directory_dataset(
    output_path: Path,
    train_items: list[tuple[str, bytes, bytes]],
    val_items: list[tuple[str, bytes, bytes]],
    data_yaml_bytes: bytes,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(dir=output_path.parent, prefix=".tmp_export_"))
    try:
        for split_name, items in (("train", train_items), ("val", val_items)):
            images_dir = staging_dir / "images" / split_name
            labels_dir = staging_dir / "labels" / split_name
            images_dir.mkdir(parents=True, exist_ok=True)
            labels_dir.mkdir(parents=True, exist_ok=True)
            for sample_id, image_bytes, label_bytes in items:
                (images_dir / f"{sample_id}.jpg").write_bytes(image_bytes)
                (labels_dir / f"{sample_id}.txt").write_bytes(label_bytes)
        (staging_dir / "data.yaml").write_bytes(data_yaml_bytes)
        os.replace(staging_dir, output_path)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def _is_archive_path(path: Path) -> bool:
    lower_name = path.name.lower()
    return any(lower_name.endswith(suffix) for suffix in _ARCHIVE_SUFFIXES)


def _make_tar_info(arcname: str, *, is_dir: bool, size: int = 0) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=arcname)
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = _DETERMINISTIC_MTIME
    if is_dir:
        info.type = tarfile.DIRTYPE
        info.mode = 0o755
        info.size = 0
    else:
        info.type = tarfile.REGTYPE
        info.mode = 0o644
        info.size = size
    return info


def _write_archive_dataset(
    output_path: Path,
    train_items: list[tuple[str, bytes, bytes]],
    val_items: list[tuple[str, bytes, bytes]],
    data_yaml_bytes: bytes,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    entries: dict[str, bytes | None] = {
        "data.yaml": data_yaml_bytes,
        "images": None,
        "images/train": None,
        "images/val": None,
        "labels": None,
        "labels/train": None,
        "labels/val": None,
    }
    for split_name, items in (("train", train_items), ("val", val_items)):
        for sample_id, image_bytes, label_bytes in items:
            entries[f"images/{split_name}/{sample_id}.jpg"] = image_bytes
            entries[f"labels/{split_name}/{sample_id}.txt"] = label_bytes

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=".tmp_export_",
            suffix=".tar.gz",
            delete=False,
        ) as raw_file:
            tmp_path = Path(raw_file.name)
            with (
                gzip.GzipFile(
                    filename="",
                    mode="wb",
                    fileobj=raw_file,
                    mtime=_DETERMINISTIC_MTIME,
                ) as gz_file,
                tarfile.open(fileobj=gz_file, mode="w") as tf,
            ):
                for arcname in sorted(entries):
                    payload = entries[arcname]
                    if payload is None:
                        tf.addfile(_make_tar_info(arcname, is_dir=True))
                    else:
                        tf.addfile(
                            _make_tar_info(arcname, is_dir=False, size=len(payload)),
                            io.BytesIO(payload),
                        )
        os.replace(tmp_path, output_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _validate_parameters(
    *,
    val_ratio: float,
    seed: int,
    curated_only: bool,
) -> None:
    if (
        isinstance(val_ratio, bool)
        or not isinstance(val_ratio, (int, float))
        or not math.isfinite(val_ratio)
        or not (0.0 < val_ratio < 1.0)
    ):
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
    if expanded.name == "" and expanded.parent == expanded:
        raise DatasetExportError("Output path cannot be the filesystem root.")
    resolved = (
        expanded.resolve()
        if expanded.name in ("", ".", "..")
        else expanded.parent.resolve() / expanded.name
    )
    archive_mode = _is_archive_path(resolved)
    if os.path.lexists(resolved):
        if os.path.islink(resolved):
            raise DatasetExportError(
                f"Output path must not be a symlink: {redact_path_text(str(resolved))}"
            )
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
    if not samples_dir.is_dir():
        raise DatasetExportError(
            f"Training Sample path is not a directory: {redact_path_text(str(samples_dir))}"
        )

    store = TrainingSampleStore(config.training_samples, config.detector, _StaticClock())
    records = _collect_all_samples(store)
    if curated_only:
        records = [
            rec
            for rec in records
            if rec.status in (CurationStatus.CONFIRMED, CurationStatus.FALSE_POSITIVE)
        ]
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
    class_counts: dict[int, int] = {class_id: 0 for class_id in sorted(configured_classes)}

    train_items: list[tuple[str, bytes, bytes]] = []
    val_items: list[tuple[str, bytes, bytes]] = []
    for target_list, split_ids in ((train_items, train_ids), (val_items, val_ids)):
        for sample_id in split_ids:
            try:
                safe_id = validate_sample_id(sample_id)
                image_bytes, label_bytes = store.read_sample_files(safe_id)
            except (InvalidSampleIdError, OSError, ValueError) as exc:
                raise DatasetExportError(
                    f"Failed to read Training Sample {sample_id!r}: {redact_path_text(str(exc))}"
                ) from None
            _count_label_instances(label_bytes, safe_id, class_counts)
            target_list.append((safe_id, image_bytes, label_bytes))

    data_yaml_bytes = _build_data_yaml_bytes(configured_classes)
    if archive_mode:
        _write_archive_dataset(resolved_output, train_items, val_items, data_yaml_bytes)
    else:
        _write_directory_dataset(resolved_output, train_items, val_items, data_yaml_bytes)

    curated_count = sum(
        1
        for rec in records_by_id.values()
        if rec.status in (CurationStatus.CONFIRMED, CurationStatus.FALSE_POSITIVE)
    )
    hard_negative_count = sum(
        1 for rec in records_by_id.values() if rec.status is CurationStatus.FALSE_POSITIVE
    )
    missing_veto_classes = tuple(
        (class_id, config.detector.veto_class_ids[class_id])
        for class_id in sorted(config.detector.veto_class_ids)
        if class_counts.get(class_id, 0) == 0
    )
    return DatasetExportReport(
        output_path=resolved_output,
        archive_mode=archive_mode,
        total_samples=len(records_by_id),
        train_count=len(train_items),
        val_count=len(val_items),
        curated_count=curated_count,
        hard_negative_count=hard_negative_count,
        class_counts=MappingProxyType(class_counts),
        missing_veto_classes=missing_veto_classes,
    )
