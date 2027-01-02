"""CPU-only ONNX model validator and latency benchmarker (ADR-0001)."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from anti_bird.adapters.onnx_detector import OnnxContractInfo, OnnxYoloDetector
from anti_bird.config import AppConfig
from anti_bird.domain import BoundingBox, Detection, Frame
from anti_bird.secrets import redact_urls_in_text

DEFAULT_MIN_VETO_RECALL = 0.90
DEFAULT_WARMUP_RUNS = 3
DEFAULT_BENCHMARK_RUNS = 10
DEFAULT_IOU_THRESHOLD = 0.5
_CPU_PROVIDER = "CPUExecutionProvider"
_DUMMY_TIMESTAMP = datetime(2026, 1, 1, tzinfo=UTC)
_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})
_NON_NEG_INT_PATTERN = re.compile(r"[0-9]+")


class ModelValidationError(ValueError):
    """Raised when a candidate ONNX model or validation dataset fails checks."""


@dataclass(frozen=True)
class LatencyStats:
    """Summary of warm-up-excluded CPU inference latency in milliseconds."""

    warmup_runs: int
    benchmark_runs: int
    p50_ms: float
    p95_ms: float


@dataclass(frozen=True)
class ClassMetrics:
    """Per-class detection metrics at the configured IoU threshold."""

    label: str
    class_ids: tuple[int, ...]
    is_veto: bool
    tp: int
    fp: int
    fn: int
    gt_count: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class VetoRecallFailure:
    """Safety Veto class whose measured validation recall fell below the gate threshold."""

    label: str
    recall: float
    threshold: float
    tp: int
    fn: int
    gt_count: int


@dataclass(frozen=True)
class DatasetEvaluation:
    """Aggregated evaluation results across a labeled YOLO validation set."""

    val_dir: Path
    layout: str
    images_evaluated: int
    iou_threshold: float
    min_veto_recall: float
    class_metrics: tuple[ClassMetrics, ...]
    veto_failures: tuple[VetoRecallFailure, ...]


@dataclass(frozen=True)
class ModelValidationReport:
    """Result of validating a candidate ONNX model against the runtime contract."""

    model_path: Path
    contract: OnnxContractInfo
    bird_class_ids: dict[int, str]
    veto_class_ids: dict[int, str]
    latency: LatencyStats
    evaluation: DatasetEvaluation | None = None

    @property
    def passed(self) -> bool:
        """Return True when the model satisfied all enforced validation checks."""
        return self.evaluation is None or not self.evaluation.veto_failures


def _validate_parameters(
    *,
    min_veto_recall: float,
    warmup: int,
    benchmark_runs: int,
    iou_threshold: float,
) -> None:
    if (
        isinstance(min_veto_recall, bool)
        or not isinstance(min_veto_recall, (int, float))
        or not math.isfinite(min_veto_recall)
        or not (0.0 <= min_veto_recall <= 1.0)
    ):
        raise ModelValidationError("--min-veto-recall must be a finite number in [0.0, 1.0].")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ModelValidationError("--warmup must be a non-negative integer.")
    if (
        isinstance(benchmark_runs, bool)
        or not isinstance(benchmark_runs, int)
        or benchmark_runs < 1
    ):
        raise ModelValidationError("--benchmark-runs must be a positive integer.")
    if (
        isinstance(iou_threshold, bool)
        or not isinstance(iou_threshold, (int, float))
        or not math.isfinite(iou_threshold)
        or not (0.0 < iou_threshold <= 1.0)
    ):
        raise ModelValidationError("iou_threshold must be a finite number in (0.0, 1.0].")


def _make_dummy_frame(input_size: int) -> Frame:
    image = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    return Frame(image=image, timestamp=_DUMMY_TIMESTAMP, monotonic_time=0.0, sequence=0)


def _benchmark_latency(
    detector: OnnxYoloDetector,
    frame: Frame,
    *,
    warmup: int,
    benchmark_runs: int,
) -> LatencyStats:
    for _ in range(warmup):
        detector.detect(frame)

    samples_ms: list[float] = []
    for _ in range(benchmark_runs):
        start = time.perf_counter()
        detector.detect(frame)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        samples_ms.append(elapsed_ms)

    p50_ms, p95_ms = (float(value) for value in np.percentile(samples_ms, [50, 95]))
    return LatencyStats(
        warmup_runs=warmup,
        benchmark_runs=benchmark_runs,
        p50_ms=p50_ms,
        p95_ms=p95_ms,
    )


def _resolve_yolo_dirs(val_dir: Path) -> tuple[str, Path, Path]:
    if not val_dir.exists():
        raise ModelValidationError(f"Validation directory not found: {val_dir}")
    if not val_dir.is_dir():
        raise ModelValidationError(f"Validation path is not a directory: {val_dir}")

    images_val = val_dir / "images" / "val"
    labels_val = val_dir / "labels" / "val"
    if images_val.exists():
        if not images_val.is_dir():
            raise ModelValidationError(f"Expected images/val to be a directory: {images_val}")
        if not labels_val.is_dir():
            raise ModelValidationError(
                f"Expected matching labels/val directory alongside images/val: {labels_val}"
            )
        return "images/val + labels/val", images_val, labels_val

    images_dir = val_dir / "images"
    labels_dir = val_dir / "labels"
    if images_dir.exists():
        if not images_dir.is_dir():
            raise ModelValidationError(f"Expected images/ to be a directory: {images_dir}")
        if not labels_dir.is_dir():
            raise ModelValidationError(
                f"Expected matching labels/ directory alongside images/: {labels_dir}"
            )
        return "images + labels", images_dir, labels_dir

    return "flat", val_dir, val_dir


def _discover_validation_pairs(val_dir: Path) -> tuple[str, list[tuple[Path, Path]]]:
    layout, images_dir, labels_dir = _resolve_yolo_dirs(val_dir)
    image_paths = sorted(
        (
            entry
            for entry in images_dir.iterdir()
            if entry.is_file() and entry.suffix.lower() in _IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name,
    )
    if not image_paths:
        raise ModelValidationError(f"No validation images found in {images_dir}.")

    seen_stems: dict[str, Path] = {}
    pairs: list[tuple[Path, Path]] = []
    for image_path in image_paths:
        if image_path.stem in seen_stems:
            first = seen_stems[image_path.stem].name
            raise ModelValidationError(
                f"Duplicate image stem '{image_path.stem}' in {images_dir} "
                f"({first} and {image_path.name})."
            )
        seen_stems[image_path.stem] = image_path
        pairs.append((image_path, labels_dir / f"{image_path.stem}.txt"))
    return layout, pairs


def _parse_yolo_labels(
    label_path: Path,
    width: int,
    height: int,
    class_id_to_label: dict[int, str],
) -> dict[str, list[BoundingBox]]:
    if not label_path.exists():
        return {}
    if not label_path.is_file():
        raise ModelValidationError(f"Label path is not a file: {label_path}")
    try:
        content = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ModelValidationError(
            f"Unable to read YOLO label file {label_path} ({type(exc).__name__})."
        ) from exc

    boxes_by_label: dict[str, list[BoundingBox]] = {}
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            raise ModelValidationError(
                f"Malformed YOLO label in {label_path}:{line_no} (expected 5 fields)."
            )
        raw_class_id = parts[0]
        if not _NON_NEG_INT_PATTERN.fullmatch(raw_class_id):
            raise ModelValidationError(
                f"Malformed YOLO label in {label_path}:{line_no} "
                "(class_id must be a non-negative integer)."
            )
        class_id = int(raw_class_id)
        try:
            cx, cy, box_w, box_h = (float(token) for token in parts[1:])
        except ValueError as exc:
            raise ModelValidationError(
                f"Malformed YOLO label in {label_path}:{line_no} "
                "(coordinates must be finite numbers)."
            ) from exc
        if not all(math.isfinite(val) for val in (cx, cy, box_w, box_h)):
            raise ModelValidationError(
                f"Malformed YOLO label in {label_path}:{line_no} "
                "(coordinates must be finite numbers)."
            )
        if not (
            0.0 <= cx <= 1.0
            and 0.0 <= cy <= 1.0
            and 0.0 < box_w <= 1.0
            and 0.0 < box_h <= 1.0
        ):
            raise ModelValidationError(
                f"Malformed YOLO label in {label_path}:{line_no} "
                "(normalized cx/cy must be in [0, 1] and w/h in (0, 1])."
            )

        x1 = max(0.0, min(float(width), (cx - box_w / 2.0) * width))
        y1 = max(0.0, min(float(height), (cy - box_h / 2.0) * height))
        x2 = max(0.0, min(float(width), (cx + box_w / 2.0) * width))
        y2 = max(0.0, min(float(height), (cy + box_h / 2.0) * height))
        if x2 <= x1 or y2 <= y1:
            raise ModelValidationError(
                f"Malformed YOLO label in {label_path}:{line_no} "
                "(clamped bounding box has zero area)."
            )

        label = class_id_to_label.get(class_id)
        if label is not None:
            boxes_by_label.setdefault(label, []).append(BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2))
    return boxes_by_label


def _box_iou(a: BoundingBox, b: BoundingBox) -> float:
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    area_a = (a.x2 - a.x1) * (a.y2 - a.y1)
    area_b = (b.x2 - b.x1) * (b.y2 - b.y1)
    union = area_a + area_b - intersection
    if union <= 0.0:
        return 0.0
    return intersection / union


def _match_image_class(
    preds: Sequence[Detection],
    gt_boxes: Sequence[BoundingBox],
    iou_threshold: float,
) -> tuple[int, int, int]:
    ordered = sorted(
        preds,
        key=lambda det: (-det.confidence, det.box.x1, det.box.y1, det.box.x2, det.box.y2),
    )
    matched_gt: set[int] = set()
    tp = 0
    fp = 0
    for pred in ordered:
        best_idx: int | None = None
        best_iou = -1.0
        for idx, gt_box in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iou = _box_iou(pred.box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx is not None and best_iou >= iou_threshold:
            matched_gt.add(best_idx)
            tp += 1
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def _evaluate_dataset(
    detector: OnnxYoloDetector,
    config: AppConfig,
    val_dir: Path,
    *,
    iou_threshold: float,
    min_veto_recall: float,
) -> DatasetEvaluation:
    resolved_val_dir = val_dir.expanduser()
    layout, pairs = _discover_validation_pairs(resolved_val_dir)

    class_id_to_label: dict[int, str] = {
        **config.detector.bird_class_ids,
        **config.detector.veto_class_ids,
    }
    label_to_ids: dict[str, list[int]] = {}
    for class_id, label in sorted(class_id_to_label.items()):
        label_to_ids.setdefault(label, []).append(class_id)
    veto_labels = set(config.safety_veto.veto_labels) & set(config.detector.veto_class_ids.values())

    counts: dict[str, list[int]] = {label: [0, 0, 0, 0] for label in label_to_ids}
    for index, (image_path, label_path) in enumerate(pairs):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0 or image.dtype != np.uint8:
            raise ModelValidationError(f"Unable to read validation image: {image_path}")
        height, width = int(image.shape[0]), int(image.shape[1])
        gt_by_label = _parse_yolo_labels(label_path, width, height, class_id_to_label)
        frame = Frame(
            image=np.asarray(image, dtype=np.uint8),
            timestamp=_DUMMY_TIMESTAMP,
            monotonic_time=float(index),
            sequence=index,
        )
        detections = detector.detect(frame)
        preds_by_label: dict[str, list[Detection]] = {}
        for det in detections:
            preds_by_label.setdefault(det.label, []).append(det)

        for label in label_to_ids:
            gt_boxes = gt_by_label.get(label, [])
            preds = preds_by_label.get(label, [])
            tp, fp, fn = _match_image_class(preds, gt_boxes, iou_threshold)
            entry = counts[label]
            entry[0] += tp
            entry[1] += fp
            entry[2] += fn
            entry[3] += len(gt_boxes)

    metrics: list[ClassMetrics] = []
    veto_failures: list[VetoRecallFailure] = []
    for label, class_ids in label_to_ids.items():
        tp, fp, fn, gt_count = counts[label]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / gt_count if gt_count > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        is_veto = label in veto_labels
        metrics.append(
            ClassMetrics(
                label=label,
                class_ids=tuple(class_ids),
                is_veto=is_veto,
                tp=tp,
                fp=fp,
                fn=fn,
                gt_count=gt_count,
                precision=precision,
                recall=recall,
                f1=f1,
            )
        )
        if is_veto and gt_count >= 1 and recall < min_veto_recall:
            veto_failures.append(
                VetoRecallFailure(
                    label=label,
                    recall=recall,
                    threshold=min_veto_recall,
                    tp=tp,
                    fn=fn,
                    gt_count=gt_count,
                )
            )

    return DatasetEvaluation(
        val_dir=resolved_val_dir,
        layout=layout,
        images_evaluated=len(pairs),
        iou_threshold=iou_threshold,
        min_veto_recall=min_veto_recall,
        class_metrics=tuple(metrics),
        veto_failures=tuple(veto_failures),
    )


def validate_model(
    config: AppConfig,
    model_path: Path,
    *,
    val_dir: Path | None = None,
    min_veto_recall: float = DEFAULT_MIN_VETO_RECALL,
    warmup: int = DEFAULT_WARMUP_RUNS,
    benchmark_runs: int = DEFAULT_BENCHMARK_RUNS,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
) -> ModelValidationReport:
    """Validate a candidate ONNX model on CPUExecutionProvider and benchmark latency."""
    _validate_parameters(
        min_veto_recall=min_veto_recall,
        warmup=warmup,
        benchmark_runs=benchmark_runs,
        iou_threshold=iou_threshold,
    )
    resolved_model_path = model_path.expanduser()
    detector_config = config.detector.model_copy(update={"model_path": resolved_model_path})
    dummy_frame = _make_dummy_frame(detector_config.input_size)

    try:
        detector = OnnxYoloDetector(detector_config)
        contract = detector.probe_contract(dummy_frame)
    except (OSError, ValueError) as exc:
        raise ModelValidationError(redact_urls_in_text(str(exc))) from exc

    if contract.providers != (_CPU_PROVIDER,):
        providers_str = ", ".join(contract.providers) or "none"
        raise ModelValidationError(
            f"ONNX model validation must run strictly on {_CPU_PROVIDER}, got: {providers_str}."
        )

    try:
        latency = _benchmark_latency(
            detector,
            dummy_frame,
            warmup=warmup,
            benchmark_runs=benchmark_runs,
        )
        evaluation = (
            _evaluate_dataset(
                detector,
                config,
                val_dir,
                iou_threshold=iou_threshold,
                min_veto_recall=min_veto_recall,
            )
            if val_dir is not None
            else None
        )
    except ModelValidationError as exc:
        raise ModelValidationError(redact_urls_in_text(str(exc))) from exc
    except (OSError, ValueError) as exc:
        raise ModelValidationError(redact_urls_in_text(str(exc))) from exc

    return ModelValidationReport(
        model_path=resolved_model_path,
        contract=contract,
        bird_class_ids=dict(detector_config.bird_class_ids),
        veto_class_ids=dict(detector_config.veto_class_ids),
        latency=latency,
        evaluation=evaluation,
    )
