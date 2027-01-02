"""CPU-only ONNX model validator, latency benchmarker, and Safety Veto Recall Gate."""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import cv2
import numpy as np

from anti_bird.adapters.local_media_source import SUPPORTED_IMAGE_EXTENSIONS
from anti_bird.adapters.onnx_detector import OnnxContractInfo, OnnxYoloDetector
from anti_bird.config import AppConfig
from anti_bird.domain import BoundingBox, Detection, Frame
from anti_bird.secrets import redact_urls_in_text

DEFAULT_MIN_VETO_RECALL = 0.90
DEFAULT_WARMUP_RUNS = 3
DEFAULT_BENCHMARK_RUNS = 10
DEFAULT_IOU_THRESHOLD = 0.5
_DUMMY_TIMESTAMP = datetime(2026, 1, 1, tzinfo=UTC)
_NON_NEG_INT_PATTERN = re.compile(r"[0-9]+")
# Guards large-N YOLO exports (e.g., 160/320/640 -> 525/2100/8400 anchors) with too few
# features from silently flipping layout in either direction, while keeping small transposed
# COCO-sized fixtures like (1, 5, 84) valid.
_MAX_AMBIGUOUS_SMALL_FEATURE_AXIS = 256
_COLLAPSED_SCHEME_URL_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]+):/(?!/)[^\s]+")

YoloLayout = Literal["images/val + labels/val", "images + labels", "flat"]
_YOLO_LAYOUT_CANDIDATES: tuple[tuple[YoloLayout, Path, Path], ...] = (
    ("images/val + labels/val", Path("images/val"), Path("labels/val")),
    ("images + labels", Path("images"), Path("labels")),
)

ClassRole = Literal["bird", "veto"]


def redact_path_text(text: str) -> str:
    """Redact credentialed URLs, including single-slash forms collapsed by pathlib.Path."""

    def _expand_and_redact(match: re.Match[str]) -> str:
        original = match.group(0)
        if not any(ch in original for ch in "@?;#"):
            return original
        scheme_end = match.end(1) - match.start(0)
        expanded = f"{original[:scheme_end]}://{original[scheme_end + 2:]}"
        redacted = redact_urls_in_text(expanded)
        return redacted if redacted != expanded else original

    return redact_urls_in_text(_COLLAPSED_SCHEME_URL_RE.sub(_expand_and_redact, text))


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
    role: ClassRole
    is_gated: bool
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
    layout: YoloLayout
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
    bird_class_ids: Mapping[int, str]
    veto_class_ids: Mapping[int, str]
    latency: LatencyStats
    evaluation: DatasetEvaluation | None = None

    @property
    def passed(self) -> bool:
        """Return True when the model satisfied all enforced validation checks."""
        return self.evaluation is None or not self.evaluation.veto_failures


@dataclass
class _ClassCounts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    gt_count: int = 0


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
        raise ModelValidationError("min_veto_recall must be a finite number in [0.0, 1.0].")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ModelValidationError("warmup must be a non-negative integer.")
    if (
        isinstance(benchmark_runs, bool)
        or not isinstance(benchmark_runs, int)
        or benchmark_runs < 1
    ):
        raise ModelValidationError("benchmark_runs must be a positive integer.")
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


def _check_class_count_layout_ambiguity(
    contract: OnnxContractInfo,
    configured_class_ids: Mapping[int, str],
) -> None:
    """Reject large-N models whose small feature axis likely flipped layout instead of failing."""
    if len(contract.output_shape) != 3:
        return
    min_features = max(configured_class_ids) + 5
    if contract.output_layout == "transposed":
        feature_dim, anchor_dim = contract.output_shape[1], contract.output_shape[2]
        suspected_layout = "canonical (1, 4+C, N)"
    else:
        feature_dim, anchor_dim = contract.output_shape[2], contract.output_shape[1]
        suspected_layout = "transposed (1, N, 4+C)"

    if feature_dim < min_features and anchor_dim > _MAX_AMBIGUOUS_SMALL_FEATURE_AXIS:
        if feature_dim < 4:
            detail = (
                f"with only {feature_dim} feature(s) (requires at least {min_features}, "
                "including 4 box coordinates)."
            )
        else:
            num_classes = feature_dim - 4
            detail = (
                f"with only {num_classes} class(es), which is out of range for configured "
                f"class IDs (requires at least {min_features} features)."
            )
        raise ModelValidationError(
            f"ONNX model output shape {contract.output_shape} appears to be {suspected_layout} "
            f"{detail}"
        )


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


def _resolve_yolo_dirs(val_dir: Path) -> tuple[YoloLayout, Path, Path]:
    if not os.path.lexists(val_dir):
        raise ModelValidationError(f"Validation directory not found: {val_dir}")
    if not val_dir.is_dir():
        raise ModelValidationError(f"Validation path is not a directory: {val_dir}")

    for layout, images_rel, labels_rel in _YOLO_LAYOUT_CANDIDATES:
        images_dir = val_dir / images_rel
        labels_dir = val_dir / labels_rel
        if os.path.lexists(images_dir):
            if not images_dir.is_dir():
                raise ModelValidationError(
                    f"Expected {images_rel.as_posix()} to be a directory: {images_dir}"
                )
            if not os.path.lexists(labels_dir) or not labels_dir.is_dir():
                raise ModelValidationError(
                    f"Expected matching {labels_rel.as_posix()} directory alongside "
                    f"{images_rel.as_posix()}: {labels_dir}"
                )
            return layout, images_dir, labels_dir
        if os.path.lexists(labels_dir):
            raise ModelValidationError(
                f"Expected matching {images_rel.as_posix()} directory alongside "
                f"{labels_rel.as_posix()}: {images_dir}"
            )

    return "flat", val_dir, val_dir


def _discover_validation_pairs(val_dir: Path) -> tuple[YoloLayout, list[tuple[Path, Path]]]:
    layout, images_dir, labels_dir = _resolve_yolo_dirs(val_dir)
    image_paths: list[Path] = []
    for entry in sorted(images_dir.iterdir(), key=lambda path: path.name):
        if entry.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            continue
        if entry.is_symlink() and not entry.exists():
            raise ModelValidationError(f"Broken symlink for validation image: {entry}")
        if entry.is_file():
            image_paths.append(entry)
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
    class_id_to_label: Mapping[int, str],
) -> dict[str, list[BoundingBox]]:
    if not os.path.lexists(label_path):
        return {}
    if label_path.is_symlink() and not label_path.exists():
        raise ModelValidationError(f"Broken symlink for YOLO label file: {label_path}")
    if not label_path.is_file():
        raise ModelValidationError(f"Label path is not a file: {label_path}")
    try:
        content = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ModelValidationError(
            f"Unable to read YOLO label file {label_path} ({type(exc).__name__})."
        ) from None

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
        except ValueError:
            raise ModelValidationError(
                f"Malformed YOLO label in {label_path}:{line_no} "
                "(coordinates must be finite numbers)."
            ) from None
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
    class_id_to_label: Mapping[int, str],
    val_dir: Path,
    *,
    iou_threshold: float,
    min_veto_recall: float,
) -> DatasetEvaluation:
    resolved_val_dir = val_dir.expanduser()
    layout, pairs = _discover_validation_pairs(resolved_val_dir)

    label_to_ids: dict[str, list[int]] = {}
    for class_id, label in sorted(class_id_to_label.items()):
        label_to_ids.setdefault(label, []).append(class_id)
    veto_class_labels = set(config.detector.veto_class_ids.values())
    # Gate configured veto_labels intersecting veto_class_ids even if safety_veto.enabled is false
    # so validation stays fail-safe before deploying a candidate model.
    gated_veto_labels = set(config.safety_veto.veto_labels) & veto_class_labels

    counts: dict[str, _ClassCounts] = {label: _ClassCounts() for label in label_to_ids}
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
            entry.tp += tp
            entry.fp += fp
            entry.fn += fn
            entry.gt_count += len(gt_boxes)

    metrics: list[ClassMetrics] = []
    veto_failures: list[VetoRecallFailure] = []
    for label, class_ids in label_to_ids.items():
        entry = counts[label]
        precision = entry.tp / (entry.tp + entry.fp) if (entry.tp + entry.fp) > 0 else 0.0
        recall = entry.tp / entry.gt_count if entry.gt_count > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        role: ClassRole = "veto" if label in veto_class_labels else "bird"
        is_gated = label in gated_veto_labels
        metrics.append(
            ClassMetrics(
                label=label,
                class_ids=tuple(class_ids),
                role=role,
                is_gated=is_gated,
                tp=entry.tp,
                fp=entry.fp,
                fn=entry.fn,
                gt_count=entry.gt_count,
                precision=precision,
                recall=recall,
                f1=f1,
            )
        )
        if is_gated and entry.gt_count >= 1 and recall < min_veto_recall:
            veto_failures.append(
                VetoRecallFailure(
                    label=label,
                    recall=recall,
                    threshold=min_veto_recall,
                    tp=entry.tp,
                    fn=entry.fn,
                    gt_count=entry.gt_count,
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
    try:
        validated_config = config.with_model_path(resolved_model_path)
    except ValueError as exc:
        raise ModelValidationError(redact_path_text(str(exc))) from None

    detector_config = validated_config.detector
    configured_class_ids: dict[int, str] = {
        **detector_config.bird_class_ids,
        **detector_config.veto_class_ids,
    }
    dummy_frame = _make_dummy_frame(detector_config.input_size)

    try:
        detector = OnnxYoloDetector(detector_config)
        contract = detector.probe_contract(dummy_frame)
    except (OSError, ValueError) as exc:
        raise ModelValidationError(redact_path_text(str(exc))) from None

    _check_class_count_layout_ambiguity(contract, configured_class_ids)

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
                validated_config,
                configured_class_ids,
                val_dir,
                iou_threshold=iou_threshold,
                min_veto_recall=min_veto_recall,
            )
            if val_dir is not None
            else None
        )
    except ModelValidationError as exc:
        redacted = redact_path_text(str(exc))
        if redacted != str(exc):
            raise ModelValidationError(redacted) from None
        raise
    except (OSError, ValueError) as exc:
        raise ModelValidationError(redact_path_text(str(exc))) from None

    return ModelValidationReport(
        model_path=resolved_model_path,
        contract=contract,
        bird_class_ids=MappingProxyType(dict(detector_config.bird_class_ids)),
        veto_class_ids=MappingProxyType(dict(detector_config.veto_class_ids)),
        latency=latency,
        evaluation=evaluation,
    )
