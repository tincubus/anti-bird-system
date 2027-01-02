"""CPU-only ONNX Runtime YOLO ObjectDetector adapter (ADR-0001)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray

from anti_bird.config import DetectorConfig
from anti_bird.domain import BoundingBox, Detection, Frame

_LETTERBOX_FILL_VALUE = 114
CPU_PROVIDER = "CPUExecutionProvider"

OutputLayout = Literal["canonical", "transposed"]


@dataclass(frozen=True)
class OnnxContractInfo:
    """Validated CPU ONNX model input/output contract metadata."""

    providers: tuple[str, ...]
    input_type: str
    input_shape: tuple[int | str | None, ...]
    output_type: str
    output_shape: tuple[int, ...]
    output_layout: OutputLayout


@dataclass(frozen=True)
class _LetterboxMeta:
    scale_x: float
    scale_y: float
    pad_left: int
    pad_top: int
    orig_width: int
    orig_height: int


def _to_rgb(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Frame image must not be empty.")
    if image.dtype != np.uint8:
        raise ValueError("Frame image must have dtype uint8.")
    if image.ndim == 2:
        return np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), dtype=np.uint8)
    if image.ndim == 3:
        channels = image.shape[2]
        if channels == 1:
            return np.asarray(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB), dtype=np.uint8)
        if channels == 3:
            return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dtype=np.uint8)
        if channels == 4:
            return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGB), dtype=np.uint8)
    raise ValueError("Frame image must have 2D grayscale or 3D 1/3/4-channel shape.")


def _letterbox(
    image: NDArray[np.uint8],
    input_size: int,
) -> tuple[NDArray[np.float32], _LetterboxMeta]:
    rgb = _to_rgb(image)
    orig_h, orig_w = rgb.shape[:2]
    scale = min(input_size / orig_w, input_size / orig_h)
    new_w = max(1, min(input_size, round(orig_w * scale)))
    new_h = max(1, min(input_size, round(orig_h * scale)))

    resized = (
        rgb
        if (new_w, new_h) == (orig_w, orig_h)
        else np.asarray(cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR))
    )
    pad_left = (input_size - new_w) // 2
    pad_top = (input_size - new_h) // 2

    canvas = np.full((input_size, input_size, 3), _LETTERBOX_FILL_VALUE, dtype=np.uint8)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32) / np.float32(255.0)
    batch = np.expand_dims(tensor, axis=0)
    meta = _LetterboxMeta(
        scale_x=new_w / orig_w,
        scale_y=new_h / orig_h,
        pad_left=pad_left,
        pad_top=pad_top,
        orig_width=orig_w,
        orig_height=orig_h,
    )
    return batch, meta


def _resolve_predictions_layout(
    raw_output: NDArray[np.float32],
    min_features: int,
) -> tuple[NDArray[np.float32], OutputLayout]:
    """Convert YOLO output tensor to (num_anchors, 4 + num_classes) and report layout.

    Supports canonical Ultralytics `(1, 4 + C, N)` and transposed `(1, N, 4 + C)` layouts.
    Uses `min_features = max_class_id + 5` to disambiguate axes: if only one axis can hold
    `min_features`, that axis is the feature dimension; if both qualify, canonical layout wins
    when `dim1 <= dim2` and transposed layout wins when `dim1 > dim2`.
    """
    if raw_output.ndim != 3 or raw_output.shape[0] != 1:
        raise ValueError(
            f"ONNX model output must have shape (1, 4+C, N) or (1, N, 4+C), got {raw_output.shape}."
        )
    if not np.all(np.isfinite(raw_output)):
        raise ValueError("ONNX model output contains non-finite values.")

    dim1, dim2 = int(raw_output.shape[1]), int(raw_output.shape[2])
    dim1_ok = dim1 >= min_features
    dim2_ok = dim2 >= min_features
    if not dim1_ok and not dim2_ok:
        raise ValueError("Configured class ID is out of range for ONNX model output size.")
    if dim1_ok and not dim2_ok:
        return np.asarray(raw_output[0].T, dtype=np.float32), "canonical"
    if dim2_ok and not dim1_ok:
        return np.asarray(raw_output[0], dtype=np.float32), "transposed"
    if dim1 <= dim2:
        return np.asarray(raw_output[0].T, dtype=np.float32), "canonical"
    return np.asarray(raw_output[0], dtype=np.float32), "transposed"


def _nms_indices(
    boxes: NDArray[np.float64],
    scores: NDArray[np.float64],
    iou_threshold: float,
) -> list[int]:
    """Return indices kept by greedy non-maximum suppression (suppressing IoU > threshold)."""
    if len(scores) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    order = np.argsort(-scores, kind="mergesort")
    kept: list[int] = []
    while order.size > 0:
        current = int(order[0])
        kept.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        inter_x1 = np.maximum(x1[current], x1[rest])
        inter_y1 = np.maximum(y1[current], y1[rest])
        inter_x2 = np.minimum(x2[current], x2[rest])
        inter_y2 = np.minimum(y2[current], y2[rest])
        inter_w = np.maximum(0.0, inter_x2 - inter_x1)
        inter_h = np.maximum(0.0, inter_y2 - inter_y1)
        intersection = inter_w * inter_h
        union = areas[current] + areas[rest] - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0.0)
        order = rest[iou <= iou_threshold]
    return kept


def _validate_model_input_spec(input_meta: Any, input_size: int) -> None:
    if input_meta.type != "tensor(float)":
        raise ValueError(
            f"ONNX model input must be float32 ('tensor(float)'), got '{input_meta.type}'."
        )
    shape = input_meta.shape
    if len(shape) != 4:
        raise ValueError(f"ONNX model input must be 4D NCHW (got rank {len(shape)}).")
    expected_dims = (
        ("batch", 1),
        ("channels", 3),
        ("height", input_size),
        ("width", input_size),
    )
    for (dim_name, expected), actual in zip(expected_dims, shape, strict=True):
        if isinstance(actual, int) and not isinstance(actual, bool) and actual != expected:
            raise ValueError(
                f"ONNX model input {dim_name} dimension must be {expected} (got {actual})."
            )


class OnnxYoloDetector:
    """Runs CPU-only YOLOv8/YOLOv11 ONNX inference implementing ObjectDetector."""

    def __init__(self, config: DetectorConfig) -> None:
        if config.model_path is None:
            raise ValueError("detector.model_path must be configured for ONNX inference.")
        model_path = config.model_path.expanduser()
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model file not found: {model_path}")
        if not model_path.is_file():
            raise ValueError(f"ONNX model path is not a file: {model_path}")

        try:
            self._session: Any = ort.InferenceSession(
                str(model_path),
                providers=[CPU_PROVIDER],
            )
        except Exception as exc:
            raise ValueError(
                f"Unable to load ONNX model: {model_path} ({type(exc).__name__})."
            ) from exc

        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"ONNX model must have exactly one input tensor (got {len(inputs)}).")
        outputs = self._session.get_outputs()
        if len(outputs) != 1:
            raise ValueError(
                f"ONNX model must expose exactly one output tensor (got {len(outputs)})."
            )
        _validate_model_input_spec(inputs[0], config.input_size)

        self._input_name: str = inputs[0].name
        self._output_name: str = outputs[0].name
        self._input_size = config.input_size
        self._confidence_threshold = config.confidence_threshold
        self._iou_threshold = config.iou_threshold
        self._class_labels: dict[int, str] = {**config.bird_class_ids, **config.veto_class_ids}
        self._min_features = max(self._class_labels) + 5

    def _run_raw_inference(self, frame: Frame) -> tuple[NDArray[np.float32], _LetterboxMeta]:
        input_tensor, meta = _letterbox(frame.image, self._input_size)
        try:
            raw_outputs = self._session.run([self._output_name], {self._input_name: input_tensor})
        except Exception as exc:
            raise ValueError(f"ONNX inference failed ({type(exc).__name__}).") from exc
        if not raw_outputs:
            raise ValueError("ONNX inference returned no output tensors.")
        try:
            raw_array = np.asarray(raw_outputs[0], dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "ONNX model output could not be converted to float32 tensor "
                f"({type(exc).__name__})."
            ) from exc
        return raw_array, meta

    def probe_contract(self, frame: Frame) -> OnnxContractInfo:
        """Run one forward pass and return validated CPU ONNX contract metadata."""
        providers = tuple(str(provider) for provider in self._session.get_providers())
        if providers != (CPU_PROVIDER,):
            providers_str = ", ".join(providers) or "none"
            raise ValueError(
                f"ONNX inference must run strictly on {CPU_PROVIDER}, got: {providers_str}."
            )
        input_meta = self._session.get_inputs()[0]
        output_meta = self._session.get_outputs()[0]
        output_type = str(output_meta.type)
        if output_type != "tensor(float)":
            raise ValueError(
                f"ONNX model output must be float32 ('tensor(float)'), got '{output_type}'."
            )
        raw_output, _meta = self._run_raw_inference(frame)
        _predictions, layout = _resolve_predictions_layout(raw_output, self._min_features)
        return OnnxContractInfo(
            providers=providers,
            input_type=str(input_meta.type),
            input_shape=tuple(input_meta.shape),
            output_type=output_type,
            output_shape=tuple(int(dim) for dim in raw_output.shape),
            output_layout=layout,
        )

    def _run_detection(self, frame: Frame, min_confidence: float) -> tuple[Detection, ...]:
        raw_output, meta = self._run_raw_inference(frame)
        predictions, _layout = _resolve_predictions_layout(raw_output, self._min_features)
        candidates_by_label: dict[
            str, tuple[list[tuple[float, float, float, float]], list[float]]
        ] = {}
        max_w = float(meta.orig_width)
        max_h = float(meta.orig_height)
        min_confidence_f32 = np.float32(min_confidence)
        for class_id, label in sorted(self._class_labels.items()):
            scores = predictions[:, 4 + class_id]
            candidate_indices = np.flatnonzero(scores >= min_confidence_f32)
            if candidate_indices.size == 0:
                continue

            for index in candidate_indices:
                cx, cy, w, h = (float(v) for v in predictions[index, :4])
                x1 = max(0.0, min(max_w, (cx - w / 2.0 - meta.pad_left) / meta.scale_x))
                y1 = max(0.0, min(max_h, (cy - h / 2.0 - meta.pad_top) / meta.scale_y))
                x2 = max(0.0, min(max_w, (cx + w / 2.0 - meta.pad_left) / meta.scale_x))
                y2 = max(0.0, min(max_h, (cy + h / 2.0 - meta.pad_top) / meta.scale_y))
                if x2 <= x1 or y2 <= y1:
                    continue
                class_boxes, class_scores = candidates_by_label.setdefault(label, ([], []))
                class_boxes.append((x1, y1, x2, y2))
                class_scores.append(float(scores[index]))

        detections: list[Detection] = []
        for label in sorted(candidates_by_label):
            class_boxes, class_scores = candidates_by_label[label]
            boxes_arr = np.asarray(class_boxes, dtype=np.float64)
            scores_arr = np.asarray(class_scores, dtype=np.float64)
            for keep_idx in _nms_indices(boxes_arr, scores_arr, self._iou_threshold):
                bx1, by1, bx2, by2 = class_boxes[keep_idx]
                detections.append(
                    Detection(
                        label=label,
                        confidence=class_scores[keep_idx],
                        box=BoundingBox(x1=bx1, y1=by1, x2=bx2, y2=by2),
                    )
                )

        detections.sort(
            key=lambda det: (
                -det.confidence,
                det.label,
                det.box.x1,
                det.box.y1,
                det.box.x2,
                det.box.y2,
            )
        )
        return tuple(detections)

    def detect(self, frame: Frame) -> Sequence[Detection]:
        """Preprocess frame, run CPU ONNX inference, and emit NMS-filtered detections."""
        return self._run_detection(frame, self._confidence_threshold)

    def detect_with_uncertain(
        self,
        frame: Frame,
        *,
        uncertain_min_confidence: float,
    ) -> tuple[Sequence[Detection], Sequence[Detection]]:
        """Run one forward pass and split NMS-filtered detections into (primary, uncertain)."""
        if (
            isinstance(uncertain_min_confidence, bool)
            or not isinstance(uncertain_min_confidence, (int, float))
            or not math.isfinite(uncertain_min_confidence)
            or not (0.0 <= uncertain_min_confidence < self._confidence_threshold)
        ):
            raise ValueError(
                "uncertain_min_confidence must be a finite number satisfying "
                "0.0 <= uncertain_min_confidence < confidence_threshold."
            )
        all_detections = self._run_detection(frame, float(uncertain_min_confidence))
        # Match _run_detection's float32 threshold comparison so primary == detect(frame).
        primary_threshold = float(np.float32(self._confidence_threshold))
        primary = tuple(det for det in all_detections if det.confidence >= primary_threshold)
        uncertain = tuple(det for det in all_detections if det.confidence < primary_threshold)
        return primary, uncertain
