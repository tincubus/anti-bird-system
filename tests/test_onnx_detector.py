"""Contract tests for OnnxYoloDetector against a real onnxruntime.InferenceSession."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
import pytest
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper

from anti_bird.adapters.onnx_detector import OnnxYoloDetector
from anti_bird.config import DetectorConfig
from anti_bird.domain import Frame

_NOW = datetime(2026, 12, 29, 10, 0, 0)


def _make_frame(image: NDArray[np.uint8], sequence: int = 0) -> Frame:
    return Frame(image=image, timestamp=_NOW, monotonic_time=float(sequence), sequence=sequence)


def _save_model(model: onnx.ModelProto, path: Path) -> Path:
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _write_expected_input_check_model(
    path: Path,
    expected_nchw: NDArray[np.float32],
    *,
    num_classes: int = 2,
    tolerance: float = 1e-5,
) -> Path:
    """Build an ONNX model that emits a bird score of 0.95 iff input matches expected_nchw."""
    _, _, height, width = expected_nchw.shape
    cx = float(width) / 2.0
    cy = float(height) / 2.0
    box_w = float(width) / 2.0
    box_h = float(height) / 2.0

    # Zero-initialized base tensor shaped (1, 4 + num_classes, 1)
    base_data = np.zeros((1, 4 + num_classes, 1), dtype=np.float32)
    base_data[0, 0, 0] = cx
    base_data[0, 1, 0] = cy
    base_data[0, 2, 0] = box_w
    base_data[0, 3, 0] = box_h

    # One-hot mask selecting class 0 score slot at (0, 4, 0)
    score_mask = np.zeros((1, 4 + num_classes, 1), dtype=np.float32)
    score_mask[0, 4, 0] = 1.0

    initializers = [
        numpy_helper.from_array(expected_nchw.astype(np.float32), name="expected"),
        numpy_helper.from_array(np.array(tolerance, dtype=np.float32), name="tol"),
        numpy_helper.from_array(np.array(0.95, dtype=np.float32), name="score_pass"),
        numpy_helper.from_array(np.array(0.05, dtype=np.float32), name="score_fail"),
        numpy_helper.from_array(base_data, name="base_out"),
        numpy_helper.from_array(score_mask, name="score_mask"),
    ]
    nodes = [
        helper.make_node("Sub", ["images", "expected"], ["diff"]),
        helper.make_node("Abs", ["diff"], ["abs_diff"]),
        helper.make_node("ReduceMax", ["abs_diff"], ["max_err"], keepdims=0),
        helper.make_node("Less", ["max_err", "tol"], ["is_ok"]),
        helper.make_node("Where", ["is_ok", "score_pass", "score_fail"], ["score"]),
        helper.make_node("Mul", ["score_mask", "score"], ["score_term"]),
        helper.make_node("Add", ["base_out", "score_term"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="input_check_yolo",
        inputs=[
            helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, height, width])
        ],
        outputs=[
            helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + num_classes, 1])
        ],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return _save_model(model, path)


def test_onnx_detector_preprocesses_bgr_with_rgb_swap_normalization_and_letterbox_padding(
    tmp_path: Path,
) -> None:
    # 8x4 BGR frame into 8x8 input: scale=1.0, pad_left=0, pad_top=2, pad_bottom=2, fill=114.
    bgr = np.zeros((4, 8, 3), dtype=np.uint8)
    bgr[:, :, 0] = 10  # Blue channel
    bgr[:, :, 1] = 120  # Green channel
    bgr[:, :, 2] = 240  # Red channel

    expected = np.full((1, 3, 8, 8), 114.0 / 255.0, dtype=np.float32)
    # After BGR -> RGB conversion, channel 0 is Red (240), 1 is Green (120), 2 is Blue (10).
    expected[0, 0, 2:6, 0:8] = 240.0 / 255.0
    expected[0, 1, 2:6, 0:8] = 120.0 / 255.0
    expected[0, 2, 2:6, 0:8] = 10.0 / 255.0

    model_path = _write_expected_input_check_model(tmp_path / "check_bgr.onnx", expected)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=8,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )

    detections = detector.detect(_make_frame(bgr))

    assert len(detections) == 1
    assert detections[0].label == "bird"
    assert detections[0].confidence == pytest.approx(0.95)


def test_onnx_detector_accepts_grayscale_single_channel_and_bgra_frames(
    tmp_path: Path,
) -> None:
    # 4x4 frame with constant gray value 200 into 4x4 input -> RGB (200, 200, 200) / 255.
    expected = np.full((1, 3, 4, 4), 200.0 / 255.0, dtype=np.float32)
    model_path = _write_expected_input_check_model(tmp_path / "check_channels.onnx", expected)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=4,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )

    gray_2d = np.full((4, 4), 200, dtype=np.uint8)
    gray_3d = np.full((4, 4, 1), 200, dtype=np.uint8)
    bgra = np.full((4, 4, 4), 200, dtype=np.uint8)
    bgra[:, :, 3] = 255

    for image in (gray_2d, gray_3d, bgra):
        detections = detector.detect(_make_frame(image))
        assert len(detections) == 1
        assert detections[0].confidence == pytest.approx(0.95)


def test_onnx_detector_rejects_empty_and_invalid_frame_shapes(tmp_path: Path) -> None:
    expected = np.zeros((1, 3, 4, 4), dtype=np.float32)
    model_path = _write_expected_input_check_model(tmp_path / "check_invalid.onnx", expected)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=4,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )

    invalid_images: list[NDArray[np.uint8]] = [
        np.empty((0, 4, 3), dtype=np.uint8),
        np.zeros((4,), dtype=np.uint8),
        np.zeros((4, 4, 2), dtype=np.uint8),
        np.zeros((1, 4, 4, 3), dtype=np.uint8),
    ]
    for bad in invalid_images:
        with pytest.raises(ValueError):
            detector.detect(_make_frame(bad))


def _write_constant_yolo_model(
    path: Path,
    output_array: NDArray[np.float32],
    *,
    input_size: int = 640,
) -> Path:
    """Build an ONNX model emitting output_array while reading the input tensor."""
    output_f32 = np.asarray(output_array, dtype=np.float32)
    initializers = [
        numpy_helper.from_array(output_f32, name="const_out"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="zero"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["images"], ["img_max"], keepdims=0),
        helper.make_node("Mul", ["img_max", "zero"], ["zero_term"]),
        helper.make_node("Add", ["const_out", "zero_term"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="constant_yolo",
        inputs=[
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, [1, 3, input_size, input_size]
            )
        ],
        outputs=[
            helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(output_f32.shape))
        ],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return _save_model(model, path)


@pytest.mark.parametrize(
    ("frame_w", "frame_h", "input_size", "letterbox_xywh", "expected_xyxy"),
    [
        # Landscape 640x360 -> 640x640: scale=1.0, pad_left=0, pad_top=140
        (640, 360, 640, (100.0, 200.0, 40.0, 60.0), (80.0, 30.0, 120.0, 90.0)),
        # Portrait 360x640 -> 640x640: scale=1.0, pad_left=140, pad_top=0
        (360, 640, 640, (200.0, 100.0, 40.0, 60.0), (40.0, 70.0, 80.0, 130.0)),
        # Downscaled landscape 1280x720 -> 640x640: scale=0.5, pad_left=0, pad_top=140
        (1280, 720, 640, (320.0, 320.0, 100.0, 80.0), (540.0, 280.0, 740.0, 440.0)),
        # Odd-rounded resize 100x55 -> 64x64: new_w=64, new_h=35, pad_left=0, pad_top=14
        # Full unpadded canvas box [0, 14, 64, 49] maps back to exact [0, 0, 100, 55]
        (100, 55, 64, (32.0, 31.5, 64.0, 35.0), (0.0, 0.0, 100.0, 55.0)),
    ],
)
def test_onnx_detector_unscales_letterbox_coordinates_for_non_square_frames(
    tmp_path: Path,
    frame_w: int,
    frame_h: int,
    input_size: int,
    letterbox_xywh: tuple[float, float, float, float],
    expected_xyxy: tuple[float, float, float, float],
) -> None:
    cx, cy, bw, bh = letterbox_xywh
    raw_out = np.zeros((1, 6, 1), dtype=np.float32)
    raw_out[0, :, 0] = [cx, cy, bw, bh, 0.88, 0.01]
    model_path = _write_constant_yolo_model(
        tmp_path / "unscale.onnx", raw_out, input_size=input_size
    )
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=input_size,
            confidence_threshold=0.25,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    frame = _make_frame(np.zeros((frame_h, frame_w, 3), dtype=np.uint8))

    detections = detector.detect(frame)

    assert len(detections) == 1
    box = detections[0].box
    assert (box.x1, box.y1, box.x2, box.y2) == pytest.approx(expected_xyxy, abs=1e-4)


def test_onnx_detector_clamps_boxes_to_frame_and_drops_degenerate_boxes(tmp_path: Path) -> None:
    # Frame 640x360 into 640x640 -> pad_top=140, active y in [140, 500].
    # Anchor 0 extends past all borders -> clamped to [0, 0, 640, 360].
    # Anchor 1 sits entirely in the top gray letterbox pad (y in [0, 100]) -> dropped.
    # Anchor 2 has zero width -> dropped.
    raw_out = np.zeros((1, 6, 3), dtype=np.float32)
    raw_out[0, :, 0] = [320.0, 320.0, 900.0, 900.0, 0.9, 0.0]
    raw_out[0, :, 1] = [100.0, 50.0, 40.0, 40.0, 0.95, 0.0]
    raw_out[0, :, 2] = [100.0, 200.0, 0.0, 40.0, 0.95, 0.0]
    model_path = _write_constant_yolo_model(tmp_path / "clamp.onnx", raw_out, input_size=640)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=640,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )

    detections = detector.detect(_make_frame(np.zeros((360, 640, 3), dtype=np.uint8)))

    assert len(detections) == 1
    box = detections[0].box
    assert (box.x1, box.y1, box.x2, box.y2) == pytest.approx((0.0, 0.0, 640.0, 360.0))


def test_onnx_detector_parses_canonical_and_transposed_yolo_layouts(tmp_path: Path) -> None:
    # Transposed layout (1, N=10, 4+C=6)
    transposed = np.zeros((1, 10, 6), dtype=np.float32)
    transposed[0, 2, :] = [100.0, 120.0, 40.0, 20.0, 0.91, 0.0]
    transposed[0, 7, :] = [300.0, 200.0, 60.0, 80.0, 0.0, 0.85]
    transposed_path = _write_constant_yolo_model(
        tmp_path / "transposed.onnx", transposed, input_size=640
    )
    detector_t = OnnxYoloDetector(
        DetectorConfig(
            model_path=transposed_path,
            input_size=640,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    frame = _make_frame(np.zeros((640, 640, 3), dtype=np.uint8))
    dets_t = detector_t.detect(frame)

    assert [(d.label, round(d.confidence, 2)) for d in dets_t] == [
        ("bird", 0.91),
        ("person", 0.85),
    ]
    box_t = dets_t[0].box
    assert (box_t.x1, box_t.y1, box_t.x2, box_t.y2) == pytest.approx((80.0, 110.0, 120.0, 130.0))

    # Canonical layout where 4+C=6 > N=3 (tiny synthetic graph must stay canonical)
    canonical_small = np.zeros((1, 6, 3), dtype=np.float32)
    canonical_small[0, :, 1] = [200.0, 200.0, 50.0, 50.0, 0.77, 0.0]
    canonical_path = _write_constant_yolo_model(
        tmp_path / "canonical_small.onnx", canonical_small, input_size=640
    )
    detector_c = OnnxYoloDetector(
        DetectorConfig(
            model_path=canonical_path,
            input_size=640,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    dets_c = detector_c.detect(frame)

    assert len(dets_c) == 1
    assert dets_c[0].label == "bird"
    assert dets_c[0].confidence == pytest.approx(0.77)


def test_onnx_detector_enforces_exact_confidence_threshold_boundary(tmp_path: Path) -> None:
    raw_out = np.zeros((1, 6, 2), dtype=np.float32)
    raw_out[0, :, 0] = [100.0, 100.0, 20.0, 20.0, 0.50, 0.0]
    raw_out[0, :, 1] = [300.0, 300.0, 20.0, 20.0, 0.4999, 0.0]
    model_path = _write_constant_yolo_model(tmp_path / "conf.onnx", raw_out, input_size=640)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=640,
            confidence_threshold=0.50,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )

    detections = detector.detect(_make_frame(np.zeros((640, 640, 3), dtype=np.uint8)))

    assert len(detections) == 1
    assert detections[0].confidence == pytest.approx(0.50)
    assert detections[0].box.x1 == pytest.approx(90.0)


@pytest.mark.parametrize(
    "bad_output",
    [
        np.full((1, 6, 1), np.nan, dtype=np.float32),
        np.full((1, 6, 1), np.inf, dtype=np.float32),
        np.zeros((2, 6, 1), dtype=np.float32),
        np.zeros((6, 1), dtype=np.float32),
        np.zeros((1, 4, 2), dtype=np.float32),
    ],
)
def test_onnx_detector_rejects_non_finite_and_invalid_output_tensors(
    tmp_path: Path,
    bad_output: NDArray[np.float32],
) -> None:
    model_path = _write_constant_yolo_model(tmp_path / "bad_out.onnx", bad_output, input_size=64)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=64,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )

    with pytest.raises(ValueError):
        detector.detect(_make_frame(np.zeros((64, 64, 3), dtype=np.uint8)))


def test_onnx_detector_raises_when_configured_class_id_exceeds_model_classes(
    tmp_path: Path,
) -> None:
    # Model has only 2 classes (4 + 2 = 6 features), but config expects default COCO class 14.
    raw_out = np.zeros((1, 6, 10), dtype=np.float32)
    model_path = _write_constant_yolo_model(tmp_path / "two_class.onnx", raw_out, input_size=64)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=64,
        )
    )

    with pytest.raises(ValueError, match="out of range"):
        detector.detect(_make_frame(np.zeros((64, 64, 3), dtype=np.uint8)))


def test_onnx_detector_applies_class_wise_nms_and_preserves_overlapping_veto_class(
    tmp_path: Path,
) -> None:
    # Frame 100x100 into 100x100 (scale=1, pad=0).
    # Class 0 ("bird"):
    #   Box A [0, 0, 10, 10] score=0.90 (kept)
    #   Box B [2, 0, 12, 10] score=0.80 (IoU with A = 80/120 = 0.667 > 0.5 -> suppressed)
    #   Box C [0, 0, 20, 10] score=0.70 (IoU with A = 100/200 = 0.50 == 0.5 -> kept)
    # Class 1 ("person"):
    #   Box P [0, 0, 10, 10] score=0.60 (identical to Box A, different class -> MUST survive!)
    raw_out = np.zeros((1, 6, 4), dtype=np.float32)
    raw_out[0, :, 0] = [5.0, 5.0, 10.0, 10.0, 0.90, 0.0]
    raw_out[0, :, 1] = [7.0, 5.0, 10.0, 10.0, 0.80, 0.0]
    raw_out[0, :, 2] = [10.0, 5.0, 20.0, 10.0, 0.70, 0.0]
    raw_out[0, :, 3] = [5.0, 5.0, 10.0, 10.0, 0.0, 0.60]

    model_path = _write_constant_yolo_model(tmp_path / "nms.onnx", raw_out, input_size=100)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=100,
            confidence_threshold=0.5,
            iou_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )

    detections = detector.detect(_make_frame(np.zeros((100, 100, 3), dtype=np.uint8)))

    assert [(d.label, round(d.confidence, 2)) for d in detections] == [
        ("bird", 0.90),
        ("bird", 0.70),
        ("person", 0.60),
    ]
    assert (detections[0].box.x1, detections[0].box.x2) == pytest.approx((0.0, 10.0))
    assert (detections[1].box.x1, detections[1].box.x2) == pytest.approx((0.0, 20.0))
    assert (detections[2].box.x1, detections[2].box.x2) == pytest.approx((0.0, 10.0))


def test_onnx_detector_swaps_custom_class_id_mapping_via_yaml_without_code_changes(
    tmp_path: Path,
) -> None:
    import yaml

    from anti_bird.config import load_config

    # Model with 3 classes: class 0="human", class 1="ignored", class 2="sparrow".
    raw_out = np.zeros((1, 7, 2), dtype=np.float32)
    raw_out[0, :, 0] = [32.0, 32.0, 20.0, 20.0, 0.05, 0.01, 0.92]
    raw_out[0, :, 1] = [10.0, 10.0, 12.0, 12.0, 0.88, 0.01, 0.02]
    _write_constant_yolo_model(tmp_path / "custom.onnx", raw_out, input_size=64)

    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump(
            {
                "protected_zone": {
                    "vertices": [
                        {"x": 0, "y": 0},
                        {"x": 64, "y": 0},
                        {"x": 64, "y": 64},
                        {"x": 0, "y": 64},
                    ]
                },
                "confirmed_presence": {"min_detections": 1, "window_seconds": 5.0},
                "active_window": {"start": "00:00", "end": "00:00"},
                "cooldown_seconds": 60.0,
                "max_activations_per_hour": 5,
                "pulse": {
                    "min_on_seconds": 3.0,
                    "max_on_seconds": 5.0,
                    "min_off_seconds": 3.0,
                    "max_off_seconds": 4.5,
                    "min_segments": 1,
                    "max_segments": 1,
                },
                "detector": {
                    "model_path": "custom.onnx",
                    "input_size": 64,
                    "confidence_threshold": 0.5,
                    "bird_class_ids": {2: "sparrow"},
                    "veto_class_ids": {0: "human"},
                },
            }
        ),
        encoding="utf-8",
    )

    cfg = load_config(config_file)
    detector = OnnxYoloDetector(cfg.detector)
    detections = detector.detect(_make_frame(np.zeros((64, 64, 3), dtype=np.uint8)))

    assert [(d.label, round(d.confidence, 2)) for d in detections] == [
        ("sparrow", 0.92),
        ("human", 0.88),
    ]
    assert cfg.detector.bird_labels == ("sparrow",)
    assert cfg.safety_veto.veto_labels == ("human",)


def test_onnx_detector_rejects_missing_directory_corrupt_and_multi_input_models(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="model_path"):
        OnnxYoloDetector(DetectorConfig(model_path=None))

    with pytest.raises(FileNotFoundError, match="not found"):
        OnnxYoloDetector(DetectorConfig(model_path=tmp_path / "missing.onnx"))

    model_dir = tmp_path / "model_dir"
    model_dir.mkdir()
    with pytest.raises(ValueError, match="not a file"):
        OnnxYoloDetector(DetectorConfig(model_path=model_dir))

    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"not-a-valid-onnx-protobuf")
    with pytest.raises(ValueError, match="Unable to load ONNX model"):
        OnnxYoloDetector(DetectorConfig(model_path=corrupt))

    two_input_graph = helper.make_graph(
        nodes=[helper.make_node("Add", ["a", "b"], ["out"])],
        name="two_inputs",
        inputs=[
            helper.make_tensor_value_info("a", TensorProto.FLOAT, [1, 3, 4, 4]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, [1, 3, 4, 4]),
        ],
        outputs=[helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 4, 4])],
    )
    two_input_model = helper.make_model(
        two_input_graph,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    two_input_model.ir_version = 9
    two_input_path = _save_model(two_input_model, tmp_path / "two_inputs.onnx")
    with pytest.raises(ValueError, match="exactly one input"):
        OnnxYoloDetector(DetectorConfig(model_path=two_input_path))


def test_runtime_dependencies_include_onnxruntime_without_torch_or_ultralytics() -> None:
    import re
    import sys
    import tomllib

    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    raw_deps: list[str] = data["project"]["dependencies"]
    dep_names = {re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0].lower() for dep in raw_deps}

    assert "onnxruntime" in dep_names
    assert "onnxruntime-gpu" not in dep_names
    assert "torch" not in dep_names
    assert "ultralytics" not in dep_names
    assert "onnx" not in dep_names
    assert "opencv-python" not in dep_names
    assert "torch" not in sys.modules
    assert "ultralytics" not in sys.modules
