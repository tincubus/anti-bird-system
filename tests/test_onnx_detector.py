"""Contract tests for OnnxYoloDetector against a real onnxruntime.InferenceSession."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper

from anti_bird.adapters.onnx_detector import OnnxYoloDetector
from anti_bird.config import DetectorConfig
from anti_bird.domain import Frame
from tests.onnx_helpers import save_model, write_constant_yolo_model

_NOW = datetime(2026, 12, 29, 10, 0, 0)


def _make_frame(image: NDArray[np.uint8], sequence: int = 0) -> Frame:
    return Frame(image=image, timestamp=_NOW, monotonic_time=float(sequence), sequence=sequence)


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
    return save_model(model, path)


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
    model_path = write_constant_yolo_model(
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
    model_path = write_constant_yolo_model(tmp_path / "clamp.onnx", raw_out, input_size=640)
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
    transposed_path = write_constant_yolo_model(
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
    canonical_path = write_constant_yolo_model(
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
    model_path = write_constant_yolo_model(tmp_path / "conf.onnx", raw_out, input_size=640)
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
    model_path = write_constant_yolo_model(tmp_path / "bad_out.onnx", bad_output, input_size=64)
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
    model_path = write_constant_yolo_model(tmp_path / "two_class.onnx", raw_out, input_size=64)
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

    model_path = write_constant_yolo_model(tmp_path / "nms.onnx", raw_out, input_size=100)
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
    write_constant_yolo_model(tmp_path / "custom.onnx", raw_out, input_size=64)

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
    two_input_path = save_model(two_input_model, tmp_path / "two_inputs.onnx")
    with pytest.raises(ValueError, match="exactly one input"):
        OnnxYoloDetector(DetectorConfig(model_path=two_input_path))


def test_runtime_dependencies_include_onnxruntime_without_torch_or_ultralytics() -> None:
    import re
    import sys
    import tomllib

    pyproject_path = Path(__file__).resolve().parent.parent / "pyproject.toml"
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    raw_deps: list[str] = data["project"]["dependencies"]
    dep_names = {
        re.split(r"[<>=!~;\[\s]", dep, maxsplit=1)[0].lower().replace("_", "-") for dep in raw_deps
    }

    assert "onnxruntime" in dep_names
    assert "onnxruntime-gpu" not in dep_names
    assert "torch" not in dep_names
    assert "ultralytics" not in dep_names
    assert "onnx" not in dep_names
    assert "opencv-python" not in dep_names
    assert "torch" not in sys.modules
    assert "ultralytics" not in sys.modules


def test_onnx_detector_layout_heuristic_uses_max_class_id_and_handles_edge_shapes(
    tmp_path: Path,
) -> None:
    frame = _make_frame(np.zeros((64, 64, 3), dtype=np.uint8))

    # (1, 5, 84) with max_class_id=16 (min_features=21) -> transposed (5 anchors, 80 classes).
    t_coco = np.zeros((1, 5, 84), dtype=np.float32)
    t_coco[0, 3, :4] = [32.0, 32.0, 20.0, 20.0]
    t_coco[0, 3, 4 + 14] = 0.88
    t_coco_path = write_constant_yolo_model(tmp_path / "t_coco.onnx", t_coco, input_size=64)
    dets_t_coco = OnnxYoloDetector(
        DetectorConfig(model_path=t_coco_path, input_size=64, confidence_threshold=0.5)
    ).detect(frame)
    assert [(d.label, round(d.confidence, 2)) for d in dets_t_coco] == [("bird", 0.88)]

    # (1, 5, 84) with max_class_id=0 (min_features=5) -> both >= 5, dim1 <= dim2 -> canonical.
    c_one = np.zeros((1, 5, 84), dtype=np.float32)
    c_one[0, :4, 10] = [32.0, 32.0, 20.0, 20.0]
    c_one[0, 4, 10] = 0.91
    c_one_path = write_constant_yolo_model(tmp_path / "c_one.onnx", c_one, input_size=64)
    dets_c_one = OnnxYoloDetector(
        DetectorConfig(
            model_path=c_one_path,
            input_size=64,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={},
        )
    ).detect(frame)
    assert [(d.label, round(d.confidence, 2)) for d in dets_c_one] == [("bird", 0.91)]

    # (1, 84, 5) with max_class_id=16 (min_features=21) -> canonical (80 classes, 5 anchors).
    c_coco = np.zeros((1, 84, 5), dtype=np.float32)
    c_coco[0, :4, 2] = [32.0, 32.0, 20.0, 20.0]
    c_coco[0, 4 + 14, 2] = 0.84
    c_coco_path = write_constant_yolo_model(tmp_path / "c_coco.onnx", c_coco, input_size=64)
    dets_c_coco = OnnxYoloDetector(
        DetectorConfig(model_path=c_coco_path, input_size=64, confidence_threshold=0.5)
    ).detect(frame)
    assert [(d.label, round(d.confidence, 2)) for d in dets_c_coco] == [("bird", 0.84)]

    # (1, 84, 5) with max_class_id=0 (min_features=5) -> both >= 5, dim1 > dim2 -> transposed.
    t_one = np.zeros((1, 84, 5), dtype=np.float32)
    t_one[0, 12, :4] = [32.0, 32.0, 20.0, 20.0]
    t_one[0, 12, 4] = 0.79
    t_one_path = write_constant_yolo_model(tmp_path / "t_one.onnx", t_one, input_size=64)
    dets_t_one = OnnxYoloDetector(
        DetectorConfig(
            model_path=t_one_path,
            input_size=64,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={},
        )
    ).detect(frame)
    assert [(d.label, round(d.confidence, 2)) for d in dets_t_one] == [("bird", 0.79)]

    # (1, 2, 6) with max_class_id=1 -> transposed (2 anchors, 2 classes).
    t_tiny = np.zeros((1, 2, 6), dtype=np.float32)
    t_tiny[0, 1, :] = [32.0, 32.0, 20.0, 20.0, 0.82, 0.0]
    t_tiny_path = write_constant_yolo_model(tmp_path / "t_tiny.onnx", t_tiny, input_size=64)
    dets_t_tiny = OnnxYoloDetector(
        DetectorConfig(
            model_path=t_tiny_path,
            input_size=64,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    ).detect(frame)
    assert [(d.label, round(d.confidence, 2)) for d in dets_t_tiny] == [("bird", 0.82)]

    # (1, 6, 6) tie -> canonical (dim1 <= dim2).
    tie = np.zeros((1, 6, 6), dtype=np.float32)
    tie[0, :, 4] = [32.0, 32.0, 20.0, 20.0, 0.73, 0.0]
    tie_path = write_constant_yolo_model(tmp_path / "tie.onnx", tie, input_size=64)
    dets_tie = OnnxYoloDetector(
        DetectorConfig(
            model_path=tie_path,
            input_size=64,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    ).detect(frame)
    assert [(d.label, round(d.confidence, 2)) for d in dets_tie] == [("bird", 0.73)]

    # (1, 6, 0) zero anchors -> returns empty tuple cleanly.
    empty = np.zeros((1, 6, 0), dtype=np.float32)
    empty_path = write_constant_yolo_model(tmp_path / "empty.onnx", empty, input_size=64)
    dets_empty = OnnxYoloDetector(
        DetectorConfig(
            model_path=empty_path,
            input_size=64,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    ).detect(frame)
    assert dets_empty == ()


def test_onnx_detector_nms_groups_by_mapped_label_across_duplicate_bird_class_ids(
    tmp_path: Path,
) -> None:
    # Classes 14 and 17 both map to "bird"; overlapping boxes must deduplicate.
    # Class 0 maps to "person" at the same box and must survive for Safety Veto.
    raw_out = np.zeros((1, 22, 3), dtype=np.float32)
    raw_out[0, :4, 0] = [50.0, 50.0, 20.0, 20.0]
    raw_out[0, 4 + 14, 0] = 0.92
    raw_out[0, :4, 1] = [52.0, 50.0, 20.0, 20.0]
    raw_out[0, 4 + 17, 1] = 0.80
    raw_out[0, :4, 2] = [50.0, 50.0, 20.0, 20.0]
    raw_out[0, 4 + 0, 2] = 0.65

    model_path = write_constant_yolo_model(tmp_path / "dup_label.onnx", raw_out, input_size=100)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=100,
            confidence_threshold=0.5,
            iou_threshold=0.5,
            bird_class_ids={14: "bird", 17: "bird"},
            veto_class_ids={0: "person"},
        )
    )

    detections = detector.detect(_make_frame(np.zeros((100, 100, 3), dtype=np.uint8)))

    assert [(d.label, round(d.confidence, 2)) for d in detections] == [
        ("bird", 0.92),
        ("person", 0.65),
    ]


def test_onnx_detector_validates_input_dtype_shape_multi_output_and_dynamic_dims(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_out = np.zeros((1, 6, 2), dtype=np.float32)

    # Dynamic batch/spatial dims accepted.
    dyn_path = write_constant_yolo_model(
        tmp_path / "dyn.onnx",
        raw_out,
        input_shape=["batch", 3, "height", "width"],
    )
    dyn_detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=dyn_path,
            input_size=64,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    assert dyn_detector.detect(_make_frame(np.zeros((64, 64, 3), dtype=np.uint8))) == ()

    # ~ expansion directly in OnnxYoloDetector.__init__
    monkeypatch.setenv("HOME", str(tmp_path))
    tilde_detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=Path("~/dyn.onnx"),
            input_size=64,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    assert tilde_detector.detect(_make_frame(np.zeros((64, 64, 3), dtype=np.uint8))) == ()

    # float16 input rejected at init.
    fp16_path = write_constant_yolo_model(
        tmp_path / "fp16.onnx",
        raw_out,
        input_size=64,
        input_type=TensorProto.FLOAT16,
    )
    with pytest.raises(ValueError, match="float32"):
        OnnxYoloDetector(
            DetectorConfig(
                model_path=fp16_path,
                input_size=64,
                bird_class_ids={0: "bird"},
                veto_class_ids={1: "person"},
            )
        )

    # Fixed batch > 1 rejected at init.
    batch2_path = write_constant_yolo_model(
        tmp_path / "batch2.onnx",
        raw_out,
        input_shape=[2, 3, 64, 64],
    )
    with pytest.raises(ValueError, match="batch"):
        OnnxYoloDetector(
            DetectorConfig(
                model_path=batch2_path,
                input_size=64,
                bird_class_ids={0: "bird"},
                veto_class_ids={1: "person"},
            )
        )

    # Fixed input_size mismatch rejected at init.
    size32_path = write_constant_yolo_model(
        tmp_path / "size32.onnx",
        raw_out,
        input_shape=[1, 3, 32, 32],
    )
    with pytest.raises(ValueError, match="height"):
        OnnxYoloDetector(
            DetectorConfig(
                model_path=size32_path,
                input_size=64,
                bird_class_ids={0: "bird"},
                veto_class_ids={1: "person"},
            )
        )

    # Multi-output model rejected at init.
    multi_out_path = write_constant_yolo_model(
        tmp_path / "multi_out.onnx",
        raw_out,
        input_size=64,
        extra_output=True,
    )
    with pytest.raises(ValueError, match="exactly one output"):
        OnnxYoloDetector(
            DetectorConfig(
                model_path=multi_out_path,
                input_size=64,
                bird_class_ids={0: "bird"},
                veto_class_ids={1: "person"},
            )
        )


def test_onnx_detector_rejects_neginf_output_and_non_uint8_frame(tmp_path: Path) -> None:
    neginf_out = np.full((1, 6, 1), -np.inf, dtype=np.float32)
    neginf_path = write_constant_yolo_model(tmp_path / "neginf.onnx", neginf_out, input_size=64)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=neginf_path,
            input_size=64,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    with pytest.raises(ValueError, match="non-finite"):
        detector.detect(_make_frame(np.zeros((64, 64, 3), dtype=np.uint8)))

    valid_path = write_constant_yolo_model(
        tmp_path / "valid.onnx",
        np.zeros((1, 6, 1), dtype=np.float32),
        input_size=64,
    )
    valid_detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=valid_path,
            input_size=64,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    float_image = np.zeros((64, 64, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="uint8"):
        valid_detector.detect(_make_frame(float_image))  # type: ignore[arg-type]


def test_onnx_detector_does_not_leak_raw_ort_exception_text_on_load_or_inference_failure(
    tmp_path: Path,
) -> None:
    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"not-a-valid-onnx-protobuf")
    with pytest.raises(ValueError, match="Unable to load ONNX model") as load_exc:
        OnnxYoloDetector(DetectorConfig(model_path=corrupt))
    assert "Protobuf parsing failed" not in str(load_exc.value)
    assert "ONNXRuntimeError" not in str(load_exc.value)

    # Valid graph that triggers a real ORT runtime error (Gather out-of-bounds) during run().
    bad_run_graph = helper.make_graph(
        nodes=[
            helper.make_node("ReduceMax", ["images"], ["img_max"], keepdims=0),
            helper.make_node("Gather", ["one_elem", "oob_idx"], ["bad_val"], axis=0),
            helper.make_node("Add", ["img_max", "bad_val"], ["sum_val"]),
            helper.make_node("Add", ["const_out", "sum_val"], ["output0"]),
        ],
        name="runtime_fail_yolo",
        inputs=[helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        outputs=[helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 6, 1])],
        initializer=[
            numpy_helper.from_array(np.array([1.0], dtype=np.float32), name="one_elem"),
            numpy_helper.from_array(np.array([99], dtype=np.int64), name="oob_idx"),
            numpy_helper.from_array(np.zeros((1, 6, 1), dtype=np.float32), name="const_out"),
        ],
    )
    bad_run_model = helper.make_model(bad_run_graph, opset_imports=[helper.make_opsetid("", 17)])
    bad_run_model.ir_version = 9
    bad_run_path = save_model(bad_run_model, tmp_path / "bad_run.onnx")
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=bad_run_path,
            input_size=64,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    with pytest.raises(ValueError, match="ONNX inference failed") as run_exc:
        detector.detect(_make_frame(np.zeros((64, 64, 3), dtype=np.uint8)))
    assert "ONNXRuntimeError" not in str(run_exc.value)
    assert "idx" not in str(run_exc.value).lower()
    assert "99" not in str(run_exc.value)


def test_onnx_detector_detect_with_uncertain_splits_and_suppresses_duplicates(
    tmp_path: Path,
) -> None:
    # Anchors for 640x640 input, class 0 = bird, class 1 = person, threshold = 0.5, floor = 0.15
    raw_out = np.zeros((1, 6, 6), dtype=np.float32)
    # 0: confident bird at (100, 100)
    raw_out[0, :, 0] = [100.0, 100.0, 40.0, 40.0, 0.85, 0.0]
    # 1: duplicate lower-score bird overlapping anchor 0 -> MUST be suppressed by NMS
    raw_out[0, :, 1] = [102.0, 100.0, 40.0, 40.0, 0.30, 0.0]
    # 2: uncertain bird far from anchor 0 -> kept in uncertain
    raw_out[0, :, 2] = [300.0, 300.0, 40.0, 40.0, 0.25, 0.0]
    # 3: duplicate lower-score uncertain bird overlapping anchor 2 -> suppressed by NMS
    raw_out[0, :, 3] = [301.0, 300.0, 40.0, 40.0, 0.18, 0.0]
    # 4: uncertain person near anchor 0 (different label -> NOT suppressed by bird!)
    raw_out[0, :, 4] = [100.0, 100.0, 40.0, 40.0, 0.0, 0.20]
    # 5: below-floor bird -> dropped
    raw_out[0, :, 5] = [500.0, 500.0, 40.0, 40.0, 0.14, 0.0]

    model_path = write_constant_yolo_model(tmp_path / "uncertain.onnx", raw_out, input_size=640)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=640,
            confidence_threshold=0.5,
            iou_threshold=0.45,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    frame = _make_frame(np.zeros((640, 640, 3), dtype=np.uint8))

    baseline_primary = detector.detect(frame)
    primary, uncertain = detector.detect_with_uncertain(frame, uncertain_min_confidence=0.15)

    assert primary == baseline_primary
    assert [(d.label, round(d.confidence, 4)) for d in primary] == [("bird", 0.85)]
    assert [(d.label, round(d.confidence, 4)) for d in uncertain] == [
        ("bird", 0.25),
        ("person", 0.20),
    ]


@pytest.mark.parametrize(
    "bad_floor",
    [-0.01, 0.5, 0.8, 1.0, float("nan"), float("inf"), True, False],
)
def test_onnx_detector_detect_with_uncertain_rejects_invalid_floor(
    tmp_path: Path,
    bad_floor: float | bool,
) -> None:
    raw_out = np.zeros((1, 6, 1), dtype=np.float32)
    model_path = write_constant_yolo_model(tmp_path / "bad_floor.onnx", raw_out, input_size=64)
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=64,
            confidence_threshold=0.5,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    frame = _make_frame(np.zeros((64, 64, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="uncertain_min_confidence"):
        detector.detect_with_uncertain(frame, uncertain_min_confidence=bad_floor)


@pytest.mark.parametrize("threshold", [0.35, 0.7, 0.9])
def test_onnx_detector_detect_with_uncertain_matches_detect_on_float32_boundaries(
    tmp_path: Path,
    threshold: float,
) -> None:
    raw_out = np.zeros((1, 6, 1), dtype=np.float32)
    raw_out[0, :, 0] = [32.0, 32.0, 20.0, 20.0, threshold, 0.0]
    model_path = write_constant_yolo_model(
        tmp_path / f"boundary_{threshold}.onnx",
        raw_out,
        input_size=64,
    )
    detector = OnnxYoloDetector(
        DetectorConfig(
            model_path=model_path,
            input_size=64,
            confidence_threshold=threshold,
            bird_class_ids={0: "bird"},
            veto_class_ids={1: "person"},
        )
    )
    frame = _make_frame(np.zeros((64, 64, 3), dtype=np.uint8))

    baseline_primary = detector.detect(frame)
    primary, uncertain = detector.detect_with_uncertain(frame, uncertain_min_confidence=0.1)

    assert len(baseline_primary) == 1
    assert primary == baseline_primary
    assert uncertain == ()

