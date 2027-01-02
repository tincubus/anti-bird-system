"""Tests for ONNX model validation, CPU latency benchmarking, and Safety Veto Recall Gate."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper
from typer.testing import CliRunner

from anti_bird.adapters.onnx_detector import OnnxYoloDetector
from anti_bird.cli import app
from anti_bird.config import AppConfig, DetectorConfig, load_config
from anti_bird.domain import Detection, Frame
from anti_bird.model_validator import ModelValidationError, validate_model
from tests.onnx_helpers import save_model, write_constant_yolo_model

_BASE_CONFIG_YAML = """
protected_zone:
  vertices:
    - { x: 0, y: 0 }
    - { x: 100, y: 0 }
    - { x: 100, y: 100 }
    - { x: 0, y: 100 }
confirmed_presence:
  min_detections: 2
  window_seconds: 5.0
active_window:
  start: "00:00"
  end: "00:00"
cooldown_seconds: 60.0
max_activations_per_hour: 5
pulse:
  min_on_seconds: 3.0
  max_on_seconds: 5.0
  min_off_seconds: 3.0
  max_off_seconds: 4.5
  min_segments: 1
  max_segments: 2
detector:
  input_size: 64
  confidence_threshold: 0.5
  iou_threshold: 0.45
  bird_class_ids:
    0: bird
  veto_class_ids:
    1: person
    2: cat
safety_veto:
  enabled: true
  veto_labels:
    - person
    - cat
""".lstrip()


def _write_config(tmp_path: Path, content: str = _BASE_CONFIG_YAML) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(content, encoding="utf-8")
    return cfg


def _load_app_config(tmp_path: Path, content: str = _BASE_CONFIG_YAML) -> AppConfig:
    return load_config(_write_config(tmp_path, content))


def _write_image(path: Path, value: int = 0, *, width: int = 64, height: int = 64) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)
    return path


def _write_label(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_typed_output_yolo_model(
    path: Path,
    output_array: NDArray[Any],
    *,
    output_type: int,
    input_size: int = 64,
) -> Path:
    output_f32 = np.asarray(output_array, dtype=np.float32)
    initializers = [
        numpy_helper.from_array(output_f32, name="const_out"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="zero"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["images"], ["img_max"], keepdims=0),
        helper.make_node("Mul", ["img_max", "zero"], ["zero_term"]),
        helper.make_node("Add", ["const_out", "zero_term"], ["out_f32"]),
        helper.make_node("Cast", ["out_f32"], ["output0"], to=output_type),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="typed_output_yolo",
        inputs=[
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, [1, 3, input_size, input_size]
            )
        ],
        outputs=[helper.make_tensor_value_info("output0", output_type, list(output_f32.shape))],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return save_model(model, path)


def _write_threshold_switched_yolo_model(
    path: Path,
    bright_output: NDArray[np.float32],
    dark_output: NDArray[np.float32],
    *,
    input_size: int = 64,
    threshold: float = 0.5,
) -> Path:
    """Build a real ONNX model returning bright_output when max(images) > threshold else dark."""
    bright_f32 = np.asarray(bright_output, dtype=np.float32)
    dark_f32 = np.asarray(dark_output, dtype=np.float32)
    assert bright_f32.shape == dark_f32.shape
    initializers = [
        numpy_helper.from_array(bright_f32, name="bright_out"),
        numpy_helper.from_array(dark_f32, name="dark_out"),
        numpy_helper.from_array(np.array(threshold, dtype=np.float32), name="thresh"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["images"], ["img_max"], keepdims=0),
        helper.make_node("Greater", ["img_max", "thresh"], ["is_bright"]),
        helper.make_node("Where", ["is_bright", "bright_out", "dark_out"], ["output0"]),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="switched_yolo",
        inputs=[
            helper.make_tensor_value_info(
                "images", TensorProto.FLOAT, [1, 3, input_size, input_size]
            )
        ],
        outputs=[
            helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(bright_f32.shape))
        ],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return save_model(model, path)


def _write_veto_recall_fixture(tmp_path: Path, model_name: str) -> tuple[Path, Path]:
    """Create a real ONNX model detecting person on bright image and missing on dark image."""
    bright = np.zeros((1, 7, 1), dtype=np.float32)
    bright[0, :, 0] = [32.0, 32.0, 32.0, 32.0, 0.0, 0.95, 0.0]
    dark = np.zeros((1, 7, 1), dtype=np.float32)
    model_path = _write_threshold_switched_yolo_model(tmp_path / model_name, bright, dark)

    val_dir = tmp_path / "val"
    _write_image(val_dir / "img1.png", value=200)
    _write_label(val_dir / "img1.txt", "1 0.5 0.5 0.5 0.5\n")
    _write_image(val_dir / "img2.png", value=40)
    _write_label(val_dir / "img2.txt", "1 0.5 0.5 0.5 0.5\n")
    return model_path, val_dir


def test_validate_model_accepts_canonical_and_transposed_layouts(tmp_path: Path) -> None:
    cfg = _load_app_config(tmp_path)
    # Canonical (1, 4+C=7, N=4)
    canonical_path = write_constant_yolo_model(
        tmp_path / "canonical.onnx",
        np.zeros((1, 7, 4), dtype=np.float32),
        input_size=64,
    )
    canonical_report = validate_model(cfg, canonical_path, warmup=1, benchmark_runs=2)
    assert canonical_report.passed is True
    assert canonical_report.contract.providers == ("CPUExecutionProvider",)
    assert canonical_report.contract.input_type == "tensor(float)"
    assert canonical_report.contract.input_shape == (1, 3, 64, 64)
    assert canonical_report.contract.output_shape == (1, 7, 4)
    assert canonical_report.contract.output_layout == "canonical"
    assert canonical_report.bird_class_ids == {0: "bird"}
    assert canonical_report.veto_class_ids == {1: "person", 2: "cat"}
    with pytest.raises(TypeError):
        canonical_report.bird_class_ids[9] = "x"  # type: ignore[index]

    # Transposed (1, N=4, 4+C=7)
    transposed_path = write_constant_yolo_model(
        tmp_path / "transposed.onnx",
        np.zeros((1, 4, 7), dtype=np.float32),
        input_size=64,
    )
    transposed_report = validate_model(cfg, transposed_path, warmup=1, benchmark_runs=2)
    assert transposed_report.passed is True
    assert transposed_report.contract.output_shape == (1, 4, 7)
    assert transposed_report.contract.output_layout == "transposed"

    # COCO-sized transposed fixture (1, N=5, 4+C=84) remains valid even with max_class_id=16.
    coco_transposed_path = write_constant_yolo_model(
        tmp_path / "coco_transposed.onnx",
        np.zeros((1, 5, 84), dtype=np.float32),
        input_size=64,
    )
    coco_cfg = cfg.model_copy(
        update={
            "detector": DetectorConfig(
                input_size=64,
                bird_class_ids={14: "bird"},
                veto_class_ids={0: "person", 15: "cat", 16: "dog"},
            ),
            "safety_veto": cfg.safety_veto.model_copy(
                update={"veto_labels": ("person", "cat", "dog")}
            ),
        }
    )
    coco_report = validate_model(coco_cfg, coco_transposed_path, warmup=0, benchmark_runs=1)
    assert coco_report.contract.output_layout == "transposed"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"input_type": TensorProto.DOUBLE}, "float32"),
        ({"input_shape": [1, 3, 64]}, "4D NCHW"),
        ({"input_shape": [2, 3, 64, 64]}, "batch"),
        ({"input_shape": [1, 3, 32, 32]}, "height"),
        ({"extra_output": True}, "one output tensor"),
    ],
)
def test_validate_model_rejects_invalid_onnx_io_contract(
    tmp_path: Path,
    kwargs: dict[str, object],
    match: str,
) -> None:
    cfg = _load_app_config(tmp_path)
    model_path = write_constant_yolo_model(
        tmp_path / "bad.onnx",
        np.zeros((1, 7, 4), dtype=np.float32),
        input_size=64,
        **kwargs,  # type: ignore[arg-type]
    )

    with pytest.raises(ModelValidationError, match=match):
        validate_model(cfg, model_path)


@pytest.mark.parametrize("output_type", [TensorProto.DOUBLE, TensorProto.INT64])
def test_validate_model_rejects_non_float32_output_dtype(
    tmp_path: Path,
    output_type: int,
) -> None:
    cfg = _load_app_config(tmp_path)
    model_path = _write_typed_output_yolo_model(
        tmp_path / "bad_out_dtype.onnx",
        np.zeros((1, 7, 4), dtype=np.float32),
        output_type=output_type,
        input_size=64,
    )

    with pytest.raises(ModelValidationError, match="float32"):
        validate_model(cfg, model_path)


def test_validate_model_rejects_non_finite_output_and_out_of_bounds_classes(
    tmp_path: Path,
) -> None:
    cfg = _load_app_config(tmp_path)

    nan_out = np.zeros((1, 7, 2), dtype=np.float32)
    nan_out[0, 4, 0] = np.nan
    nan_path = write_constant_yolo_model(tmp_path / "nan.onnx", nan_out, input_size=64)
    with pytest.raises(ModelValidationError, match="non-finite"):
        validate_model(cfg, nan_path)

    bad_rank_path = write_constant_yolo_model(
        tmp_path / "rank2.onnx",
        np.zeros((1, 7), dtype=np.float32),
        input_size=64,
    )
    with pytest.raises(ModelValidationError, match=r"\(1, 4\+C, N\)"):
        validate_model(cfg, bad_rank_path)

    # Only 6 features (max valid class_id is 1); bird class_id 2 is out of range.
    small_path = write_constant_yolo_model(
        tmp_path / "small.onnx",
        np.zeros((1, 6, 2), dtype=np.float32),
        input_size=64,
    )
    bird_oob_cfg = cfg.model_copy(
        update={
            "detector": DetectorConfig(
                input_size=64,
                bird_class_ids={2: "bird"},
                veto_class_ids={0: "person"},
            )
        }
    )
    with pytest.raises(ModelValidationError, match="out of range"):
        validate_model(bird_oob_cfg, small_path)

    # Veto class_id 2 is out of range.
    with pytest.raises(ModelValidationError, match="out of range"):
        validate_model(cfg, small_path)

    # Realistic canonical AND transposed models with too few features and many anchors must NOT
    # silently flip layout and pass.
    for shape, expected_layout in [
        ((1, 6, 8400), "appears to be canonical.*class"),
        ((1, 5, 525), "appears to be canonical.*class"),
        ((1, 3, 8400), r"appears to be canonical.*with only 3 feature\(s\)"),
        ((1, 8400, 6), "appears to be transposed.*class"),
        ((1, 525, 5), "appears to be transposed.*class"),
        ((1, 8400, 3), r"appears to be transposed.*with only 3 feature\(s\)"),
    ]:
        oob_path = write_constant_yolo_model(
            tmp_path / f"oob_{shape[1]}x{shape[2]}.onnx",
            np.zeros(shape, dtype=np.float32),
            input_size=64,
        )
        with pytest.raises(ModelValidationError, match=expected_layout):
            validate_model(cfg, oob_path, warmup=0, benchmark_runs=1)

    # Missing model file with embedded URL secrets must redact secrets even after Path
    # collapses "//" to "/" (including query, matrix, fragment, and "/" in userinfo).
    for raw_url, secret in [
        ("rtsp://myuser:super-secret@192.168.1.5/model.onnx", "super-secret"),
        ("rtsp://user:sec'ret@10.0.0.1/m.onnx", "ret"),
        ("https://example.com/m.onnx?token=secret123", "secret123"),
        ("https://example.com/m.onnx?api_key=secret456&x=1", "secret456"),
        ("https://example.com/m.onnx;sessionid=secret789", "secret789"),
        ("https://example.com/m.onnx#secretfrag", "secretfrag"),
        ("s3://bucket/key?X-Amz-Signature=REAL_SIG&token=tok999", "REAL_SIG"),
        ("https://example.com/m.onnx?X-Amz-Credential=mycred&X-Amz-Security-Token=mysec", "mycred"),
        ("https://example.com/m.onnx?client_secret=mycs", "mycs"),
        ("rtsp://user:pa/ss@10.0.0.1/m.onnx", "pa/ss"),
        ("file:///tmp/user:filesecret@host/m.onnx", "filesecret"),
    ]:
        with pytest.raises(ModelValidationError, match="not found") as exc_info:
            validate_model(cfg, Path(raw_url))
        assert secret not in str(exc_info.value), f"Leaked {secret!r} from {raw_url!r}"
        assert exc_info.value.__cause__ is None


def test_validate_model_enforces_app_config_label_checks_when_model_path_omitted(
    tmp_path: Path,
) -> None:
    model_path = write_constant_yolo_model(
        tmp_path / "model.onnx",
        np.zeros((1, 7, 4), dtype=np.float32),
        input_size=64,
    )
    disjoint_veto_yaml = _BASE_CONFIG_YAML.replace("    - person\n    - cat\n", "    - dog\n")
    disjoint_veto_cfg = _load_app_config(tmp_path, disjoint_veto_yaml)
    assert disjoint_veto_cfg.detector.model_path is None
    with pytest.raises(ModelValidationError, match="safety_veto.veto_labels"):
        validate_model(disjoint_veto_cfg, model_path, warmup=0, benchmark_runs=1)

    empty_veto_yaml = _BASE_CONFIG_YAML.replace(
        "  veto_class_ids:\n    1: person\n    2: cat\n",
        "  veto_class_ids: {}\n",
    )
    empty_veto_cfg = _load_app_config(tmp_path, empty_veto_yaml)
    with pytest.raises(ModelValidationError, match="safety_veto.veto_labels"):
        validate_model(empty_veto_cfg, model_path, warmup=0, benchmark_runs=1)


def test_cli_validate_model_reports_contract_pass_and_failure(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    good_path = write_constant_yolo_model(
        tmp_path / "good.onnx",
        np.zeros((1, 7, 4), dtype=np.float32),
        input_size=64,
    )
    bad_path = write_constant_yolo_model(
        tmp_path / "bad_dtype.onnx",
        np.zeros((1, 7, 4), dtype=np.float32),
        input_size=64,
        input_type=TensorProto.DOUBLE,
    )

    ok_result = CliRunner().invoke(
        app,
        [
            "validate-model",
            "--config",
            str(cfg_path),
            "--model",
            str(good_path),
            "--warmup",
            "1",
            "--benchmark-runs",
            "2",
        ],
    )
    assert ok_result.exit_code == 0, ok_result.output
    assert "Contract: PASS" in ok_result.output
    assert "CPUExecutionProvider" in ok_result.output
    assert "tensor(float)" in ok_result.output
    assert "canonical" in ok_result.output
    assert "p50=" in ok_result.output
    assert "p95=" in ok_result.output

    bad_result = CliRunner().invoke(
        app,
        ["validate-model", "--config", str(cfg_path), "--model", str(bad_path)],
    )
    assert bad_result.exit_code == 1
    assert "float32" in bad_result.output


def test_validate_model_latency_excludes_warmup_and_computes_percentiles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _load_app_config(tmp_path)
    model_path = write_constant_yolo_model(
        tmp_path / "latency.onnx",
        np.zeros((1, 7, 4), dtype=np.float32),
        input_size=64,
    )
    real_detect = OnnxYoloDetector.detect
    detect_calls = 0

    def _counting_detect(self: OnnxYoloDetector, frame: Frame) -> tuple[Detection, ...]:
        nonlocal detect_calls
        detect_calls += 1
        return tuple(real_detect(self, frame))

    monkeypatch.setattr(OnnxYoloDetector, "detect", _counting_detect)

    # 5 benchmark runs with durations [10, 20, 30, 40, 100] ms (seconds pairs).
    ticks = iter([0.000, 0.010, 1.000, 1.020, 2.000, 2.030, 3.000, 3.040, 4.000, 4.100])
    monkeypatch.setattr("anti_bird.model_validator.time.perf_counter", lambda: next(ticks))

    report = validate_model(cfg, model_path, warmup=2, benchmark_runs=5)

    assert detect_calls == 7  # 2 unmeasured warm-up calls + 5 timed calls
    assert report.latency.warmup_runs == 2
    assert report.latency.benchmark_runs == 5
    # np.percentile([10, 20, 30, 40, 100], [50, 95]) == [30.0, 88.0]
    assert report.latency.p50_ms == pytest.approx(30.0)
    assert report.latency.p95_ms == pytest.approx(88.0)


@pytest.mark.parametrize(
    ("warmup", "benchmark_runs"),
    [
        (-1, 2),
        (True, 2),
        (0, 0),
        (0, -3),
        (0, False),
    ],
)
def test_validate_model_rejects_invalid_benchmark_parameters(
    tmp_path: Path,
    warmup: int,
    benchmark_runs: int,
) -> None:
    cfg = _load_app_config(tmp_path)
    model_path = write_constant_yolo_model(
        tmp_path / "params.onnx",
        np.zeros((1, 7, 4), dtype=np.float32),
        input_size=64,
    )

    with pytest.raises(ModelValidationError):
        validate_model(cfg, model_path, warmup=warmup, benchmark_runs=benchmark_runs)


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--warmup", "-1"],
        ["--benchmark-runs", "0"],
        ["--min-veto-recall", "-0.1"],
        ["--min-veto-recall", "1.1"],
        ["--min-veto-recall", "nan"],
        ["--min-veto-recall", "inf"],
    ],
)
def test_cli_validate_model_rejects_invalid_numeric_flags(
    tmp_path: Path,
    cli_args: list[str],
) -> None:
    cfg_path = _write_config(tmp_path)
    model_path = write_constant_yolo_model(
        tmp_path / "flags.onnx",
        np.zeros((1, 7, 4), dtype=np.float32),
        input_size=64,
    )

    result = CliRunner().invoke(
        app,
        ["validate-model", "--config", str(cfg_path), "--model", str(model_path), *cli_args],
    )

    assert result.exit_code == 1
    assert "error:" in result.output.lower()


@pytest.mark.parametrize("layout", ["images_val", "images_flat", "flat"])
def test_validate_model_discovers_all_supported_yolo_layouts(
    tmp_path: Path,
    layout: str,
) -> None:
    cfg = _load_app_config(tmp_path)
    # 64x64 image -> bird (class 0) box at [16, 16, 48, 48] => cx=32, cy=32, w=32, h=32
    out = np.zeros((1, 7, 1), dtype=np.float32)
    out[0, :, 0] = [32.0, 32.0, 32.0, 32.0, 0.9, 0.0, 0.0]
    model_path = write_constant_yolo_model(tmp_path / "model.onnx", out, input_size=64)

    val_dir = tmp_path / f"val_{layout}"
    if layout == "images_val":
        img_dir, lbl_dir = val_dir / "images" / "val", val_dir / "labels" / "val"
    elif layout == "images_flat":
        img_dir, lbl_dir = val_dir / "images", val_dir / "labels"
    else:
        img_dir, lbl_dir = val_dir, val_dir

    _write_image(img_dir / "frame1.jpg", value=20)
    _write_label(lbl_dir / "frame1.txt", "0 0.5 0.5 0.5 0.5\n")
    # Background / hard-negative image with missing .txt (0 GT boxes)
    _write_image(img_dir / "bg_missing.png", value=40)
    # Background image with empty/whitespace .txt and an unconfigured class ID (class 99)
    _write_image(img_dir / "bg_other.jpeg", value=60)
    _write_label(lbl_dir / "bg_other.txt", "\n99 0.5 0.5 0.2 0.2\n")
    # .bmp matches local_media_source.SUPPORTED_IMAGE_EXTENSIONS
    _write_image(img_dir / "bg_bmp.bmp", value=80)

    report = validate_model(
        cfg,
        model_path,
        val_dir=val_dir,
        warmup=0,
        benchmark_runs=1,
    )

    assert report.evaluation is not None
    assert report.evaluation.images_evaluated == 4
    by_label = {m.label: m for m in report.evaluation.class_metrics}
    assert by_label["bird"].gt_count == 1
    assert by_label["bird"].tp == 1
    # Constant model also predicts the bird box on all three background images -> 3 FP.
    assert by_label["bird"].fp == 3
    assert by_label["bird"].fn == 0


def test_validate_model_clamps_edge_yolo_boxes_and_rejects_bad_datasets(tmp_path: Path) -> None:
    cfg = _load_app_config(tmp_path)
    # 64x64 image, box clamped from [-6.4, 16, 19.2, 48] -> [0, 16, 19.2, 48]
    # cx=9.6, cy=32, w=19.2, h=32 matches perfectly.
    out = np.zeros((1, 7, 1), dtype=np.float32)
    out[0, :, 0] = [9.6, 32.0, 19.2, 32.0, 0.9, 0.0, 0.0]
    model_path = write_constant_yolo_model(tmp_path / "edge.onnx", out, input_size=64)

    edge_dir = tmp_path / "edge_val"
    _write_image(edge_dir / "edge.png")
    _write_label(edge_dir / "edge.txt", "0 0.1 0.5 0.4 0.5\n")
    report = validate_model(cfg, model_path, val_dir=edge_dir, warmup=0, benchmark_runs=1)
    assert report.evaluation is not None
    by_label = {m.label: m for m in report.evaluation.class_metrics}
    assert by_label["bird"].tp == 1
    assert by_label["bird"].fp == 0

    # Missing directory
    with pytest.raises(ModelValidationError, match="not found"):
        validate_model(cfg, model_path, val_dir=tmp_path / "nope", warmup=0, benchmark_runs=1)

    # Not a directory
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(ModelValidationError, match="not a directory"):
        validate_model(cfg, model_path, val_dir=file_path, warmup=0, benchmark_runs=1)

    # Empty directory
    empty_dir = tmp_path / "empty_val"
    empty_dir.mkdir()
    with pytest.raises(ModelValidationError, match="No validation images"):
        validate_model(cfg, model_path, val_dir=empty_dir, warmup=0, benchmark_runs=1)

    # Broken images/val without labels/val
    broken_val = tmp_path / "broken_val"
    _write_image(broken_val / "images" / "val" / "a.jpg")
    with pytest.raises(ModelValidationError, match="labels"):
        validate_model(cfg, model_path, val_dir=broken_val, warmup=0, benchmark_runs=1)

    # Orphan labels/val without images/val
    orphan_lbl = tmp_path / "orphan_lbl"
    _write_label(orphan_lbl / "labels" / "val" / "a.txt", "")
    with pytest.raises(ModelValidationError, match="images/val"):
        validate_model(cfg, model_path, val_dir=orphan_lbl, warmup=0, benchmark_runs=1)

    # Duplicate stem collision
    dup_dir = tmp_path / "dup_val"
    _write_image(dup_dir / "same.jpg")
    _write_image(dup_dir / "same.png")
    with pytest.raises(ModelValidationError, match="Duplicate image stem"):
        validate_model(cfg, model_path, val_dir=dup_dir, warmup=0, benchmark_runs=1)

    # Corrupt image
    corrupt_dir = tmp_path / "corrupt_val"
    corrupt_dir.mkdir()
    (corrupt_dir / "bad.jpg").write_bytes(b"not-a-jpeg")
    with pytest.raises(ModelValidationError, match="Unable to read"):
        validate_model(cfg, model_path, val_dir=corrupt_dir, warmup=0, benchmark_runs=1)

    # Broken symlink for YOLO label file must fail loudly (never silently drop GT boxes)
    symlink_dir = tmp_path / "symlink_val"
    _write_image(symlink_dir / "img.jpg")
    (symlink_dir / "img.txt").symlink_to(tmp_path / "does_not_exist.txt")
    with pytest.raises(ModelValidationError, match="Broken symlink") as lbl_exc:
        validate_model(cfg, model_path, val_dir=symlink_dir, warmup=0, benchmark_runs=1)
    assert lbl_exc.value.__cause__ is None

    # Broken symlink for a validation image alongside a valid image must fail loudly too
    img_symlink_dir = tmp_path / "img_symlink_val"
    _write_image(img_symlink_dir / "ok.jpg")
    (img_symlink_dir / "missing.jpg").symlink_to(tmp_path / "missing_target.jpg")
    with pytest.raises(ModelValidationError, match="Broken symlink") as img_exc:
        validate_model(cfg, model_path, val_dir=img_symlink_dir, warmup=0, benchmark_runs=1)
    assert img_exc.value.__cause__ is None


@pytest.mark.parametrize(
    "bad_line",
    [
        "0 0.5 0.5 0.2",
        "0 0.5 0.5 0.2 0.2 0.9",
        "-1 0.5 0.5 0.2 0.2",
        "0.0 0.5 0.5 0.2 0.2",
        "bird 0.5 0.5 0.2 0.2",
        "0 nan 0.5 0.2 0.2",
        "0 1.2 0.5 0.2 0.2",
        "0 0.5 -0.1 0.2 0.2",
        "0 0.5 0.5 0.0 0.2",
        "0 0.5 0.5 0.2 1.5",
    ],
)
def test_validate_model_rejects_malformed_yolo_label_lines(
    tmp_path: Path,
    bad_line: str,
) -> None:
    cfg = _load_app_config(tmp_path)
    model_path = write_constant_yolo_model(
        tmp_path / "lbl.onnx",
        np.zeros((1, 7, 1), dtype=np.float32),
        input_size=64,
    )
    val_dir = tmp_path / "bad_lbl_val"
    _write_image(val_dir / "img.jpg")
    _write_label(val_dir / "img.txt", f"{bad_line}\n")

    with pytest.raises(ModelValidationError, match="Malformed YOLO label"):
        validate_model(cfg, model_path, val_dir=val_dir, warmup=0, benchmark_runs=1)


def test_validate_model_computes_exact_prf1_with_iou_boundary_and_duplicate_fp(
    tmp_path: Path,
) -> None:
    # Set iou_threshold=1.0 so NMS does not suppress duplicate slightly-shifted predictions
    # before the evaluator's one-to-one IoU 0.5 matching sees them.
    cfg = _load_app_config(
        tmp_path,
        _BASE_CONFIG_YAML.replace("iou_threshold: 0.45", "iou_threshold: 1.0"),
    )
    # 64x64 image (scale=1, pad=0).
    # Image 1 (bright=200):
    #   GT bird: [0, 0, 20, 20] (cx=10, cy=10, w=20, h=20)
    #   Pred bird #1 (conf=0.95): [0, 0, 20, 20] -> IoU 1.0 -> TP
    #   Pred bird #2 (conf=0.80): [2, 0, 22, 20] -> IoU 18/22 ~= 0.818 >= 0.5, GT taken -> FP
    #   GT person: [30, 30, 50, 50] (cx=40, cy=40, w=20, h=20)
    #   Pred person (conf=0.90): [30, 30, 50, 50] -> IoU 1.0 -> TP
    bright = np.zeros((1, 7, 3), dtype=np.float32)
    bright[0, :, 0] = [10.0, 10.0, 20.0, 20.0, 0.95, 0.0, 0.0]
    bright[0, :, 1] = [12.0, 10.0, 20.0, 20.0, 0.80, 0.0, 0.0]
    bright[0, :, 2] = [40.0, 40.0, 20.0, 20.0, 0.0, 0.90, 0.0]

    # Image 2 (dark=40):
    #   GT bird: [0, 0, 20, 20] (cx=10, cy=10, w=20, h=20)
    #   Pred bird (conf=0.90): [7, 0, 27, 20] -> inter 13*20=260, union 540 -> IoU 0.481 < 0.5
    #     => FP (1) and FN (1)
    #   GT person: none, Pred person: none
    #   GT cat: none, Pred cat: none (zero denominator safety!)
    dark = np.zeros((1, 7, 3), dtype=np.float32)
    dark[0, :, 0] = [17.0, 10.0, 20.0, 20.0, 0.90, 0.0, 0.0]

    model_path = _write_threshold_switched_yolo_model(tmp_path / "metrics.onnx", bright, dark)
    val_dir = tmp_path / "val"
    _write_image(val_dir / "images" / "val" / "img1.png", value=200)
    _write_label(
        val_dir / "labels" / "val" / "img1.txt",
        f"0 {10/64:.8f} {10/64:.8f} {20/64:.8f} {20/64:.8f}\n"
        f"1 {40/64:.8f} {40/64:.8f} {20/64:.8f} {20/64:.8f}\n",
    )
    _write_image(val_dir / "images" / "val" / "img2.png", value=40)
    _write_label(
        val_dir / "labels" / "val" / "img2.txt",
        f"0 {10/64:.8f} {10/64:.8f} {20/64:.8f} {20/64:.8f}\n",
    )

    report = validate_model(cfg, model_path, val_dir=val_dir, warmup=0, benchmark_runs=1)
    assert report.evaluation is not None
    by_label = {m.label: m for m in report.evaluation.class_metrics}

    bird = by_label["bird"]
    # bird: tp=1, fp=2, fn=1, gt=2 -> P=1/3, R=1/2, F1=2*(1/3)*(1/2)/(5/6)=2/5=0.4
    assert (bird.tp, bird.fp, bird.fn, bird.gt_count) == (1, 2, 1, 2)
    assert bird.precision == pytest.approx(1.0 / 3.0)
    assert bird.recall == pytest.approx(0.5)
    assert bird.f1 == pytest.approx(0.4)

    person = by_label["person"]
    assert (person.tp, person.fp, person.fn, person.gt_count) == (1, 0, 0, 1)
    assert person.precision == pytest.approx(1.0)
    assert person.recall == pytest.approx(1.0)
    assert person.f1 == pytest.approx(1.0)

    cat = by_label["cat"]
    assert (cat.tp, cat.fp, cat.fn, cat.gt_count) == (0, 0, 0, 0)
    assert cat.precision == 0.0
    assert cat.recall == 0.0
    assert cat.f1 == 0.0


def test_validate_model_matches_at_exact_iou_0_5_boundary(tmp_path: Path) -> None:
    cfg = _load_app_config(tmp_path)
    # GT: [0, 0, 30, 20] (area=600)
    # Pred: [10, 0, 40, 20] (area=600) -> inter=20*20=400, union=800 -> IoU=0.5 exactly!
    out = np.zeros((1, 7, 1), dtype=np.float32)
    out[0, :, 0] = [25.0, 10.0, 30.0, 20.0, 0.9, 0.0, 0.0]
    model_path = write_constant_yolo_model(tmp_path / "exact_iou.onnx", out, input_size=64)

    val_dir = tmp_path / "val"
    _write_image(val_dir / "img.png")
    _write_label(val_dir / "img.txt", f"0 {15/64:.8f} {10/64:.8f} {30/64:.8f} {20/64:.8f}\n")

    report = validate_model(cfg, model_path, val_dir=val_dir, warmup=0, benchmark_runs=1)
    assert report.evaluation is not None
    bird = {m.label: m for m in report.evaluation.class_metrics}["bird"]
    assert (bird.tp, bird.fp, bird.fn) == (1, 0, 0)


def test_cli_validate_model_prints_per_class_metrics_table(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    out = np.zeros((1, 7, 1), dtype=np.float32)
    out[0, :, 0] = [32.0, 32.0, 32.0, 32.0, 0.9, 0.0, 0.0]
    model_path = write_constant_yolo_model(tmp_path / "table.onnx", out, input_size=64)
    val_dir = tmp_path / "val"
    _write_image(val_dir / "img.jpg")
    _write_label(val_dir / "img.txt", "0 0.5 0.5 0.5 0.5\n")

    result = CliRunner().invoke(
        app,
        [
            "validate-model",
            "--config",
            str(cfg_path),
            "--model",
            str(model_path),
            "--val-dir",
            str(val_dir),
            "--warmup",
            "0",
            "--benchmark-runs",
            "1",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Precision" in result.output
    assert "Recall" in result.output
    assert "F1" in result.output
    assert "bird" in result.output
    assert "person" in result.output
    assert "1.000" in result.output
    assert "n/a" in result.output


def test_cli_validate_model_safety_veto_recall_gate_fails_and_names_class(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    model_path, val_dir = _write_veto_recall_fixture(tmp_path, "veto_fail.onnx")

    result = CliRunner().invoke(
        app,
        [
            "validate-model",
            "--config",
            str(cfg_path),
            "--model",
            str(model_path),
            "--val-dir",
            str(val_dir),
            "--warmup",
            "0",
            "--benchmark-runs",
            "1",
        ],
    )

    assert result.exit_code == 1, result.output
    assert "Safety Veto Recall Gate FAILED" in result.output
    assert "person" in result.output
    assert "0.500" in result.output
    assert "0.900" in result.output
    assert "- cat:" not in result.output


def test_validate_model_veto_recall_gate_boundary_zero_gt_and_narrowed_labels(
    tmp_path: Path,
) -> None:
    model_path, val_dir = _write_veto_recall_fixture(tmp_path, "veto_ok.onnx")
    cfg_path = _write_config(tmp_path)

    exact_result = CliRunner().invoke(
        app,
        [
            "validate-model",
            "--config",
            str(cfg_path),
            "--model",
            str(model_path),
            "--val-dir",
            str(val_dir),
            "--min-veto-recall",
            "0.5",
            "--warmup",
            "0",
            "--benchmark-runs",
            "1",
        ],
    )
    assert exact_result.exit_code == 0, exact_result.output
    assert "Safety Veto Recall Gate: PASS" in exact_result.output

    # Narrow safety_veto.veto_labels to ["cat"] only: person (recall 0.5 < 0.9) is NOT gated
    # and must still be displayed with role "veto (ungated)", never "bird".
    narrow_yaml = _BASE_CONFIG_YAML.replace("    - person\n    - cat\n", "    - cat\n")
    narrow_cfg_path = _write_config(tmp_path, narrow_yaml)
    narrow_cfg = load_config(narrow_cfg_path)
    narrow_report = validate_model(
        narrow_cfg,
        model_path,
        val_dir=val_dir,
        min_veto_recall=0.9,
        warmup=0,
        benchmark_runs=1,
    )
    assert narrow_report.passed is True
    assert narrow_report.evaluation is not None
    assert narrow_report.evaluation.veto_failures == ()
    by_label = {m.label: m for m in narrow_report.evaluation.class_metrics}
    assert by_label["person"].role == "veto"
    assert by_label["person"].is_gated is False
    assert by_label["person"].recall == pytest.approx(0.5)
    assert by_label["cat"].role == "veto"
    assert by_label["cat"].is_gated is True
    assert by_label["cat"].gt_count == 0

    narrow_cli = CliRunner().invoke(
        app,
        [
            "validate-model",
            "--config",
            str(narrow_cfg_path),
            "--model",
            str(model_path),
            "--val-dir",
            str(val_dir),
            "--min-veto-recall",
            "0.9",
            "--warmup",
            "0",
            "--benchmark-runs",
            "1",
        ],
    )
    assert narrow_cli.exit_code == 0, narrow_cli.output
    assert "veto (ungated)" in narrow_cli.output
    assert "(ungated: person)" in narrow_cli.output


def test_validate_model_cli_never_imports_torch_or_ultralytics(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path)
    model_path = write_constant_yolo_model(
        tmp_path / "clean.onnx",
        np.zeros((1, 7, 2), dtype=np.float32),
        input_size=64,
    )
    val_dir = tmp_path / "val"
    _write_image(val_dir / "img.png")
    _write_label(val_dir / "img.txt", "")

    code = (
        "import sys; "
        "from typer.testing import CliRunner; "
        "from anti_bird.cli import app; "
        "res = CliRunner().invoke(app, ["
        f"'validate-model', '--config', {str(cfg_path)!r}, "
        f"'--model', {str(model_path)!r}, "
        f"'--val-dir', {str(val_dir)!r}, "
        "'--warmup', '0', '--benchmark-runs', '1']); "
        "assert res.exit_code == 0, res.output; "
        "forbidden = [m for m in ('torch', 'ultralytics') if m in sys.modules]; "
        "assert not forbidden, f'Forbidden modules imported: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_cli_validate_model_redacts_urls_and_handles_zero_gated_or_zero_gt_states(
    tmp_path: Path,
) -> None:
    model_path, val_dir = _write_veto_recall_fixture(tmp_path, "gate_states.onnx")
    cfg_path = _write_config(tmp_path)

    # Uncredentialed, credentialed, and single-slash URLs must be rejected loudly as URLs.
    for url_arg in [
        "rtsp://camuser:top-secret@192.168.1.9/model.onnx",
        "rtsp:/camuser:top-secret@192.168.1.9/model.onnx",
        "rtsp:/camuser:pa ss@192.168.1.9/model.onnx",
        "https://example.com/model.onnx",
        "https:/example.com/model.onnx?token=top-secret",
    ]:
        bad_model = CliRunner().invoke(
            app,
            ["validate-model", "--config", str(cfg_path), "--model", url_arg],
        )
        assert bad_model.exit_code == 1
        assert "must be a local path, not a URL" in bad_model.output
        assert "top-secret" not in bad_model.output
        assert "camuser" not in bad_model.output
        assert "ss@" not in bad_model.output

    bad_val = CliRunner().invoke(
        app,
        [
            "validate-model",
            "--config",
            str(cfg_path),
            "--model",
            str(model_path),
            "--val-dir",
            "rtsp://camuser:top-secret@192.168.1.9/val",
        ],
    )
    assert bad_val.exit_code == 1
    assert "must be a local path, not a URL" in bad_val.output
    assert "top-secret" not in bad_val.output
    assert "camuser" not in bad_val.output

    # safety_veto.enabled: false with overlapping veto_labels still gates fail-safely.
    disabled_overlap_cfg = tmp_path / "disabled_overlap.yaml"
    disabled_overlap_cfg.write_text(
        _BASE_CONFIG_YAML.replace("enabled: true", "enabled: false"),
        encoding="utf-8",
    )
    disabled_fail = CliRunner().invoke(
        app,
        [
            "validate-model",
            "--config",
            str(disabled_overlap_cfg),
            "--model",
            str(model_path),
            "--val-dir",
            str(val_dir),
            "--warmup",
            "0",
            "--benchmark-runs",
            "1",
        ],
    )
    assert disabled_fail.exit_code == 1
    assert "person" in disabled_fail.output

    # safety_veto.enabled: false with empty veto_class_ids prints NOT ENFORCED instead of PASS.
    no_gated_yaml = _BASE_CONFIG_YAML.replace("enabled: true", "enabled: false").replace(
        "  veto_class_ids:\n    1: person\n    2: cat\n",
        "  veto_class_ids: {}\n",
    )
    no_gated_cfg = tmp_path / "no_gated.yaml"
    no_gated_cfg.write_text(no_gated_yaml, encoding="utf-8")
    bg_dir = tmp_path / "bg_only"
    _write_image(bg_dir / "bg.png")
    _write_label(bg_dir / "bg.txt", "")
    not_enforced = CliRunner().invoke(
        app,
        [
            "validate-model",
            "--config",
            str(no_gated_cfg),
            "--model",
            str(model_path),
            "--val-dir",
            str(bg_dir),
            "--warmup",
            "0",
            "--benchmark-runs",
            "1",
        ],
    )
    assert not_enforced.exit_code == 0, not_enforced.output
    assert "NOT ENFORCED" in not_enforced.output

    # Contract-only run with narrowed veto_labels also notes (ungated: person) in the header.
    narrow_cfg = tmp_path / "narrow.yaml"
    narrow_cfg.write_text(
        _BASE_CONFIG_YAML.replace("    - person\n    - cat\n", "    - cat\n"),
        encoding="utf-8",
    )
    contract_only_narrow = CliRunner().invoke(
        app,
        [
            "validate-model",
            "--config",
            str(narrow_cfg),
            "--model",
            str(model_path),
            "--warmup",
            "0",
            "--benchmark-runs",
            "1",
        ],
    )
    assert contract_only_narrow.exit_code == 0, contract_only_narrow.output
    assert "(ungated: person)" in contract_only_narrow.output

    # Gated classes configured, but 0 gated GT instances in dataset -> explicit PASS note.
    zero_gt_result = CliRunner().invoke(
        app,
        [
            "validate-model",
            "--config",
            str(cfg_path),
            "--model",
            str(model_path),
            "--val-dir",
            str(bg_dir),
            "--warmup",
            "0",
            "--benchmark-runs",
            "1",
        ],
    )
    assert zero_gt_result.exit_code == 0, zero_gt_result.output
    assert "0 gated class GT instances in dataset" in zero_gt_result.output
