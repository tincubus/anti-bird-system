from datetime import datetime, time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from anti_bird.config import format_validation_error, load_config
from anti_bird.domain import BoundingBox, Detection, Frame, Point, PulseSegment


def _valid_raw_config() -> dict[str, Any]:
    return {
        "protected_zone": {
            "vertices": [
                {"x": 10, "y": 20},
                {"x": 110, "y": 20},
                {"x": 110, "y": 120},
                {"x": 10, "y": 120},
            ]
        },
        "confirmed_presence": {"min_detections": 3, "window_seconds": 5.0},
        "active_window": {"start": "06:00", "end": "19:00"},
        "cooldown_seconds": 60.0,
        "max_activations_per_hour": 12,
        "pulse": {
            "min_on_seconds": 3.0,
            "max_on_seconds": 5.0,
            "min_off_seconds": 3.0,
            "max_off_seconds": 4.5,
            "min_segments": 1,
            "max_segments": 3,
        },
    }


def _write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_load_config_parses_valid_yaml(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        """
protected_zone:
  vertices:
    - { x: 10, y: 20 }
    - { x: 110, y: 20 }
    - { x: 110, y: 120 }
    - { x: 10, y: 120 }
confirmed_presence:
  min_detections: 3
  window_seconds: 5.0
active_window:
  start: "06:00"
  end: "19:00"
cooldown_seconds: 60.0
max_activations_per_hour: 12
pulse:
  min_on_seconds: 3.0
  max_on_seconds: 5.0
  min_off_seconds: 3.0
  max_off_seconds: 4.5
  min_segments: 1
  max_segments: 3
""".lstrip(),
        encoding="utf-8",
    )

    config = load_config(config_file)

    assert config.protected_zone.to_polygon().vertices == (
        Point(10.0, 20.0),
        Point(110.0, 20.0),
        Point(110.0, 120.0),
        Point(10.0, 120.0),
    )
    assert config.confirmed_presence.min_detections == 3
    assert config.confirmed_presence.window_seconds == 5.0
    assert config.active_window.start == time(6, 0)
    assert config.active_window.end == time(19, 0)
    assert config.cooldown_seconds == 60.0
    assert config.max_activations_per_hour == 12
    assert config.pulse.min_on_seconds == 3.0
    assert config.pulse.max_on_seconds == 5.0
    assert config.pulse.min_off_seconds == 3.0
    assert config.pulse.max_off_seconds == 4.5
    assert config.pulse.min_segments == 1
    assert config.pulse.max_segments == 3
    assert config.detector.bird_labels == ("bird",)
    assert config.safety_veto.enabled is True
    assert config.safety_veto.veto_labels == ("person", "cat", "dog")
    assert config.motion_gate.enabled is True
    assert config.motion_gate.diff_threshold == 20.0
    assert config.motion_gate.min_changed_ratio == 0.01
    assert config.motion_gate.heartbeat_seconds == 10.0
    assert config.motion_gate.blur_kernel_size == 5


@pytest.mark.parametrize(
    "forbidden_key",
    ["rtsp_password", "tapo_password", "password", "unknown_field"],
)
def test_load_config_rejects_secret_and_unknown_top_level_keys(
    tmp_path: Path,
    forbidden_key: str,
) -> None:
    raw = _valid_raw_config()
    raw[forbidden_key] = "secret"
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError, match=forbidden_key):
        load_config(config_file)


def test_load_config_rejects_nested_unknown_key(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {"bird_labels": ["bird"], "tapo_password": "secret"}
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError, match="tapo_password"):
        load_config(config_file)


def test_load_config_rejects_polygon_with_fewer_than_three_vertices(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["protected_zone"]["vertices"] = [{"x": 0, "y": 0}, {"x": 10, "y": 10}]
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError, match="vertices"):
        load_config(config_file)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_on_seconds", 2.9),
        ("min_off_seconds", 2.5),
        ("max_on_seconds", 2.0),
        ("max_off_seconds", 2.0),
        ("min_segments", 0),
        ("max_segments", 0),
    ],
)
def test_load_config_enforces_relay_safe_pulse_bounds(
    tmp_path: Path,
    field: str,
    value: float | int,
) -> None:
    raw = _valid_raw_config()
    raw["pulse"][field] = value
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError):
        load_config(config_file)


@pytest.mark.parametrize(
    ("min_field", "max_field", "min_val", "max_val"),
    [
        ("min_on_seconds", "max_on_seconds", 6.0, 4.0),
        ("min_off_seconds", "max_off_seconds", 5.0, 3.0),
        ("min_segments", "max_segments", 3, 2),
    ],
)
def test_load_config_rejects_inverted_pulse_bounds(
    tmp_path: Path,
    min_field: str,
    max_field: str,
    min_val: float | int,
    max_val: float | int,
) -> None:
    raw = _valid_raw_config()
    raw["pulse"][min_field] = min_val
    raw["pulse"][max_field] = max_val
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError, match=max_field):
        load_config(config_file)


def test_load_config_rejects_unquoted_yaml_sexagesimal_time(tmp_path: Path) -> None:
    config_file = tmp_path / "bad_time.yaml"
    dumped = yaml.safe_dump(_valid_raw_config())
    content = dumped.replace('"19:00"', "19:00").replace("'19:00'", "19:00")
    config_file.write_text(content, encoding="utf-8")

    with pytest.raises(ValidationError, match='quoted "HH:MM"'):
        load_config(config_file)


@pytest.mark.parametrize(
    "bad_time",
    ["25:00", "12:60", "6:00", "06:00:00", "06:00\n", "٠٦:٠٠", "morning"],
)
def test_load_config_rejects_invalid_active_window_time_strings(
    tmp_path: Path,
    bad_time: str,
) -> None:
    raw = _valid_raw_config()
    raw["active_window"]["start"] = bad_time
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError):
        load_config(config_file)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("confirmed_presence", "min_detections", 0),
        ("confirmed_presence", "window_seconds", 0.0),
        ("confirmed_presence", "window_seconds", float("inf")),
        ("confirmed_presence", "window_seconds", float("nan")),
        ("detector", "bird_labels", []),
        ("detector", "bird_labels", ["bird", "   "]),
    ],
)
def test_load_config_rejects_invalid_policy_and_detector_fields(
    tmp_path: Path,
    section: str,
    field: str,
    value: Any,
) -> None:
    raw = _valid_raw_config()
    raw.setdefault(section, {})[field] = value
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError):
        load_config(config_file)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("cooldown_seconds", -1.0),
        ("cooldown_seconds", float("inf")),
        ("cooldown_seconds", float("nan")),
        ("max_activations_per_hour", 0),
    ],
)
def test_load_config_rejects_invalid_rate_limits(
    tmp_path: Path,
    field: str,
    value: float | int,
) -> None:
    raw = _valid_raw_config()
    raw[field] = value
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError):
        load_config(config_file)


@pytest.mark.parametrize("bad_float", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize(
    "pulse_field",
    ["min_on_seconds", "max_on_seconds", "min_off_seconds", "max_off_seconds"],
)
def test_load_config_rejects_non_finite_pulse_floats(
    tmp_path: Path,
    pulse_field: str,
    bad_float: float,
) -> None:
    raw = _valid_raw_config()
    raw["pulse"][pulse_field] = bad_float
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError):
        load_config(config_file)


@pytest.mark.parametrize("bad_float", [float("inf"), float("-inf"), float("nan")])
@pytest.mark.parametrize("coord", ["x", "y"])
def test_load_config_rejects_non_finite_polygon_vertices(
    tmp_path: Path,
    coord: str,
    bad_float: float,
) -> None:
    raw = _valid_raw_config()
    raw["protected_zone"]["vertices"][0][coord] = bad_float
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError):
        load_config(config_file)


def test_load_config_rejects_yaml_literal_inf_and_nan(tmp_path: Path) -> None:
    for literal in (".inf", ".nan"):
        config_file = tmp_path / f"bad_{literal.strip('.')}.yaml"
        dumped = yaml.safe_dump(_valid_raw_config())
        content = dumped.replace("cooldown_seconds: 60.0", f"cooldown_seconds: {literal}")
        config_file.write_text(content, encoding="utf-8")
        with pytest.raises(ValidationError):
            load_config(config_file)


def test_domain_value_objects_reject_non_finite_floats() -> None:
    valid_box = BoundingBox(x1=0.0, y1=0.0, x2=10.0, y2=10.0)
    blank = np.zeros((2, 2, 3), dtype=np.uint8)
    now = datetime(2026, 12, 29, 10, 0, 0)

    for bad_float in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="finite"):
            Point(x=bad_float, y=0.0)
        with pytest.raises(ValueError, match="finite"):
            BoundingBox(x1=0.0, y1=0.0, x2=bad_float, y2=10.0)
        with pytest.raises(ValueError, match="finite"):
            PulseSegment(on_seconds=bad_float, off_seconds=3.0)
        with pytest.raises(ValueError, match="finite"):
            PulseSegment(on_seconds=3.0, off_seconds=bad_float)
        with pytest.raises(ValueError, match="finite"):
            Detection(label="bird", confidence=bad_float, box=valid_box)
        with pytest.raises(ValueError, match="finite"):
            Frame(image=blank, timestamp=now, monotonic_time=bad_float, sequence=0)


@pytest.mark.parametrize("bad_start", ["super-secret-value", "99:99"])
def test_format_validation_error_redacts_invalid_active_window_values(
    tmp_path: Path,
    bad_start: str,
) -> None:
    raw = _valid_raw_config()
    raw["active_window"]["start"] = bad_start
    config_file = _write_yaml(tmp_path / "bad.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    formatted = format_validation_error(exc_info.value)
    assert "active_window.start" in formatted
    assert bad_start not in formatted


def test_load_config_errors_on_missing_file_and_non_mapping_yaml(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")

    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(list_yaml)


def test_load_config_parses_safety_veto_overrides(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["safety_veto"] = {"enabled": False, "veto_labels": ["person", "fox"]}
    config_file = _write_yaml(tmp_path / "veto.yaml", raw)

    config = load_config(config_file)

    assert config.safety_veto.enabled is False
    assert config.safety_veto.veto_labels == ("person", "fox")


@pytest.mark.parametrize(
    "bad_labels",
    [
        [],
        ["person", "   "],
        ["super-secret-value", ""],
        [123],
    ],
)
def test_load_config_rejects_invalid_safety_veto_labels_without_echoing_input(
    tmp_path: Path,
    bad_labels: list[Any],
) -> None:
    raw = _valid_raw_config()
    raw["safety_veto"] = {"veto_labels": bad_labels}
    config_file = _write_yaml(tmp_path / "bad_veto.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    formatted = format_validation_error(exc_info.value)
    assert "safety_veto.veto_labels" in formatted
    assert "super-secret-value" not in formatted
    assert "123" not in formatted


def test_load_config_rejects_unknown_safety_veto_keys(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["safety_veto"] = {"enabled": True, "tapo_password": "secret"}
    config_file = _write_yaml(tmp_path / "bad_veto_key.yaml", raw)

    with pytest.raises(ValidationError, match="tapo_password"):
        load_config(config_file)


def test_with_veto_disabled_returns_new_config_without_mutating_original(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["safety_veto"] = {"enabled": True, "veto_labels": ["person", "cat"]}
    config_file = _write_yaml(tmp_path / "veto_on.yaml", raw)

    original = load_config(config_file)
    overridden = original.with_veto_disabled()

    assert original.safety_veto.enabled is True
    assert overridden.safety_veto.enabled is False
    assert overridden.safety_veto.veto_labels == ("person", "cat")


def test_load_config_strips_whitespace_from_labels(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {"bird_labels": [" bird ", "pigeon\t"]}
    raw["safety_veto"] = {"enabled": True, "veto_labels": [" person ", " cat\n", "\tdog"]}
    config_file = _write_yaml(tmp_path / "padded_labels.yaml", raw)

    config = load_config(config_file)

    assert config.detector.bird_labels == ("bird", "pigeon")
    assert config.safety_veto.veto_labels == ("person", "cat", "dog")


def test_load_config_parses_motion_gate_overrides(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["motion_gate"] = {
        "enabled": False,
        "diff_threshold": 35.5,
        "min_changed_ratio": 0.05,
        "heartbeat_seconds": 15.0,
        "blur_kernel_size": 1,
    }
    config_file = _write_yaml(tmp_path / "motion.yaml", raw)

    config = load_config(config_file)

    assert config.motion_gate.enabled is False
    assert config.motion_gate.diff_threshold == 35.5
    assert config.motion_gate.min_changed_ratio == 0.05
    assert config.motion_gate.heartbeat_seconds == 15.0
    assert config.motion_gate.blur_kernel_size == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("diff_threshold", 0.0),
        ("diff_threshold", -5.0),
        ("diff_threshold", 255.1),
        ("diff_threshold", float("inf")),
        ("diff_threshold", float("nan")),
        ("min_changed_ratio", 0.0),
        ("min_changed_ratio", -0.1),
        ("min_changed_ratio", 1.1),
        ("min_changed_ratio", float("inf")),
        ("min_changed_ratio", float("nan")),
        ("heartbeat_seconds", 0.0),
        ("heartbeat_seconds", -1.0),
        ("heartbeat_seconds", float("inf")),
        ("heartbeat_seconds", float("nan")),
        ("blur_kernel_size", 0),
        ("blur_kernel_size", -3),
        ("blur_kernel_size", 2),
        ("blur_kernel_size", 4),
        ("blur_kernel_size", True),
        ("blur_kernel_size", False),
        ("diff_threshold", True),
        ("diff_threshold", False),
        ("min_changed_ratio", True),
        ("heartbeat_seconds", True),
    ],
)
def test_load_config_rejects_invalid_motion_gate_fields(
    tmp_path: Path,
    field: str,
    value: Any,
) -> None:
    raw = _valid_raw_config()
    raw["motion_gate"] = {field: value}
    config_file = _write_yaml(tmp_path / "bad_motion.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    assert f"motion_gate.{field}" in format_validation_error(exc_info.value)


def test_load_config_rejects_unknown_motion_gate_keys_and_redacts_bad_kernel(
    tmp_path: Path,
) -> None:
    raw_unknown = _valid_raw_config()
    raw_unknown["motion_gate"] = {"enabled": True, "tapo_password": "secret"}
    unknown_file = _write_yaml(tmp_path / "bad_motion_key.yaml", raw_unknown)
    with pytest.raises(ValidationError, match="tapo_password"):
        load_config(unknown_file)

    raw_bad = _valid_raw_config()
    raw_bad["motion_gate"] = {"blur_kernel_size": "super-secret-value"}
    bad_file = _write_yaml(tmp_path / "bad_motion_secret.yaml", raw_bad)
    with pytest.raises(ValidationError) as exc_info:
        load_config(bad_file)
    formatted = format_validation_error(exc_info.value)
    assert "motion_gate.blur_kernel_size" in formatted
    assert "super-secret-value" not in formatted


def test_load_config_accepts_motion_gate_exact_upper_bounds(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["motion_gate"] = {
        "diff_threshold": 255.0,
        "min_changed_ratio": 1.0,
        "blur_kernel_size": 3,
    }
    config_file = _write_yaml(tmp_path / "motion_bounds.yaml", raw)

    config = load_config(config_file)

    assert config.motion_gate.diff_threshold == 255.0
    assert config.motion_gate.min_changed_ratio == 1.0
    assert config.motion_gate.blur_kernel_size == 3


def test_load_config_detector_onnx_defaults_and_custom_overrides(tmp_path: Path) -> None:
    default_file = _write_yaml(tmp_path / "default.yaml", _valid_raw_config())
    default_cfg = load_config(default_file)

    assert default_cfg.detector.model_path is None
    assert default_cfg.detector.input_size == 640
    assert default_cfg.detector.confidence_threshold == 0.25
    assert default_cfg.detector.iou_threshold == 0.45
    assert default_cfg.detector.bird_class_ids == {14: "bird"}
    assert default_cfg.detector.veto_class_ids == {0: "person", 15: "cat", 16: "dog"}
    assert default_cfg.detector.bird_labels == ("bird",)
    assert default_cfg.safety_veto.veto_labels == ("person", "cat", "dog")

    raw = _valid_raw_config()
    raw["detector"] = {
        "model_path": "models/custom.onnx",
        "input_size": 320,
        "confidence_threshold": 0.4,
        "iou_threshold": 0.5,
        "bird_class_ids": {2: " sparrow "},
        "veto_class_ids": {0: " human ", 1: "fox"},
    }
    custom_file = _write_yaml(tmp_path / "custom.yaml", raw)
    custom_cfg = load_config(custom_file)

    assert custom_cfg.detector.model_path == (tmp_path / "models" / "custom.onnx").resolve()
    assert custom_cfg.detector.input_size == 320
    assert custom_cfg.detector.confidence_threshold == 0.4
    assert custom_cfg.detector.iou_threshold == 0.5
    assert custom_cfg.detector.bird_class_ids == {2: "sparrow"}
    assert custom_cfg.detector.veto_class_ids == {0: "human", 1: "fox"}
    assert custom_cfg.detector.bird_labels == ("sparrow",)
    assert custom_cfg.safety_veto.veto_labels == ("human", "fox")


def test_load_config_detector_preserves_explicit_labels_when_overriding_class_ids(
    tmp_path: Path,
) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {
        "bird_labels": ["bird", "pigeon"],
        "bird_class_ids": {0: "bird", 2: "pigeon"},
        "veto_class_ids": {1: "person", 3: "cat"},
    }
    raw["safety_veto"] = {"enabled": True, "veto_labels": ["person"]}
    config_file = _write_yaml(tmp_path / "explicit.yaml", raw)

    cfg = load_config(config_file)

    assert cfg.detector.bird_labels == ("bird", "pigeon")
    assert cfg.safety_veto.veto_labels == ("person",)


def test_load_config_allows_empty_veto_class_ids_for_bird_only_model(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {"bird_class_ids": {0: "bird"}, "veto_class_ids": {}}
    raw["safety_veto"] = {"enabled": False}
    config_file = _write_yaml(tmp_path / "bird_only.yaml", raw)

    cfg = load_config(config_file)

    assert cfg.detector.bird_class_ids == {0: "bird"}
    assert cfg.detector.veto_class_ids == {}
    assert cfg.safety_veto.veto_labels == ("person", "cat", "dog")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_path", ""),
        ("model_path", "   "),
        ("model_path", True),
        ("input_size", 0),
        ("input_size", -64),
        ("input_size", True),
        ("input_size", False),
        ("input_size", 640.5),
        ("confidence_threshold", -0.01),
        ("confidence_threshold", 1.01),
        ("confidence_threshold", float("inf")),
        ("confidence_threshold", float("nan")),
        ("confidence_threshold", True),
        ("confidence_threshold", False),
        ("iou_threshold", 0.0),
        ("iou_threshold", -0.2),
        ("iou_threshold", 1.01),
        ("iou_threshold", float("inf")),
        ("iou_threshold", float("nan")),
        ("iou_threshold", True),
        ("iou_threshold", False),
        ("bird_class_ids", {}),
        ("bird_class_ids", {-1: "bird"}),
        ("bird_class_ids", {True: "bird"}),
        ("bird_class_ids", {"14": "bird"}),
        ("bird_class_ids", {1.5: "bird"}),
        ("bird_class_ids", {14: "   "}),
        ("bird_class_ids", {14: 123}),
        ("bird_class_ids", ["bird"]),
        ("veto_class_ids", {-1: "person"}),
        ("veto_class_ids", {False: "person"}),
        ("veto_class_ids", {"0": "person"}),
        ("veto_class_ids", {0: ""}),
        ("veto_class_ids", {0: None}),
    ],
)
def test_load_config_rejects_invalid_detector_onnx_fields(
    tmp_path: Path,
    field: str,
    value: Any,
) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {field: value}
    config_file = _write_yaml(tmp_path / "bad_detector.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    assert f"detector.{field}" in format_validation_error(exc_info.value)


def test_load_config_rejects_overlapping_bird_and_veto_class_ids(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {
        "bird_class_ids": {0: "bird"},
        "veto_class_ids": {0: "person"},
    }
    config_file = _write_yaml(tmp_path / "overlap.yaml", raw)

    with pytest.raises(ValidationError, match="must not share"):
        load_config(config_file)


def test_load_config_redacts_secret_values_in_detector_validation_errors(tmp_path: Path) -> None:
    secret = "super-secret-value"
    for detector_payload in (
        {"model_path": {"nested": secret}},
        {"bird_class_ids": {secret: "bird"}},
        {"veto_class_ids": {secret: "person"}},
        {"input_size": secret},
    ):
        raw = _valid_raw_config()
        raw["detector"] = detector_payload
        config_file = _write_yaml(tmp_path / "bad_secret_detector.yaml", raw)

        with pytest.raises(ValidationError) as exc_info:
            load_config(config_file)

        formatted = format_validation_error(exc_info.value)
        assert "detector" in formatted
        assert secret not in formatted


def test_load_config_accepts_detector_exact_boundaries(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {
        "input_size": 1,
        "confidence_threshold": 0.0,
        "iou_threshold": 1.0,
        "bird_class_ids": {0: "bird"},
        "veto_class_ids": {1: "person"},
    }
    config_file = _write_yaml(tmp_path / "detector_bounds.yaml", raw)
    cfg = load_config(config_file)
    assert cfg.detector.confidence_threshold == 0.0
    assert cfg.detector.iou_threshold == 1.0

    raw["detector"]["confidence_threshold"] = 1.0
    config_file = _write_yaml(tmp_path / "detector_bounds_hi.yaml", raw)
    cfg_hi = load_config(config_file)
    assert cfg_hi.detector.confidence_threshold == 1.0


def test_load_config_rejects_unknown_detector_keys(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {"model_path": "x.onnx", "rtsp_password": "secret"}
    config_file = _write_yaml(tmp_path / "bad_detector_key.yaml", raw)

    with pytest.raises(ValidationError, match="rtsp_password"):
        load_config(config_file)


def test_load_config_rejects_empty_veto_class_ids_when_model_and_veto_enabled(
    tmp_path: Path,
) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {
        "model_path": "bird_only.onnx",
        "bird_class_ids": {0: "bird"},
        "veto_class_ids": {},
    }
    raw["safety_veto"] = {"enabled": True}
    config_file = _write_yaml(tmp_path / "unsafe_bird_only.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    assert "safety_veto.veto_labels" in format_validation_error(exc_info.value)


def test_load_config_rejects_disjoint_explicit_veto_and_bird_labels_when_model_set(
    tmp_path: Path,
) -> None:
    raw_veto = _valid_raw_config()
    raw_veto["detector"] = {
        "model_path": "m.onnx",
        "bird_class_ids": {0: "bird"},
        "veto_class_ids": {1: "person"},
    }
    raw_veto["safety_veto"] = {"enabled": True, "veto_labels": ["fox"]}
    veto_file = _write_yaml(tmp_path / "disjoint_veto.yaml", raw_veto)
    with pytest.raises(ValidationError) as veto_exc:
        load_config(veto_file)
    assert "safety_veto.veto_labels" in format_validation_error(veto_exc.value)

    raw_bird = _valid_raw_config()
    raw_bird["detector"] = {
        "model_path": "m.onnx",
        "bird_class_ids": {0: "sparrow"},
        "bird_labels": ["pigeon"],
        "veto_class_ids": {1: "person"},
    }
    bird_file = _write_yaml(tmp_path / "disjoint_bird.yaml", raw_bird)
    with pytest.raises(ValidationError) as bird_exc:
        load_config(bird_file)
    assert "detector.bird_labels" in format_validation_error(bird_exc.value)


def test_load_config_rejects_overlapping_bird_and_veto_label_strings(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {
        "bird_class_ids": {0: "bird"},
        "veto_class_ids": {1: "bird"},
    }
    config_file = _write_yaml(tmp_path / "overlap_labels.yaml", raw)

    with pytest.raises(ValidationError, match="same label"):
        load_config(config_file)


def test_load_config_resolves_tilde_and_symlink_model_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_dir = tmp_path / "real_models"
    real_dir.mkdir()
    real_model = real_dir / "yolo.onnx"
    real_model.write_bytes(b"placeholder")
    link_model = tmp_path / "link.onnx"
    link_model.symlink_to(real_model)

    monkeypatch.setenv("HOME", str(tmp_path))
    raw_tilde = _valid_raw_config()
    raw_tilde["detector"] = {"model_path": "~/real_models/yolo.onnx"}
    tilde_cfg = load_config(_write_yaml(tmp_path / "tilde.yaml", raw_tilde))
    assert tilde_cfg.detector.model_path == real_model.resolve()

    raw_link = _valid_raw_config()
    raw_link["detector"] = {"model_path": str(link_model)}
    link_cfg = load_config(_write_yaml(tmp_path / "link.yaml", raw_link))
    assert link_cfg.detector.model_path == real_model.resolve()


def test_load_config_actuator_defaults_and_valid_values(tmp_path: Path) -> None:
    default_cfg = load_config(_write_yaml(tmp_path / "default.yaml", _valid_raw_config()))
    assert default_cfg.actuator.tapo_host is None
    assert default_cfg.actuator.min_segment_seconds == 3.0
    assert default_cfg.actuator.hard_max_on_seconds == 15.0

    raw = _valid_raw_config()
    raw["actuator"] = {
        "tapo_host": "  192.168.1.50  ",
        "min_segment_seconds": 4.0,
        "hard_max_on_seconds": 12.0,
    }
    configured = load_config(_write_yaml(tmp_path / "configured.yaml", raw))
    assert configured.actuator.tapo_host == "192.168.1.50"
    assert configured.actuator.min_segment_seconds == 4.0
    assert configured.actuator.hard_max_on_seconds == 12.0


@pytest.mark.parametrize(
    "bad_host",
    [
        "",
        "   ",
        "http://192.168.1.50",
        "https://user:supersecret@192.168.1.50",
        "user:supersecret@192.168.1.50",
        "192.168.1.50/relay",
        "192.168.1.50?pass=supersecret",
        "192.168.1.50#supersecret",
        "192.168.1.50 extra",
        12345,
        True,
    ],
)
def test_load_config_rejects_invalid_or_secret_bearing_tapo_host_without_leaking(
    tmp_path: Path, bad_host: object
) -> None:
    raw = _valid_raw_config()
    raw["actuator"] = {"tapo_host": bad_host}
    config_file = _write_yaml(tmp_path / "bad_host.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    formatted = format_validation_error(exc_info.value)
    assert "actuator.tapo_host" in formatted
    assert "supersecret" not in formatted


@pytest.mark.parametrize(
    "actuator_override",
    [
        {"min_segment_seconds": 2.9},
        {"min_segment_seconds": True},
        {"min_segment_seconds": float("nan")},
        {"min_segment_seconds": float("inf")},
        {"hard_max_on_seconds": 0.0},
        {"hard_max_on_seconds": 2.0},
        {"min_segment_seconds": 5.0, "hard_max_on_seconds": 4.0},
        {"hard_max_on_seconds": False},
        {"hard_max_on_seconds": float("nan")},
        {"hard_max_on_seconds": float("inf")},
    ],
)
def test_load_config_rejects_invalid_actuator_durations(
    tmp_path: Path, actuator_override: dict[str, Any]
) -> None:
    raw = _valid_raw_config()
    raw["actuator"] = actuator_override
    config_file = _write_yaml(tmp_path / "bad_dur.yaml", raw)

    with pytest.raises(ValidationError):
        load_config(config_file)


@pytest.mark.parametrize("secret_key", ["tapo_username", "tapo_password", "username", "password"])
def test_load_config_rejects_credentials_in_actuator_yaml_without_leaking(
    tmp_path: Path, secret_key: str
) -> None:
    secret_value = "yaml-leaked-secret-xyz"
    raw = _valid_raw_config()
    raw["actuator"] = {"tapo_host": "192.168.1.50", secret_key: secret_value}
    config_file = _write_yaml(tmp_path / "secret_yaml.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    formatted = format_validation_error(exc_info.value)
    assert f"actuator.{secret_key}" in formatted
    assert secret_value not in formatted


def test_load_config_camera_defaults_and_valid_overrides(tmp_path: Path) -> None:
    default_cfg = load_config(_write_yaml(tmp_path / "default.yaml", _valid_raw_config()))
    assert default_cfg.camera.host is None
    assert default_cfg.camera.port == 554
    assert default_cfg.camera.stream_path == "stream2"
    assert default_cfg.camera.sample_fps == 2.0
    assert default_cfg.camera.reconnect_initial_seconds == 1.0
    assert default_cfg.camera.reconnect_max_seconds == 30.0
    assert default_cfg.camera.stale_frame_timeout_seconds == 10.0

    raw = _valid_raw_config()
    raw["camera"] = {
        "host": "  192.168.1.25  ",
        "port": 8554,
        "stream_path": "  /live/stream2  ",
        "sample_fps": 1.5,
        "reconnect_initial_seconds": 0.5,
        "reconnect_max_seconds": 15.0,
        "stale_frame_timeout_seconds": 8.0,
    }
    configured = load_config(_write_yaml(tmp_path / "camera.yaml", raw))
    assert configured.camera.host == "192.168.1.25"
    assert configured.camera.port == 8554
    assert configured.camera.stream_path == "live/stream2"
    assert configured.camera.sample_fps == 1.5
    assert configured.camera.reconnect_initial_seconds == 0.5
    assert configured.camera.reconnect_max_seconds == 15.0
    assert configured.camera.stale_frame_timeout_seconds == 8.0


@pytest.mark.parametrize(
    "bad_host",
    [
        "",
        "   ",
        "rtsp://192.168.1.25",
        "rtsp://user:supersecret@192.168.1.25/stream2",
        "user:supersecret@192.168.1.25",
        "192.168.1.25/stream2",
        "192.168.1.25?password=supersecret",
        "192.168.1.25#supersecret",
        "192.168.1.25 extra",
        12345,
        True,
    ],
)
def test_load_config_rejects_invalid_camera_host_without_leaking(
    tmp_path: Path, bad_host: object
) -> None:
    raw = _valid_raw_config()
    raw["camera"] = {"host": bad_host}
    config_file = _write_yaml(tmp_path / "bad_cam_host.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    formatted = format_validation_error(exc_info.value)
    assert "camera.host" in formatted
    assert "supersecret" not in formatted


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("port", 0),
        ("port", 65536),
        ("port", -554),
        ("port", True),
        ("port", False),
        ("port", 554.5),
        ("stream_path", ""),
        ("stream_path", "   "),
        ("stream_path", "/"),
        ("stream_path", "///"),
        ("stream_path", "rtsp://192.168.1.25/stream2"),
        ("stream_path", "stream2?password=supersecret"),
        ("stream_path", "stream2#supersecret"),
        ("stream_path", "user:supersecret@stream2"),
        ("stream_path", "stream 2"),
        ("stream_path", 123),
        ("sample_fps", 0.0),
        ("sample_fps", -1.0),
        ("sample_fps", float("inf")),
        ("sample_fps", float("nan")),
        ("sample_fps", True),
        ("reconnect_initial_seconds", 0.0),
        ("reconnect_initial_seconds", -1.0),
        ("reconnect_initial_seconds", float("inf")),
        ("reconnect_initial_seconds", float("nan")),
        ("reconnect_initial_seconds", False),
        ("reconnect_max_seconds", 0.0),
        ("reconnect_max_seconds", -1.0),
        ("reconnect_max_seconds", float("inf")),
        ("reconnect_max_seconds", float("nan")),
        ("reconnect_max_seconds", True),
        ("stale_frame_timeout_seconds", 0.0),
        ("stale_frame_timeout_seconds", -1.0),
        ("stale_frame_timeout_seconds", float("inf")),
        ("stale_frame_timeout_seconds", float("nan")),
        ("stale_frame_timeout_seconds", True),
    ],
)
def test_load_config_rejects_invalid_camera_fields_without_leaking(
    tmp_path: Path, field: str, value: Any
) -> None:
    raw = _valid_raw_config()
    raw["camera"] = {field: value}
    config_file = _write_yaml(tmp_path / "bad_cam.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    formatted = format_validation_error(exc_info.value)
    assert f"camera.{field}" in formatted
    assert "supersecret" not in formatted


def test_load_config_rejects_inverted_camera_reconnect_bounds(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["camera"] = {"reconnect_initial_seconds": 10.0, "reconnect_max_seconds": 5.0}
    config_file = _write_yaml(tmp_path / "bad_backoff.yaml", raw)

    with pytest.raises(ValidationError, match="reconnect_max_seconds"):
        load_config(config_file)


@pytest.mark.parametrize(
    "secret_key",
    ["rtsp_url", "rtsp_username", "rtsp_password", "username", "password"],
)
def test_load_config_rejects_credentials_in_camera_yaml_without_leaking(
    tmp_path: Path, secret_key: str
) -> None:
    secret_value = "yaml-rtsp-secret-xyz"
    raw = _valid_raw_config()
    raw["camera"] = {"host": "192.168.1.25", secret_key: secret_value}
    config_file = _write_yaml(tmp_path / "cam_secret.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    formatted = format_validation_error(exc_info.value)
    assert f"camera.{secret_key}" in formatted
    assert secret_value not in formatted


@pytest.mark.parametrize(
    "bad_host",
    [
        "192.168.1.25:554",
        "user:secret",
        "[::1]:554",
        "[bad:host]",
        "fe80::1%eth0:secret",
        "fe80::1%eth0;pw=secret",
        "fe80::1%eth0",
        "192.168.1.25;pw=secret",
        "192.168.1.25\\secret",
    ],
)
def test_load_config_rejects_non_ipv6_colon_hosts_without_leaking(
    tmp_path: Path, bad_host: str
) -> None:
    for section, field in (("camera", "host"), ("actuator", "tapo_host")):
        raw = _valid_raw_config()
        raw[section] = {field: bad_host}
        config_file = _write_yaml(tmp_path / f"bad_{section}.yaml", raw)

        with pytest.raises(ValidationError) as exc_info:
            load_config(config_file)

        formatted = format_validation_error(exc_info.value)
        assert f"{section}.{field}" in formatted
        assert "secret" not in formatted


@pytest.mark.parametrize(
    ("raw_host", "expected"),
    [
        ("::1", "::1"),
        ("fe80::1", "fe80::1"),
        ("[2001:db8::5]", "2001:db8::5"),
    ],
)
def test_load_config_accepts_and_normalizes_ipv6_hosts(
    tmp_path: Path, raw_host: str, expected: str
) -> None:
    raw = _valid_raw_config()
    raw["camera"] = {"host": raw_host}
    raw["actuator"] = {"tapo_host": raw_host}
    config = load_config(_write_yaml(tmp_path / "ipv6.yaml", raw))

    assert config.camera.host == expected
    assert config.actuator.tapo_host == expected


@pytest.mark.parametrize("coord", ["x", "y"])
@pytest.mark.parametrize("bad_bool", [True, False])
def test_load_config_rejects_boolean_polygon_coordinates(
    tmp_path: Path, coord: str, bad_bool: bool
) -> None:
    raw = _valid_raw_config()
    raw["protected_zone"]["vertices"][0][coord] = bad_bool
    config_file = _write_yaml(tmp_path / "bool_vertex.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    assert f"protected_zone.vertices.0.{coord}" in format_validation_error(exc_info.value)


def test_load_config_accepts_normalized_protected_zone(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["protected_zone"] = {
        "normalized": True,
        "vertices": [
            {"x": 0.0, "y": 0.0},
            {"x": 1.0, "y": 0.0},
            {"x": 1.0, "y": 1.0},
            {"x": 0.0, "y": 1.0},
        ],
    }
    config = load_config(_write_yaml(tmp_path / "norm.yaml", raw))

    assert config.protected_zone.normalized is True
    assert config.protected_zone.to_polygon().normalized is True


@pytest.mark.parametrize(
    "zone_override",
    [
        {
            "normalized": "true",
            "vertices": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 0.0}, {"x": 0.5, "y": 1.0}],
        },
        {
            "normalized": 1,
            "vertices": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 0.0}, {"x": 0.5, "y": 1.0}],
        },
        {
            "normalized": True,
            "vertices": [{"x": -0.01, "y": 0.0}, {"x": 0.5, "y": 0.0}, {"x": 0.5, "y": 0.5}],
        },
        {
            "normalized": True,
            "vertices": [{"x": 0.0, "y": 0.0}, {"x": 1.01, "y": 0.0}, {"x": 0.5, "y": 0.5}],
        },
        {
            "normalized": True,
            "vertices": [{"x": 0.1, "y": 0.1}, {"x": 0.5, "y": 0.5}, {"x": 0.9, "y": 0.9}],
        },
        {
            "normalized": True,
            "vertices": [{"x": 0.0, "y": 0.0}, {"x": 1e-5, "y": 0.0}, {"x": 0.0, "y": 2e-4}],
        },
    ],
)
def test_load_config_rejects_invalid_normalized_protected_zone(
    tmp_path: Path, zone_override: dict[str, Any]
) -> None:
    raw = _valid_raw_config()
    raw["protected_zone"] = zone_override
    config_file = _write_yaml(tmp_path / "bad_norm.yaml", raw)

    with pytest.raises(ValidationError):
        load_config(config_file)


def test_load_config_resolves_zone_override_path_and_preserves_leaf_symlink(
    tmp_path: Path,
) -> None:
    default_cfg = load_config(_write_yaml(tmp_path / "default.yaml", _valid_raw_config()))
    assert default_cfg.zone_override_path == (tmp_path / "zone_override.yaml").resolve()

    raw = _valid_raw_config()
    broken_link = tmp_path / "custom_override_link.yaml"
    broken_link.symlink_to(tmp_path / "nonexistent_target.yaml")
    raw["zone_override_path"] = "custom_override_link.yaml"

    # Loading with apply_override=False should keep the leaf symlink path intact.
    cfg = load_config(
        _write_yaml(tmp_path / "custom.yaml", raw),
        apply_override=False,
    )
    assert cfg.zone_override_path == broken_link
    assert cfg.zone_override_path.is_symlink()

    # Intermediate directory symlinks with ".." resolve per OS semantics while keeping leaf link.
    real_sub = tmp_path / "data" / "sub"
    real_sub.mkdir(parents=True)
    dir_link = tmp_path / "link_to_sub"
    dir_link.symlink_to(real_sub)
    target_in_data = tmp_path / "data" / "leaf_override.yaml"
    raw_nested = _valid_raw_config()
    raw_nested["zone_override_path"] = "link_to_sub/../leaf_override.yaml"
    nested_cfg = load_config(
        _write_yaml(tmp_path / "nested.yaml", raw_nested),
        apply_override=False,
    )
    assert nested_cfg.zone_override_path == target_in_data.resolve()


@pytest.mark.parametrize("bad_path", ["", "   ", True, 123, None])
def test_load_config_rejects_invalid_zone_override_path(
    tmp_path: Path, bad_path: object
) -> None:
    raw = _valid_raw_config()
    raw["zone_override_path"] = bad_path
    config_file = _write_yaml(tmp_path / "bad_override_path.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(config_file)

    assert "zone_override_path" in format_validation_error(exc_info.value)


def test_training_samples_config_defaults_and_path_resolution(tmp_path: Path) -> None:
    cfg_file = _write_yaml(tmp_path / "config.yaml", _valid_raw_config())
    cfg = load_config(cfg_file)

    assert cfg.training_samples.enabled is False
    assert cfg.training_samples.directory == (tmp_path / "training_samples").resolve()
    assert cfg.training_samples.max_age_days == 30.0
    assert cfg.training_samples.max_total_mb == 500.0
    assert cfg.training_samples.jpeg_quality == 92
    assert cfg.training_samples.uncertain_min_confidence is None
    assert cfg.training_samples.uncertain_cooldown_seconds == 30.0


def test_training_samples_config_accepts_valid_custom_settings(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["detector"] = {"confidence_threshold": 0.4}
    raw["training_samples"] = {
        "enabled": True,
        "directory": "data/samples",
        "max_age_days": 14.5,
        "max_total_mb": 250.0,
        "jpeg_quality": 95,
        "uncertain_min_confidence": 0.15,
        "uncertain_cooldown_seconds": 0.0,
    }
    cfg = load_config(_write_yaml(tmp_path / "config.yaml", raw))

    assert cfg.training_samples.enabled is True
    assert cfg.training_samples.directory == (tmp_path / "data" / "samples").resolve()
    assert cfg.training_samples.max_age_days == 14.5
    assert cfg.training_samples.max_total_mb == 250.0
    assert cfg.training_samples.jpeg_quality == 95
    assert cfg.training_samples.uncertain_min_confidence == 0.15
    assert cfg.training_samples.uncertain_cooldown_seconds == 0.0


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("directory", ""),
        ("directory", "   "),
        ("directory", None),
        ("directory", True),
        ("max_age_days", 0.0),
        ("max_age_days", -1.0),
        ("max_age_days", float("nan")),
        ("max_age_days", float("inf")),
        ("max_age_days", 1e308),
        ("max_age_days", True),
        ("max_total_mb", 0.0),
        ("max_total_mb", -5.0),
        ("max_total_mb", float("nan")),
        ("max_total_mb", float("inf")),
        ("max_total_mb", 1e308),
        ("max_total_mb", False),
        ("jpeg_quality", 0),
        ("jpeg_quality", 101),
        ("jpeg_quality", True),
        ("jpeg_quality", 92.5),
        ("uncertain_min_confidence", -0.01),
        ("uncertain_min_confidence", 1.01),
        ("uncertain_min_confidence", float("nan")),
        ("uncertain_min_confidence", float("inf")),
        ("uncertain_min_confidence", True),
        ("uncertain_min_confidence", 0.25),  # equal to default detector.confidence_threshold
        ("uncertain_min_confidence", 0.5),  # above default detector.confidence_threshold
        ("uncertain_cooldown_seconds", -0.1),
        ("uncertain_cooldown_seconds", float("nan")),
        ("uncertain_cooldown_seconds", float("inf")),
        ("uncertain_cooldown_seconds", False),
    ],
)
def test_training_samples_config_rejects_invalid_values(
    tmp_path: Path, field: str, bad_value: Any
) -> None:
    raw = _valid_raw_config()
    raw["training_samples"] = {field: bad_value}
    cfg_file = _write_yaml(tmp_path / "config.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(cfg_file)
    assert field in format_validation_error(exc_info.value)


def test_training_samples_config_forbids_unknown_fields(tmp_path: Path) -> None:
    raw = _valid_raw_config()
    raw["training_samples"] = {"upload_token": "supersecret"}
    cfg_file = _write_yaml(tmp_path / "config.yaml", raw)

    with pytest.raises(ValidationError) as exc_info:
        load_config(cfg_file)
    message = format_validation_error(exc_info.value)
    assert "upload_token" in message
    assert "supersecret" not in message


