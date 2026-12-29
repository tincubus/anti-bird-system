"""Shared ONNX helper builders for detector contract and CLI replay tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper


def save_model(model: onnx.ModelProto, path: Path) -> Path:
    """Validate and save an ONNX model proto to disk."""
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def write_constant_yolo_model(
    path: Path,
    output_array: NDArray[np.float32],
    *,
    input_size: int = 640,
    input_type: int = TensorProto.FLOAT,
    input_shape: list[int | str] | None = None,
    extra_output: bool = False,
) -> Path:
    """Build a minimal YOLO-shaped ONNX model returning output_array while reading input."""
    output_f32 = np.asarray(output_array, dtype=np.float32)
    resolved_shape: list[int | str] = (
        input_shape if input_shape is not None else [1, 3, input_size, input_size]
    )
    initializers = [
        numpy_helper.from_array(output_f32, name="const_out"),
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), name="zero"),
    ]
    nodes = [
        helper.make_node("ReduceMax", ["images"], ["img_max"], keepdims=0),
    ]
    if input_type != TensorProto.FLOAT:
        nodes.append(helper.make_node("Cast", ["img_max"], ["img_max_f32"], to=TensorProto.FLOAT))
        max_name = "img_max_f32"
    else:
        max_name = "img_max"
    nodes.extend(
        [
            helper.make_node("Mul", [max_name, "zero"], ["zero_term"]),
            helper.make_node("Add", ["const_out", "zero_term"], ["output0"]),
        ]
    )
    outputs = [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(output_f32.shape))]
    if extra_output:
        nodes.append(helper.make_node("Identity", ["output0"], ["output1"]))
        outputs.append(
            helper.make_tensor_value_info("output1", TensorProto.FLOAT, list(output_f32.shape))
        )

    graph = helper.make_graph(
        nodes=nodes,
        name="constant_yolo",
        inputs=[helper.make_tensor_value_info("images", input_type, resolved_shape)],
        outputs=outputs,
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return save_model(model, path)
