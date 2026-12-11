"""Convert an official Pangu-Weather ONNX graph into a trainable torch checkpoint.

Every ONNX initializer becomes an ``nn.Parameter`` (the graph's weights/biases,
including the 16 expanded Earth-specific bias tensors), and every baked
``Constant`` stays a non-trainable buffer.  The resulting ``.pth`` stores the
full node spec plus the state dict and is loaded by
``xmetai.models.pangu.graph.PanguGraph``.

Usage:
    python tools/convert_pangu_onnx.py pangu_weather_6.onnx  checkpoints/pangu_weather_6.pth
    python tools/convert_pangu_onnx.py pangu_weather_24.onnx checkpoints/pangu_weather_24.pth

Requires ``onnx`` and ``torch`` (conversion only; inference does not need onnx).
"""

import argparse
import json
import os

import numpy as np
import onnx
import torch
from onnx import numpy_helper


def attr_value(attr):
    value = onnx.helper.get_attribute_value(attr)
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, onnx.TensorProto):
        return None
    if isinstance(value, (list, tuple)):
        converted = []
        for item in value:
            if isinstance(item, bytes):
                converted.append(item.decode())
            elif isinstance(item, onnx.TensorProto):
                converted.append(None)
            else:
                converted.append(item)
        return converted
    return value


def convert(src, dst):
    model = onnx.load(src, load_external_data=False)
    graph = model.graph

    # ---- parameters: every initializer, kept in graph order ----
    param_names, param_arrays = [], []
    for tensor in graph.initializer:
        array = np.array(numpy_helper.to_array(tensor), copy=True)  # writable
        if array.dtype == np.float64:
            array = array.astype(np.float32)
        param_names.append(tensor.name)
        param_arrays.append(np.ascontiguousarray(array))

    # ---- buffers: Constant nodes (baked static fields / shape helpers) ----
    buffer_names, buffer_arrays = [], []
    nodes = []
    for node in graph.node:
        if node.op_type == "Constant":
            array = None
            for attr in node.attribute:
                if attr.name == "value":
                    array = numpy_helper.to_array(attr.t)
                elif attr.name == "value_float":
                    array = np.array(attr.f, dtype=np.float32)
                elif attr.name == "value_int":
                    array = np.array(attr.i, dtype=np.int64)
                elif attr.name == "value_ints":
                    array = np.array(list(attr.ints), dtype=np.int64)
                elif attr.name == "value_floats":
                    array = np.array(list(attr.floats), dtype=np.float32)
            if array is None:
                raise ValueError(f"unsupported Constant {node.name}")
            array = np.array(array, copy=True)
            if array.dtype == np.float64:
                array = array.astype(np.float32)
            buffer_names.append(node.output[0])
            buffer_arrays.append(array)
            continue

        attrs = {}
        for attr in node.attribute:
            if node.op_type == "ConstantOfShape" and attr.name == "value":
                value = numpy_helper.to_array(attr.t)
                attrs["value"] = float(value.reshape(-1)[0])
                attrs["dtype"] = int(attr.t.data_type)
                continue
            attrs[attr.name] = attr_value(attr)
        nodes.append(
            {
                "op": node.op_type,
                "name": node.name,
                "inputs": [name for name in node.input],
                "outputs": [name for name in node.output],
                "attrs": attrs,
            }
        )

    spec = {
        "source": os.path.basename(src),
        "ir_version": model.ir_version,
        "opset": [(op.domain, op.version) for op in model.opset_import],
        "inputs": [value.name for value in graph.input],
        "outputs": [value.name for value in graph.output],
        "params": param_names,
        "param_shapes": [list(array.shape) for array in param_arrays],
        "buffers": buffer_names,
        "nodes": nodes,
    }

    state_dict = {}
    for index, array in enumerate(param_arrays):
        state_dict[f"params.{index}"] = torch.from_numpy(array)
    for index, array in enumerate(buffer_arrays):
        state_dict[f"buffers.{index}"] = torch.from_numpy(array)

    directory = os.path.dirname(os.path.abspath(dst))
    os.makedirs(directory, exist_ok=True)
    torch.save({"spec": spec, "state_dict": state_dict}, dst)

    n_params = int(sum(int(np.prod(array.shape)) for array in param_arrays))
    print(
        json.dumps(
            {
                "src": os.path.basename(src),
                "dst": os.path.basename(dst),
                "nodes": len(nodes),
                "params": len(param_names),
                "param_elements": n_params,
                "buffers": len(buffer_names),
                "buffer_elements": int(sum(int(array.size) for array in buffer_arrays)),
                "size_mb": round(os.path.getsize(dst) / 2**20, 1),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="pangu_weather_6.onnx or pangu_weather_24.onnx")
    parser.add_argument("dst", help="output .pth")
    args = parser.parse_args()
    convert(args.src, args.dst)
