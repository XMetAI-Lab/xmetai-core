"""Convert an official Pangu-Weather ONNX file into a native ``PanguNet`` checkpoint.

The ONNX weights are copied into the ``state_dict`` of
``xmetai.models.pangu.pangu.PanguNet`` (plain ``nn.Module`` layers); the graph
itself is not stored.  The Earth-specific bias, which the ONNX export expands
per window, is folded back into the compact (3312, window types, heads) table.
Normalization statistics and the constant input fields are stored as buffers.

Usage:
    python tools/convert_pangu_onnx.py pangu_weather_6.onnx  checkpoints/pangu_weather_6.pth
    python tools/convert_pangu_onnx.py pangu_weather_24.onnx checkpoints/pangu_weather_24.pth

Requires ``onnx`` and ``torch`` (conversion only; inference does not need onnx).
"""

import argparse
import os
import sys

import numpy as np
import onnx
import torch
from onnx import numpy_helper

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xmetai.models.pangu.pangu import CKPT_FORMAT, PanguNet, _position_index  # noqa: E402

BLOCK_PARAMS = 13  # qkv.w qkv.b bias proj.w proj.b n1.w n1.b fc1.w fc1.b fc2.w fc2.b n2.w n2.b


def load_onnx(path):
    model = onnx.load(path)
    graph = model.graph
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    consts = {}
    for node in graph.node:
        if node.op_type == "Constant":
            consts[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)
    nodes = {n.name: n for n in graph.node}

    order = []
    for node in graph.node:
        for name in node.input:
            if name in init and name not in order:
                order.append(name)

    def node_const(node_name, position=1):
        name = nodes[node_name].input[position]
        return init[name] if name in init else consts[name]

    return init, consts, order, node_const


def compact_bias(expanded, n_types, heads):
    """(1, nT, heads, N, N) expanded bias -> (3312, nT, heads), checking consistency."""
    index = _position_index().numpy()
    n = int(round(np.sqrt(index.size)))
    flat = expanded.reshape(n_types, heads, n * n).transpose(2, 0, 1)
    table = np.zeros((3312, n_types, heads), dtype=np.float32)
    table[index] = flat
    err = np.abs(table[index] - flat).max()
    if err > 1e-6:
        raise ValueError(f"Earth-specific bias is not shared across window positions (max diff {err})")
    return table


def convert(onnx_path):
    init, consts, order, node_const = load_onnx(onnx_path)
    net = PanguNet()
    state = {}
    pos = [0]

    def take(*shape):
        name = order[pos[0]]
        pos[0] += 1
        arr = init[name]
        if shape and tuple(arr.shape) != shape:
            raise ValueError(f"{name}: expected shape {shape}, got {tuple(arr.shape)}")
        return arr.astype(np.float32)

    def put(key, arr):
        state[key] = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

    def linear(prefix, d_in, d_out, bias=True):
        put(prefix + ".weight", take(d_in, d_out).T)
        if bias:
            put(prefix + ".bias", take(d_out))

    def norm(prefix, dim):
        put(prefix + ".weight", take(dim))
        put(prefix + ".bias", take(dim))

    def layer(name, depth, dim, heads, n_types):
        for i in range(depth):
            p = f"{name}.blocks.{i}"
            start = pos[0]
            linear(p + ".attn.qkv", dim, 3 * dim)
            put(p + ".attn.earth_bias", compact_bias(take(1, n_types, heads, 144, 144), n_types, heads))
            linear(p + ".attn.proj", dim, dim)
            norm(p + ".norm1", dim)
            linear(p + ".mlp.fc1", dim, 4 * dim)
            linear(p + ".mlp.fc2", 4 * dim, dim)
            norm(p + ".norm2", dim)
            assert pos[0] - start == BLOCK_PARAMS

    put("embed_upper.weight", take(192, 192, 1).reshape(192, 6, 2, 4, 4))
    put("embed_upper.bias", take(192))
    put("embed_surface.weight", take(192, 112, 1).reshape(192, 7, 4, 4))
    put("embed_surface.bias", take(192))
    layer("layer1", 2, 192, 6, 124)
    norm("downsample.norm", 768)
    linear("downsample.linear", 768, 384, bias=False)
    layer("layer2", 6, 384, 12, 64)
    layer("layer3", 6, 384, 12, 64)
    linear("upsample.linear1", 384, 768, bias=False)
    norm("upsample.norm", 192)
    linear("upsample.linear2", 192, 192, bias=False)
    layer("layer4", 2, 192, 6, 124)
    put("recover_upper.weight", take(160, 384, 1)[:, :, 0])
    put("recover_upper.bias", take(160))
    put("recover_surface.weight", take(64, 384, 1)[:, :, 0])
    put("recover_surface.bias", take(64))
    if pos[0] != len(order):
        raise ValueError(f"{len(order) - pos[0]} initializers were not consumed")

    # The graph reverses the level axis around its (13, 1, 1, 5) input statistics.
    upper_mean = node_const("/b1/Sub")[::-1, 0, 0, :].T
    upper_std = node_const("/b1/Div")[::-1, 0, 0, :].T
    out_std = node_const("/b1/Mul_376")[:, 0, :, 0, 0]
    out_mean = node_const("/b1/Add_56")[:, 0, :, 0, 0]
    for a, b, what in ((upper_mean, out_mean, "mean"), (upper_std, out_std, "std")):
        if not np.allclose(a, b, rtol=1e-5, atol=1e-6):
            raise ValueError(f"input and output upper-air {what} differ; level order assumption is wrong")
    put("upper_mean", upper_mean)
    put("upper_std", upper_std)
    put("surface_mean", node_const("/b1/Sub_1"))
    put("surface_std", node_const("/b1/Div_1"))
    put("upper_static", node_const("/b1/Concat", 1).reshape(1, 13, 721, 1440))
    put("surface_static", node_const("/b1/Concat_4", 1).reshape(3, 724, 1440))

    net.load_state_dict(state)
    return {"format": CKPT_FORMAT, "config": {}, "state_dict": net.state_dict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("onnx_path")
    parser.add_argument("pth_path")
    args = parser.parse_args()
    ckpt = convert(args.onnx_path)
    os.makedirs(os.path.dirname(os.path.abspath(args.pth_path)), exist_ok=True)
    torch.save(ckpt, args.pth_path)
    n_params = sum(v.numel() for k, v in ckpt["state_dict"].items() if not k.startswith(("upper_", "surface_")))
    print(f"saved {args.pth_path} ({n_params / 1e6:.1f}M parameters)")


if __name__ == "__main__":
    main()
