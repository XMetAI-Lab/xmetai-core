"""Torch re-implementation of the official Pangu-Weather ONNX graphs.

The official release ships only ONNX graphs.  ``tools/convert_pangu_onnx.py``
translates a graph into a checkpoint that stores the full node spec plus the
state dict; this module executes that spec with torch ops.  Every ONNX
initializer is a real ``nn.Parameter`` (trainable), while the baked ``Constant``
tensors stay non-trainable buffers, so the converted model is numerically
equivalent to onnxruntime and fully differentiable.

Contract (identical to the ONNX graphs):
    input          (5, 13, 721, 1440)   float32, physical units
    input_surface  (4, 721, 1440)       float32, physical units
    output         (5, 13, 721, 1440)
    output_surface (4, 721, 1440)

The official graphs bake batch=1, so ``PanguGraph`` consumes a single sample;
callers loop over the batch.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

_DTYPE = {
    1: torch.float32,
    2: torch.uint8,
    3: torch.int8,
    5: torch.int16,
    6: torch.int32,
    7: torch.int64,
    9: torch.bool,
    10: torch.float16,
    11: torch.float64,
}
_INT_TYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}


def _load_payload(path):
    try:
        return torch.load(os.path.abspath(path), map_location="cpu", weights_only=True)
    except TypeError:  # torch < 1.13
        return torch.load(os.path.abspath(path), map_location="cpu")


class PanguGraph(nn.Module):
    """Graph-executing torch module built from a converted Pangu checkpoint.

    The node list is split into segments (one per attention softmax) so that
    ``torch.utils.checkpoint`` can recompute a single transformer block at a
    time during backward.  Checkpointing the whole graph at once saves nothing:
    the recomputed graph keeps every block's activations alive at the same time.
    """

    def __init__(self, spec, state_dict, train_weights=True, gradient_checkpointing=True):
        super().__init__()
        self.spec = spec
        self.param_names = list(spec["params"])
        self.buffer_names = list(spec["buffers"])
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.weights = nn.ParameterList([nn.Parameter(state_dict[f"params.{i}"], requires_grad=train_weights) for i in range(len(self.param_names))])
        for index in range(len(self.buffer_names)):
            self.register_buffer(f"buf_{index}", state_dict[f"buffers.{index}"])
        self._param_index = {name: i for i, name in enumerate(self.param_names)}
        self._buffer_index = {name: i for i, name in enumerate(self.buffer_names)}
        self._graph_outputs = set(spec["outputs"])
        self.segments = self._build_segments(spec["nodes"])
        self._last_use = {}
        for index, segment in enumerate(self.segments):
            for name in segment["inputs"]:
                self._last_use[name] = index

    @classmethod
    def from_checkpoint(cls, path, train_weights=True, gradient_checkpointing=True):
        payload = _load_payload(path)
        return cls(
            payload["spec"],
            payload["state_dict"],
            train_weights=train_weights,
            gradient_checkpointing=gradient_checkpointing,
        )

    def set_weight_trainable(self, trainable):
        for name, index in self._param_index.items():
            if name.startswith("onnx::Add"):
                self.weights[index].requires_grad = bool(trainable)

    def _boundary_indices(self, nodes):
        """Prefer attention qkv MatMuls: their input (the block residual) is much
        smaller than the softmax output, so checkpointing one block at a time is
        cheaper.  Falls back to softmax boundaries for older checkpoints."""
        shapes = self.spec.get("param_shapes")
        if shapes:
            param_shape = dict(zip(self.param_names, shapes))
            ends = []
            for index, node in enumerate(nodes):
                if node["op"] != "MatMul" or len(node["inputs"]) < 2:
                    continue
                shape = param_shape.get(node["inputs"][1])
                if shape and len(shape) == 2 and shape[1] == 3 * shape[0]:
                    ends.append(index)
            if ends:
                return ends
        return [index + 1 for index, node in enumerate(nodes) if node["op"] == "Softmax"]

    def _build_segments(self, nodes):
        static = set(self.param_names) | set(self.buffer_names)
        ends = self._boundary_indices(nodes)
        if not ends or ends[-1] != len(nodes):
            ends.append(len(nodes))

        segments = []
        start = 0
        for end in ends:
            chunk = nodes[start:end]
            used, used_set, produced = [], set(), set()
            for node in chunk:
                for name in node["inputs"]:
                    if name and name not in used_set:
                        used.append(name)
                        used_set.add(name)
                produced.update(node["outputs"])
            later = set()
            for node in nodes[end:]:
                for name in node["inputs"]:
                    if name:
                        later.add(name)
            outputs = []
            for node in chunk:
                for name in node["outputs"]:
                    if (name in later or name in self._graph_outputs) and name not in outputs:
                        outputs.append(name)
            local_refs = {}
            for node in chunk:
                for name in node["inputs"]:
                    if name:
                        local_refs[name] = local_refs.get(name, 0) + 1
            segments.append(
                {
                    "nodes": chunk,
                    "inputs": [name for name in used if name not in produced and name not in static],
                    "static": [name for name in used if name in static],
                    "outputs": outputs,
                    "local_refs": local_refs,
                }
            )
            start = end
        return segments

    def _segment_fn(self, segment):
        nodes = segment["nodes"]
        inputs = segment["inputs"]
        outputs = segment["outputs"]
        static = segment["static"]
        param_index = self._param_index
        buffer_index = self._buffer_index
        output_set = set(outputs)
        refs = dict(segment["local_refs"])

        def run(*args):
            env = dict(zip(inputs, args))
            for name in static:
                index = param_index.get(name)
                env[name] = self.weights[index] if index is not None else getattr(self, f"buf_{buffer_index[name]}")
            remaining = dict(refs)
            for node in nodes:
                values = self._execute(node, [env[name] if name else None for name in node["inputs"]])
                for name, value in zip(node["outputs"], values):
                    env[name] = value
                for name in node["inputs"]:
                    if name and name in remaining:
                        remaining[name] -= 1
                        if remaining[name] == 0 and name not in output_set:
                            env.pop(name, None)
            return tuple(env[name] for name in outputs)

        return run

    def forward(self, upper, surface):
        env = {self.spec["inputs"][0]: upper, self.spec["inputs"][1]: surface}
        checkpointing = self.gradient_checkpointing and torch.is_grad_enabled()
        for index, segment in enumerate(self.segments):
            args = [env[name] for name in segment["inputs"]]
            run = self._segment_fn(segment)
            if checkpointing and args and segment["outputs"]:
                results = checkpoint(run, *args, use_reentrant=False)
            else:
                results = run(*args)
            for name, value in zip(segment["outputs"], results):
                env[name] = value
            for name in segment["inputs"]:
                if self._last_use.get(name) == index and name not in self._graph_outputs:
                    env.pop(name, None)
        return env[self.spec["outputs"][0]], env[self.spec["outputs"][1]]

    def _execute(self, node, args):
        return _OPS[node["op"]](args, node["attrs"])


# --------------------------------------------------------------------- ops
def _op_add(args, attrs):
    return [args[0] + args[1]]


def _op_sub(args, attrs):
    return [args[0] - args[1]]


def _op_mul(args, attrs):
    return [args[0] * args[1]]


def _op_div(args, attrs):
    x, y = args
    if x.dtype in _INT_TYPES and y.dtype in _INT_TYPES:
        return [torch.div(x, y, rounding_mode="trunc")]
    return [x / y]


def _op_pow(args, attrs):
    return [torch.pow(args[0], args[1])]


def _op_sqrt(args, attrs):
    return [torch.sqrt(args[0])]


def _op_erf(args, attrs):
    return [torch.erf(args[0])]


def _op_softmax(args, attrs):
    return [F.softmax(args[0], dim=attrs.get("axis", -1))]


def _op_matmul(args, attrs):
    return [torch.matmul(args[0], args[1])]


def _op_cast(args, attrs):
    return [args[0].to(_DTYPE[int(attrs["to"])])]


def _op_concat(args, attrs):
    return [torch.cat(args, dim=attrs["axis"])]


def _op_equal(args, attrs):
    return [torch.eq(args[0], args[1])]


def _op_not(args, attrs):
    return [torch.logical_not(args[0])]


def _op_where(args, attrs):
    return [torch.where(args[0], args[1], args[2])]


def _op_expand(args, attrs):
    return [torch.broadcast_to(args[0], tuple(int(v) for v in args[1].tolist()))]


def _op_reshape(args, attrs):
    data, shape = args[0], args[1]
    dims = [int(v) for v in shape.tolist()]
    if not int(attrs.get("allowzero", 0)):
        dims = [data.shape[i] if d == 0 else d for i, d in enumerate(dims)]
    return [data.reshape(dims)]


def _op_transpose(args, attrs):
    return [args[0].permute(*attrs["perm"])]


def _op_unsqueeze(args, attrs):
    data = args[0]
    axes = args[1].tolist() if len(args) > 1 and args[1] is not None else attrs.get("axes", [])
    for axis in sorted(int(a) for a in axes):
        data = torch.unsqueeze(data, axis)
    return [data]


def _op_squeeze(args, attrs):
    data = args[0]
    axes = args[1].tolist() if len(args) > 1 and args[1] is not None else attrs.get("axes")
    if axes:
        for axis in sorted((int(a) % data.dim() for a in axes), reverse=True):
            data = torch.squeeze(data, axis)
    else:
        data = torch.squeeze(data)
    return [data]


def _op_shape(args, attrs):
    data = args[0]
    shape = list(data.shape)
    start = int(attrs.get("start", 0))
    end = attrs.get("end")
    end = len(shape) if end is None else int(end)
    return [torch.tensor(shape[start:end], dtype=torch.int64, device=data.device)]


def _op_gather(args, attrs):
    data, indices = args[0], args[1]
    axis = int(attrs.get("axis", 0)) % data.dim()
    if bool((indices < 0).any()):
        indices = indices % data.shape[axis]
    if indices.dim() == 0:
        return [data.index_select(axis, indices.reshape(1)).squeeze(axis)]
    out_shape = list(data.shape[:axis]) + list(indices.shape) + list(data.shape[axis + 1 :])
    return [data.index_select(axis, indices.reshape(-1)).reshape(out_shape)]


def _op_slice(args, attrs):
    data = args[0]
    starts = [int(v) for v in args[1].tolist()]
    ends = [int(v) for v in args[2].tolist()]
    axes = [int(v) for v in args[3].tolist()] if len(args) > 3 and args[3] is not None else list(range(len(starts)))
    steps = [int(v) for v in args[4].tolist()] if len(args) > 4 and args[4] is not None else [1] * len(starts)
    for start, end, axis, step in zip(starts, ends, axes, steps):
        axis %= data.dim()
        # python's slice.indices() applies the ONNX clamping rules; torch itself
        # does not accept negative steps, so those use index_select.
        begin, stop, stride = slice(start, end, step).indices(data.shape[axis])
        if stride == 1:
            data = data.narrow(axis, begin, max(0, stop - begin))
        else:
            index = torch.arange(begin, stop, stride, device=data.device)
            data = data.index_select(axis, index)
    return [data]


def _op_pad(args, attrs):
    data = args[0]
    pads = [int(v) for v in args[1].tolist()]
    mode = attrs.get("mode", "constant")
    value = float(args[2].item()) if len(args) > 2 and args[2] is not None else 0.0
    axes = [int(v) for v in args[3].tolist()] if len(args) > 3 and args[3] is not None else None
    rank = data.dim()
    if axes is None:
        begins, ends = pads[:rank], pads[rank:]
    else:
        begins, ends = [0] * rank, [0] * rank
        for i, axis in enumerate(axes):
            begins[axis % rank] = pads[i]
            ends[axis % rank] = pads[len(axes) + i]
    pad_list = []
    for axis in reversed(range(rank)):
        pad_list.extend([begins[axis], ends[axis]])
    if mode == "constant":
        return [F.pad(data, pad_list, mode="constant", value=value)]
    return [F.pad(data, pad_list, mode={"reflect": "reflect", "edge": "replicate", "wrap": "circular"}[mode])]


def _op_reducemean(args, attrs):
    data = args[0]
    axes = attrs.get("axes")
    keepdims = bool(int(attrs.get("keepdims", 1)))
    if axes is None:
        return [torch.mean(data)]
    return [torch.mean(data, dim=[int(a) for a in axes], keepdim=keepdims)]


def _op_constantofshape(args, attrs):
    shape = [int(v) for v in args[0].tolist()]
    return [torch.full(shape, attrs.get("value", 0.0), dtype=_DTYPE[int(attrs.get("dtype", 1))], device=args[0].device)]


def _op_scatternd(args, attrs):
    data, indices, updates = args[0], args[1], args[2]
    index = tuple(indices[..., k] for k in range(int(indices.shape[-1])))
    return [torch.index_put(data, index, updates)]


def _op_conv(args, attrs):
    data, weight = args[0], args[1]
    bias = args[2] if len(args) > 2 and args[2] is not None else None
    rank = data.dim() - 2
    pads = attrs.get("pads", [0] * (2 * rank))
    if any(pads):
        pad_list = []
        for axis in reversed(range(rank)):
            pad_list.extend([pads[axis], pads[axis + rank]])
        data = F.pad(data, pad_list)
    conv = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}[rank]
    return [
        conv(
            data,
            weight,
            bias,
            stride=tuple(attrs.get("strides", [1] * rank)),
            dilation=tuple(attrs.get("dilations", [1] * rank)),
            groups=int(attrs.get("group", 1)),
        )
    ]


_OPS = {
    "Add": _op_add,
    "Sub": _op_sub,
    "Mul": _op_mul,
    "Div": _op_div,
    "Pow": _op_pow,
    "Sqrt": _op_sqrt,
    "Erf": _op_erf,
    "Softmax": _op_softmax,
    "MatMul": _op_matmul,
    "Cast": _op_cast,
    "Concat": _op_concat,
    "Equal": _op_equal,
    "Not": _op_not,
    "Where": _op_where,
    "Expand": _op_expand,
    "Reshape": _op_reshape,
    "Transpose": _op_transpose,
    "Unsqueeze": _op_unsqueeze,
    "Squeeze": _op_squeeze,
    "Shape": _op_shape,
    "Gather": _op_gather,
    "Slice": _op_slice,
    "Pad": _op_pad,
    "ReduceMean": _op_reducemean,
    "ConstantOfShape": _op_constantofshape,
    "ScatterND": _op_scatternd,
    "Conv": _op_conv,
}
