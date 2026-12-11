"""Unit tests for the Pangu-Weather graph executor and predictor."""

import pytest
import torch

from xmetai.models.pangu import pangu as pangu_module
from xmetai.models.pangu.graph import PanguGraph
from xmetai.models.pangu.pangu import PanguWeather
from xmetai.registries import MODELS

LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
PANGU_VARS = (
    [f"z{level}" for level in LEVELS]
    + [f"q{level}" for level in LEVELS]
    + [f"t{level}" for level in LEVELS]
    + [f"u{level}" for level in LEVELS]
    + [f"v{level}" for level in LEVELS]
    + ["msl", "u10m", "v10m", "t2m"]
)


def _identity_spec(scale: float):
    return {
        "inputs": ["input", "input_surface"],
        "outputs": ["output", "output_surface"],
        "params": [],
        "param_shapes": [],
        "buffers": ["scale"],
        "nodes": [
            {"op": "Mul", "name": "upper", "inputs": ["input", "scale"], "outputs": ["output"], "attrs": {}},
            {"op": "Mul", "name": "surface", "inputs": ["input_surface", "scale"], "outputs": ["output_surface"], "attrs": {}},
        ],
    }


def _save_checkpoint(tmp_path, name: str, scale: float):
    path = tmp_path / f"{name}.pth"
    payload = {"spec": _identity_spec(scale), "state_dict": {"buffers.0": torch.tensor(scale)}}
    torch.save(payload, path)
    return str(path)


def _build_predictor(tmp_path, mean, std, scale=1.0, scale_24h=None, use_24h_every=0):
    kwargs = {}
    if scale_24h is not None:
        kwargs["ckpt_24h"] = _save_checkpoint(tmp_path, "pangu_24h", scale_24h)
        kwargs["use_24h_every"] = use_24h_every
    return PanguWeather(
        ckpt_6h=_save_checkpoint(tmp_path, "pangu_6h", scale),
        in_chans=len(PANGU_VARS),
        out_chans=len(PANGU_VARS),
        in_names=PANGU_VARS,
        in_frames=1,
        out_frames=1,
        members=1,
        step_range=[1],
        test_frames=[1],
        test_chans=[0],
        test_names=["z500"],
        buffers={
            "mean": mean,
            "std": std,
            "channel_weights": torch.ones(len(PANGU_VARS), 1, 1).numpy(),
        },
        device="cpu",
        precision="fp32",
        **kwargs,
    )


def test_pangu_registered():
    assert MODELS.get("PanguWeather") is PanguWeather


def test_forward_step_roundtrips_normalization(tmp_path, monkeypatch):
    monkeypatch.setattr(pangu_module, "GRID", (2, 4))
    mean = torch.full((len(PANGU_VARS), 1, 1), 3.0)
    std = torch.full((len(PANGU_VARS), 1, 1), 2.0)
    model = _build_predictor(tmp_path, mean.numpy(), std.numpy())
    model.eval()

    inputs = torch.arange(len(PANGU_VARS), dtype=torch.float32).reshape(1, 1, -1, 1, 1).expand(1, 1, -1, 2, 4).clone()
    with torch.no_grad():
        output = model.forward_step(inputs, step=1)

    torch.testing.assert_close(output, inputs)


def test_24h_step_uses_anchor_state(tmp_path, monkeypatch):
    monkeypatch.setattr(pangu_module, "GRID", (2, 4))
    mean = torch.zeros(len(PANGU_VARS), 1, 1)
    std = torch.ones(len(PANGU_VARS), 1, 1)
    model = _build_predictor(
        tmp_path,
        mean.numpy(),
        std.numpy(),
        scale=1.0,
        scale_24h=2.0,
        use_24h_every=4,
    )
    model.eval()

    anchor = torch.randn(1, 1, len(PANGU_VARS), 2, 4)
    with torch.no_grad():
        step1 = model.forward_step(anchor, step=1)
        step2 = model.forward_step(step1, step=2)
        step3 = model.forward_step(step2, step=3)
        step4 = model.forward_step(step3, step=4)

    # Steps 1-3 run the 6h graph; step 4 must run the 24h graph on the anchor
    # (step 0), not on the latest 6h output.
    torch.testing.assert_close(step1, anchor)
    torch.testing.assert_close(step2, anchor)
    torch.testing.assert_close(step3, anchor)
    torch.testing.assert_close(step4, 2.0 * anchor)


def test_rejects_invalid_24h_interval(tmp_path):
    mean = torch.zeros(len(PANGU_VARS), 1, 1)
    std = torch.ones(len(PANGU_VARS), 1, 1)
    with pytest.raises(ValueError, match="use_24h_every"):
        _build_predictor(tmp_path, mean.numpy(), std.numpy(), scale_24h=1.0, use_24h_every=2)


def test_rejects_extra_channels(tmp_path):
    mean = torch.zeros(len(PANGU_VARS) + 1, 1, 1)
    std = torch.ones(len(PANGU_VARS) + 1, 1, 1)
    checkpoint = _save_checkpoint(tmp_path, "pangu_6h_extra", 1.0)
    with pytest.raises(ValueError, match="only supports the required"):
        PanguWeather(
            ckpt_6h=checkpoint,
            in_chans=len(PANGU_VARS) + 1,
            out_chans=len(PANGU_VARS) + 1,
            in_names=PANGU_VARS + ["tp"],
            in_frames=1,
            out_frames=1,
            members=1,
            step_range=[1],
            test_frames=[1],
            test_chans=[0],
            test_names=["z500"],
            buffers={
                "mean": mean.numpy(),
                "std": std.numpy(),
                "channel_weights": torch.ones(len(PANGU_VARS) + 1, 1, 1).numpy(),
            },
            device="cpu",
            precision="fp32",
        )


def test_test_cascade_keeps_only_test_channels(tmp_path, monkeypatch):
    monkeypatch.setattr(pangu_module, "GRID", (2, 4))
    mean = torch.zeros(len(PANGU_VARS), 1, 1)
    std = torch.ones(len(PANGU_VARS), 1, 1)
    model = _build_predictor(tmp_path, mean.numpy(), std.numpy())
    model.test_frames = [1, 2]
    model.step_range = [2]
    model.eval()

    inputs = torch.randn(1, 1, len(PANGU_VARS), 2, 4)
    with torch.no_grad():
        outputs = model.test_cascade({"input": inputs})

    assert outputs.shape == (1, 2, len(model.test_chans), 2, 4)
    torch.testing.assert_close(outputs[:, 0], inputs[:, 0, :1])
    torch.testing.assert_close(outputs[:, 1], inputs[:, 0, :1])


def _qkv_spec():
    return {
        "inputs": ["x", "unused"],
        "outputs": ["y", "y"],
        "params": ["w0", "w1", "w2", "b1", "b2"],
        "param_shapes": [[4, 4], [4, 12], [12, 4], [12], [4]],
        "buffers": [],
        "nodes": [
            {"op": "MatMul", "name": "n0", "inputs": ["x", "w0"], "outputs": ["a"], "attrs": {}},
            {"op": "MatMul", "name": "n1", "inputs": ["a", "w1"], "outputs": ["qkv"], "attrs": {}},
            {"op": "Add", "name": "n2", "inputs": ["qkv", "b1"], "outputs": ["c"], "attrs": {}},
            {"op": "Softmax", "name": "n3", "inputs": ["c"], "outputs": ["d"], "attrs": {"axis": -1}},
            {"op": "MatMul", "name": "n4", "inputs": ["d", "w2"], "outputs": ["e"], "attrs": {}},
            {"op": "Add", "name": "n5", "inputs": ["e", "b2"], "outputs": ["y"], "attrs": {}},
        ],
    }


def _qkv_state_dict():
    torch.manual_seed(0)
    return {
        "params.0": torch.randn(4, 4),
        "params.1": torch.randn(4, 12),
        "params.2": torch.randn(12, 4),
        "params.3": torch.randn(12),
        "params.4": torch.randn(4),
    }


def test_gradient_checkpointing_matches_plain_backward():
    def grads(checkpointing):
        model = PanguGraph(_qkv_spec(), _qkv_state_dict(), gradient_checkpointing=checkpointing)
        inputs = torch.randn(3, 4)
        output = model(inputs, inputs)[0]
        output.pow(2).mean().backward()
        return [parameter.grad.detach().clone() for parameter in model.weights]

    plain = grads(False)
    checkpointed = grads(True)
    model = PanguGraph(_qkv_spec(), _qkv_state_dict())
    assert len(model.segments) == 2  # split at the qkv MatMul
    for left, right in zip(plain, checkpointed):
        torch.testing.assert_close(left, right)


def test_set_weight_trainable_only_freezes_expanded_bias():
    spec = {
        "inputs": ["a", "b"],
        "outputs": ["a", "b"],
        "params": ["onnx::Add_1", "w"],
        "param_shapes": [[2], [3]],
        "buffers": [],
        "nodes": [],
    }
    model = PanguGraph(spec, {"params.0": torch.zeros(2), "params.1": torch.ones(3)})
    model.set_weight_trainable(False)
    assert not model.weights[0].requires_grad
    assert model.weights[1].requires_grad
