"""Unit tests for the native Pangu-Weather network and predictor."""

import pytest
import torch

from xmetai.models.pangu import pangu as pangu_module
from xmetai.models.pangu.pangu import CKPT_FORMAT, PanguNet, PanguWeather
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
H, W = 10, 16  # small grid; the latitude is padded and the windows are padded inside the net
TINY = {"n_levels": 13, "height": H, "width": W, "embed_dim": 8, "heads": (2, 2, 2, 2)}


def _tiny_net(seed):
    torch.manual_seed(seed)
    net = PanguNet(**TINY)
    for param in net.parameters():
        torch.nn.init.normal_(param, std=0.2) if param.dim() > 1 else None
    net.upper_mean.fill_(1.0)
    net.upper_std.fill_(2.0)
    net.surface_mean.fill_(-1.0)
    net.surface_std.fill_(0.5)
    return net.eval()


def _save_checkpoint(tmp_path, name, seed):
    path = tmp_path / f"{name}.pth"
    net = _tiny_net(seed)
    torch.save({"format": CKPT_FORMAT, "config": TINY, "state_dict": net.state_dict()}, path)
    return str(path)


def _build_predictor(tmp_path, mean, std, use_24h_every=0, with_24h=False):
    kwargs = {}
    if with_24h:
        kwargs["ckpt_24h"] = _save_checkpoint(tmp_path, "pangu_24h", seed=2)
        kwargs["use_24h_every"] = use_24h_every
    return PanguWeather(
        ckpt_6h=_save_checkpoint(tmp_path, "pangu_6h", seed=1),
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


def _reference_step(net, state):
    """Apply ``net`` to a physical-unit (1, C, H, W) state the way the predictor should."""
    upper = state[:, :65].reshape(1, 5, 13, H, W)
    surface = state[:, 65:]
    out_upper, out_surface = net(upper, surface)
    return torch.cat([out_upper.reshape(1, 65, H, W), out_surface], dim=1)


@pytest.fixture(autouse=True)
def small_grid(monkeypatch):
    monkeypatch.setattr(pangu_module, "GRID", (H, W))


def test_pangu_registered():
    assert MODELS.get("PanguWeather") is PanguWeather


def test_net_shapes_and_state_dict_roundtrip(tmp_path):
    net = PanguNet.from_checkpoint(_save_checkpoint(tmp_path, "net", seed=0)).eval()
    upper, surface = torch.randn(2, 5, 13, H, W), torch.randn(2, 4, H, W)
    with torch.no_grad():
        out_upper, out_surface = net(upper, surface)
    assert out_upper.shape == upper.shape and out_surface.shape == surface.shape
    assert torch.isfinite(out_upper).all() and torch.isfinite(out_surface).all()
    # batched forward equals per-sample forward
    with torch.no_grad():
        single_upper, single_surface = net(upper[1:], surface[1:])
    torch.testing.assert_close(out_upper[1:], single_upper, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out_surface[1:], single_surface, rtol=1e-4, atol=1e-5)


def test_from_checkpoint_rejects_foreign_format(tmp_path):
    path = tmp_path / "foreign.pth"
    torch.save({"spec": {}, "state_dict": {}}, path)
    with pytest.raises(ValueError, match="convert_pangu_onnx"):
        PanguNet.from_checkpoint(str(path))


def test_shift_mask_only_separates_wrapped_regions():
    mask = pangu_module._shift_mask(4, 12)
    n_types, n, _ = mask.shape
    assert (n_types, n) == (2 * 2, 144)
    assert set(mask.unique().tolist()) <= {0.0, -100.0}
    assert (mask == mask.transpose(1, 2)).all()
    assert (mask.diagonal(dim1=1, dim2=2) == 0).all()
    assert (mask[0] == 0).all()  # window away from the wrapped edges
    assert (mask[-1] != 0).any()  # last window mixes wrapped rows


def test_gradient_checkpointing_matches_plain_backward():
    def grads(checkpointing):
        net = _tiny_net(0).train()
        net.set_gradient_checkpointing(checkpointing)
        torch.manual_seed(1)
        upper, surface = torch.randn(1, 5, 13, H, W), torch.randn(1, 4, H, W)
        out_upper, out_surface = net(upper, surface)
        (out_upper.pow(2).mean() + out_surface.pow(2).mean()).backward()
        return {name: p.grad.clone() for name, p in net.named_parameters()}

    plain, checkpointed = grads(False), grads(True)
    assert plain.keys() == checkpointed.keys()
    for name in plain:
        torch.testing.assert_close(plain[name], checkpointed[name], rtol=1e-4, atol=1e-6)


def test_bias_gets_gradient_and_can_be_frozen():
    net = _tiny_net(0).train()
    out_upper, _ = net(torch.randn(1, 5, 13, H, W), torch.randn(1, 4, H, W))
    out_upper.sum().backward()
    assert net.layer1.blocks[0].attn.earth_bias.grad.abs().sum() > 0

    net.set_bias_trainable(False)
    biases = [p for n, p in net.named_parameters() if n.endswith("earth_bias")]
    assert biases and not any(p.requires_grad for p in biases)
    assert all(p.requires_grad for n, p in net.named_parameters() if not n.endswith("earth_bias"))


def test_forward_step_roundtrips_normalization(tmp_path):
    mean = torch.full((len(PANGU_VARS), 1, 1), 3.0)
    std = torch.full((len(PANGU_VARS), 1, 1), 2.0)
    model = _build_predictor(tmp_path, mean.numpy(), std.numpy()).eval()

    inputs = torch.randn(1, 1, len(PANGU_VARS), H, W)
    with torch.no_grad():
        output = model.forward_step(inputs, step=1)
        expected = (_reference_step(model.net_6h, inputs[:, 0] * 2.0 + 3.0) - 3.0) / 2.0

    torch.testing.assert_close(output[:, 0], expected, rtol=1e-4, atol=1e-5)


def test_24h_step_uses_anchor_state(tmp_path):
    mean = torch.zeros(len(PANGU_VARS), 1, 1)
    std = torch.ones(len(PANGU_VARS), 1, 1)
    model = _build_predictor(tmp_path, mean.numpy(), std.numpy(), use_24h_every=4, with_24h=True).eval()

    anchor = torch.randn(1, 1, len(PANGU_VARS), H, W)
    with torch.no_grad():
        state = anchor
        for step in (1, 2, 3):
            state = model.forward_step(state, step=step)
        step4 = model.forward_step(state, step=4)
        expected = _reference_step(model.net_24h, anchor[:, 0])
        latest_state_result = _reference_step(model.net_24h, state[:, 0])

    # Step 4 must run the 24h net on the anchor (step 0), not on the latest 6h output.
    torch.testing.assert_close(step4[:, 0], expected, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(step4[:, 0], latest_state_result, rtol=1e-4, atol=1e-5)


def test_rejects_invalid_24h_interval(tmp_path):
    mean = torch.zeros(len(PANGU_VARS), 1, 1)
    std = torch.ones(len(PANGU_VARS), 1, 1)
    with pytest.raises(ValueError, match="use_24h_every"):
        _build_predictor(tmp_path, mean.numpy(), std.numpy(), use_24h_every=2, with_24h=True)


def test_rejects_extra_channels(tmp_path):
    mean = torch.zeros(len(PANGU_VARS) + 1, 1, 1)
    std = torch.ones(len(PANGU_VARS) + 1, 1, 1)
    checkpoint = _save_checkpoint(tmp_path, "pangu_6h_extra", seed=1)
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


def test_test_cascade_keeps_only_test_channels(tmp_path):
    mean = torch.zeros(len(PANGU_VARS), 1, 1)
    std = torch.ones(len(PANGU_VARS), 1, 1)
    model = _build_predictor(tmp_path, mean.numpy(), std.numpy())
    model.test_frames = [1, 2]
    model.step_range = [2]
    model.eval()

    inputs = torch.randn(1, 1, len(PANGU_VARS), H, W)
    with torch.no_grad():
        outputs = model.test_cascade({"input": inputs})
        first = model.forward_step(inputs, step=1)
        second = model.forward_step(first, step=2)

    assert outputs.shape == (1, 2, len(model.test_chans), H, W)
    torch.testing.assert_close(outputs[:, 0], first[:, 0, :1], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(outputs[:, 1], second[:, 0, :1], rtol=1e-4, atol=1e-5)


def test_test_cascade_all_channels_when_test_chans_empty(tmp_path):
    mean = torch.zeros(len(PANGU_VARS), 1, 1)
    std = torch.ones(len(PANGU_VARS), 1, 1)
    model = _build_predictor(tmp_path, mean.numpy(), std.numpy())
    model.test_chans = []
    model.test_names = []
    model.test_frames = [1]
    model.step_range = [1]
    model.eval()

    inputs = torch.randn(1, 1, len(PANGU_VARS), H, W)
    with torch.no_grad():
        outputs = model.test_cascade({"input": inputs})
        expected = model.forward_step(inputs, step=1)
        processed = model.process_output(outputs)

    assert outputs.shape == (1, 1, len(PANGU_VARS), H, W)
    torch.testing.assert_close(outputs[:, 0], expected[:, 0], rtol=1e-4, atol=1e-5)
    assert processed["output"].shape == outputs.shape


def test_test_cascade_carries_step_and_output_index_across_segments(tmp_path):
    mean = torch.zeros(len(PANGU_VARS), 1, 1)
    std = torch.ones(len(PANGU_VARS), 1, 1)
    model = _build_predictor(tmp_path, mean.numpy(), std.numpy(), use_24h_every=4, with_24h=True).eval()
    model.test_frames = [1, 2, 3, 4]
    model.step_range = [3, 1]

    inputs = torch.randn(1, 1, len(PANGU_VARS), H, W)
    with torch.no_grad():
        outputs = model.test_cascade({"input": inputs})
        step1 = model.forward_step(inputs, step=1)
        step2 = model.forward_step(step1, step=2)
        step3 = model.forward_step(step2, step=3)
        step4 = model.forward_step(step3, step=4)

    assert outputs.shape == (1, 4, len(model.test_chans), H, W)
    for index, step_output in enumerate((step1, step2, step3, step4)):
        torch.testing.assert_close(outputs[:, index], step_output[:, 0, :1], rtol=1e-4, atol=1e-5)
