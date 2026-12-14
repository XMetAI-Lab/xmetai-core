"""Variable-wise reconstruction using the original TongYun entry point.

@Author  : Liu Junjie @ Anhui Climate Center
@Email   : junjie.liu.china@foxmail.com
"""

import numpy as np
import pytest
import torch

from xmetai.models.tongyun import TongYun


def _model(**overrides):
    names = ["q500", "z500", "u500"]
    params = dict(
        in_names=names,
        test_names=names,
        in_chans=3,
        out_chans=3,
        in_frames=2,
        out_frames=1,
        embed_dim=8,
        image_size=(4, 4),
        patch_size=1,
        window_size=2,
        encoder_depths=[1],
        decoder_depths=[1],
        num_heads=1,
        vt_num_heads=1,
        vt_num_layers=0,
        drop_mcmc=0,
        test_frames=[1],
        test_chans=[0, 1, 2],
        device="cpu",
        buffers={"mean": np.zeros((3, 1, 1), np.float32), "std": np.ones((3, 1, 1), np.float32), "weight": np.ones((1, 4, 4), np.float32)},
        group_var_map={"mixed": ["z500", "q500"], "wind": ["u500"]},
        group_recon_modes={"mixed": "variable-wise", "wind": "absolute"},
        variable_recon_mode={"mixed": {"z500": "residual"}},
    )
    params.update(overrides)
    return TongYun(**params)


@pytest.mark.parametrize("out_frames", [1, 2])
def test_mixed_encoding_and_inverse(out_frames):
    model = _model(in_frames=3, out_frames=out_frames, test_frames=list(range(1, out_frames + 1)))
    history = torch.arange(9.0).reshape(1, 3, 3, 1, 1).square().expand(-1, -1, -1, 4, 4)
    assert model.residual_vae_indices == [1]
    encoded = model._prepare_group_input(history, 0)
    a, b, c = history[:, :, 1].unbind(dim=1)
    expected = [a, b - a, c - a] if out_frames == 1 else [c, c - b, c - a]
    torch.testing.assert_close(encoded[:, :, 0], torch.stack(expected, dim=1))
    torch.testing.assert_close(encoded[:, :, 1], history[:, :, 0])
    torch.testing.assert_close(model._prepare_group_input(history, 1), history[:, :, 2:3])
    decoded = [torch.ones(1, out_frames, 2, 4, 4), torch.zeros(1, out_frames, 1, 4, 4)]
    output = model._assemble_prediction(decoded, history)
    torch.testing.assert_close(output[:, :, 0], torch.ones_like(output[:, :, 0]))
    torch.testing.assert_close(output[:, :, 1], (c + 1).unsqueeze(1).expand_as(output[:, :, 1]))
    torch.testing.assert_close(output[:, :, 2], torch.zeros_like(output[:, :, 2]))


@pytest.mark.parametrize("mode", ["absolute", "residual"])
def test_uniform_modes_and_checkpoint_compatibility(mode):
    baseline = _model(group_recon_modes={"mixed": mode}, variable_recon_mode=None)
    mixed = _model(variable_recon_mode={"mixed": {"q500": mode, "z500": mode, "absent": "absolute"}})
    mixed.load_state_dict(baseline.state_dict(), strict=True)
    history = torch.randn(1, 2, 3, 4, 4)
    torch.testing.assert_close(baseline._prepare_group_input(history, 0), mixed._prepare_group_input(history, 0))
    assert baseline.residual_vae_indices == mixed.residual_vae_indices


def test_multiple_variable_wise_groups_encode_and_assemble():
    names = ["z500", "q500", "u500", "v500"]
    model = TongYun(
        in_names=names,
        test_names=names,
        in_chans=4,
        out_chans=4,
        in_frames=2,
        out_frames=1,
        embed_dim=8,
        image_size=(4, 4),
        patch_size=1,
        window_size=2,
        encoder_depths=[1],
        decoder_depths=[1],
        num_heads=1,
        vt_num_heads=1,
        vt_num_layers=0,
        drop_mcmc=0,
        test_frames=[1],
        test_chans=[0, 1, 2, 3],
        device="cpu",
        buffers={"mean": np.zeros((4, 1, 1), np.float32), "std": np.ones((4, 1, 1), np.float32), "weight": np.ones((1, 4, 4), np.float32)},
        group_var_map={"thermo": ["z500", "q500"], "wind": ["u500", "v500"]},
        group_recon_modes={"thermo": "variable-wise", "wind": "variable-wise"},
        variable_recon_mode={"thermo": {"z500": "residual"}, "wind": {"u500": "residual", "v500": "residual"}},
    )
    assert model.residual_vae_indices == [0, 2, 3]

    history = torch.randn(1, 2, 4, 4, 4)
    thermo = model._prepare_group_input(history, 0)
    torch.testing.assert_close(
        thermo[:, :, 0],
        torch.cat([history[:, :1, 0], history[:, 1:, 0] - history[:, :1, 0]], dim=1),
    )
    torch.testing.assert_close(thermo[:, :, 1], history[:, :, 1])
    wind = model._prepare_group_input(history, 1)
    for channel in (2, 3):
        torch.testing.assert_close(
            wind[:, :, channel - 2],
            torch.cat([history[:, :1, channel], history[:, 1:, channel] - history[:, :1, channel]], dim=1),
        )

    decoded = [
        torch.cat([torch.ones(1, 1, 1, 4, 4), torch.zeros(1, 1, 1, 4, 4)], dim=2),
        torch.zeros(1, 1, 2, 4, 4),
    ]
    output = model._assemble_prediction(decoded, history)
    torch.testing.assert_close(output[:, :, 0], history[:, -1:, 0] + 1)
    torch.testing.assert_close(output[:, :, 1], torch.zeros_like(output[:, :, 1]))
    torch.testing.assert_close(output[:, :, 2], history[:, -1:, 2])
    torch.testing.assert_close(output[:, :, 3], history[:, -1:, 3])


def test_variable_wise_masks_are_not_persisted():
    model = _model()
    assert not any("_variable_mask" in key for key in model.state_dict())
    baseline = _model(group_recon_modes={"mixed": "absolute"}, variable_recon_mode=None)
    model.load_state_dict(baseline.state_dict(), strict=True)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"group_recon_modes": {"mixed": "hybrid"}}, "group_recon_modes"),
        ({"variable_recon_mode": {}}, "requires a non-empty"),
        ({"variable_recon_mode": {"mixed": {}}}, "requires a non-empty"),
        ({"variable_recon_mode": {"mixed": {"u500": "residual"}}}, "does not belong"),
        ({"variable_recon_mode": {"mixed": {"q500": "hybrid"}}}, "must be 'absolute' or 'residual'"),
        ({"group_recon_modes": {"mixed": "absolute"}}, "only valid"),
        ({"variable_recon_mode": {"missing": {"q500": "residual"}}}, "Unknown feature group"),
        ({"in_names": ["q500", "q500", "u500"]}, "duplicated variables"),
        (
            {
                "group_var_map": {"a": ["z500"], "b": ["q500", "u500"]},
                "group_recon_modes": {"a": "variable-wise", "b": "variable-wise"},
                "variable_recon_mode": {"a": {"z500": "residual"}},
            },
            "requires a non-empty",
        ),
    ],
)
def test_invalid_config(overrides, message):
    with pytest.raises(ValueError, match=message):
        _model(**overrides)


def test_mixed_forecast_loss_backpropagates():
    model = _model()
    losses = model({"inputs": torch.randn(1, 2, 3, 4, 4), "targets": torch.randn(1, 1, 3, 4, 4), "times": torch.tensor([0]), "future_frames": 1})
    loss = sum(losses.values())
    assert torch.isfinite(loss)
    loss.backward()
    for module in [*model.vae_encoder_group, *model.decoder_group]:
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
