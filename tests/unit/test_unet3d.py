"""CPU regression tests for the configurable 3D U-Net layer."""

from math import prod

import pytest
import torch

from xmetai.layers.unet3d import UNet3D


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("channels", "pool_kernel_size", "grid_shape", "deepest_grid"),
    [
        pytest.param((3,), (1, 2, 2), (3, 7, 9), None, id="single-stage"),
        pytest.param((3, 5, 7), (1, 2, 2), (3, 9, 11), (3, 1, 1), id="preserve-depth"),
        pytest.param((3, 6), (2, 2, 1), (5, 7, 9), (1, 1, 9), id="pool-depth"),
    ],
)
def test_unet3d_restores_grid_and_propagates_gradients(cpu_device, channels, pool_kernel_size, grid_shape, deepest_grid):
    depth, height, width = grid_shape
    layer = UNet3D(2, 4, channels=channels, pool_kernel_size=pool_kernel_size).to(cpu_device)
    # Positive weights and inputs keep ReLU paths active during the gradient check.
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.fill_(0.01)
    input_shape = (2, depth, 2, height, width)
    inputs = torch.linspace(0.25, 0.75, prod(input_shape), device=cpu_device).reshape(input_shape).requires_grad_()

    decoder_input_grids = []

    def record_decoder_input(_module, args):
        decoder_input_grids.append(tuple(args[0].shape[-3:]))

    if deepest_grid is None:
        output = layer(inputs)
    else:
        with layer.get_submodule("decoder1").register_forward_pre_hook(record_decoder_input):
            output = layer(inputs)
        assert decoder_input_grids == [deepest_grid]

    assert output.shape == (2, depth, 4, height, width)
    assert torch.isfinite(output).all()
    output.square().mean().backward()

    for name, tensor in (("input", inputs), *layer.named_parameters()):
        gradient = tensor.grad
        assert gradient is not None, name
        assert torch.isfinite(gradient).all(), name
        assert torch.count_nonzero(gradient) > 0, name
