"""Configurable 3D U-Net with full-resolution skip fusion."""

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["UNet3D"]


class UNet3D(nn.Module):
    """Map (B, D, C, H, W) to the same grid with new output channels.

    Each entry in channels defines an encoder width and a pooling step.
    The pooling kernel also sets the stride along (D, H, W).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        channels: Sequence[int],
        pool_kernel_size: Sequence[int],
    ) -> None:
        super().__init__()
        if not channels or min(channels) < 1:
            raise ValueError("channels must contain at least one positive encoder width.")
        if len(pool_kernel_size) != 3 or min(pool_kernel_size) < 1:
            raise ValueError("pool_kernel_size must contain three positive values for (D, H, W).")
        self.pool_kernel_size = tuple(pool_kernel_size)
        channels = tuple(channels)

        # Keep the stage names and registration order used by saved checkpoints.
        self._encoder_names = tuple(f"encoder{index}" for index in range(1, len(channels) + 1))
        self._decoder_names = tuple(f"decoder{index}" for index in range(1, len(channels)))
        for name, in_width, out_width in zip(self._encoder_names, (in_channels, *channels), channels):
            self.add_module(name, nn.Conv3d(in_width, out_width, 3, padding=1))

        decoder_widths = channels[::-1]
        for name, in_width, out_width in zip(self._decoder_names, decoder_widths, decoder_widths[1:]):
            self.add_module(name, nn.Conv3d(in_width, out_width, 3, padding=1))

        self.fullres_decoder = nn.Conv3d(channels[0] * 2, channels[0], 3, padding=1)
        self.head = nn.Conv3d(channels[0], out_channels, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _pool(self, x: torch.Tensor) -> torch.Tensor:
        return F.max_pool3d(x, kernel_size=self.pool_kernel_size, stride=self.pool_kernel_size)

    @staticmethod
    def _upsample(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=reference.shape[-3:], mode="trilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1, 3, 4).contiguous()

        fullres_skip = F.relu(self.get_submodule(self._encoder_names[0])(x))
        x = self._pool(fullres_skip)
        skips = []
        for name in self._encoder_names[1:]:
            skips.append(x)
            x = F.relu(self._pool(self.get_submodule(name)(x)))

        for name, skip in zip(self._decoder_names, reversed(skips)):
            x = F.relu(self._upsample(self.get_submodule(name)(x), skip)) + skip
        x = self._upsample(x, fullres_skip)
        x = F.relu(self.fullres_decoder(torch.cat((x, fullres_skip), dim=1)))
        x = self.head(x)
        return x.permute(0, 2, 1, 3, 4).contiguous()
