"""Pangu-Weather adapted to the XMetAI training contract.

Pangu-Weather: https://arxiv.org/abs/2211.02556

The network (``PanguNet``) is defined here with plain ``nn.Module`` layers
following the paper / official pseudocode, so it can be modified, trained and
fine-tuned.  The official release ships ONNX only; ``tools/convert_pangu_onnx.py``
copies the ONNX weights into this module's ``state_dict`` (``*.pth``).

Channel contract:
    upper  : Z, Q, T, U, V on 1000..50 hPa      (5 x 13)
    surface: MSL, U10, V10, T2M                 (4)
``PanguNet`` takes / returns physical units (like the official model it holds
its own normalization statistics as buffers); the predictor converts from / to
the XMetAI-normalized space around it.
"""

import logging
import math
import os
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from xmetai.core.base_predictor import BasePredictor
from xmetai.loss import charbonnier_loss
from xmetai.registries import MODELS

__all__ = ["PanguNet", "PanguWeather"]

UPPER_VARS = ("z", "q", "t", "u", "v")
LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)
SURFACE_VARS = ("msl", "u10m", "v10m", "t2m")
GRID = (721, 1440)
N_UPPER = len(UPPER_VARS) * len(LEVELS)

PATCH = (2, 4, 4)
WINDOW = (2, 6, 12)
CKPT_FORMAT = "xmetai-pangu-native-v1"


def _ceil_to(value, multiple):
    return -(-value // multiple) * multiple


@lru_cache(maxsize=None)
def _position_index():
    """Index into the compact Earth-specific bias table, (N*N,), N = prod(WINDOW)."""
    wz, wh, ww = WINDOW
    zi, hi, wi = (np.arange(n) for n in WINDOW)
    zj, hj = -np.arange(wz) * wz, -np.arange(wh) * wh
    c1 = np.stack(np.meshgrid(zi, hi, wi, indexing="ij")).reshape(3, -1)
    c2 = np.stack(np.meshgrid(zj, hj, wi, indexing="ij")).reshape(3, -1)
    coords = (c1[:, :, None] - c2[:, None, :]).transpose(1, 2, 0).copy()
    coords[..., 2] += ww - 1
    coords[..., 1] *= 2 * ww - 1
    coords[..., 0] *= (2 * ww - 1) * wh * wh
    return torch.from_numpy(coords.sum(-1).reshape(-1)).long()


def bias_table_size():
    return (2 * WINDOW[2] - 1) * WINDOW[1] ** 2 * WINDOW[0] ** 2


@lru_cache(maxsize=None)
def _shift_mask(z, h):
    """Swin-style attention mask (nT, N, N) for shifted windows on a padded (z, h) grid."""
    wz, wh, ww = WINDOW
    region = torch.zeros(z, h)
    count = 0
    for zs in (slice(0, -wz), slice(-wz, -(wz // 2)), slice(-(wz // 2), None)):
        for hs in (slice(0, -wh), slice(-wh, -(wh // 2)), slice(-(wh // 2), None)):
            region[zs, hs] = count
            count += 1
    region = region.view(z // wz, wz, h // wh, wh).permute(0, 2, 1, 3).reshape(-1, wz, wh, 1)
    region = region.expand(-1, wz, wh, ww).reshape(region.shape[0], -1)
    return (region[:, :, None] != region[:, None, :]).float() * -100.0


class Mlp(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class EarthAttention3D(nn.Module):
    """3D window attention with a per-window-type Earth-specific bias."""

    def __init__(self, dim, heads, n_types):
        super().__init__()
        self.dim, self.heads, self.n_types = dim, heads, n_types
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.earth_bias = nn.Parameter(torch.zeros(bias_table_size(), n_types, heads))
        nn.init.trunc_normal_(self.earth_bias, std=0.02)
        self.register_buffer("position_index", _position_index(), persistent=False)

    def forward(self, x, mask=None):
        """x: (B*Wn, nT, N, C); mask: (nT, N, N) or None."""
        bw, n_types, n, c = x.shape
        qkv = self.qkv(x).view(bw, n_types, n, 3, self.heads, c // self.heads)
        q, k, v = (t.reshape(bw, n_types * self.heads, n, c // self.heads) for t in qkv.permute(3, 0, 1, 4, 2, 5))
        bias = self.earth_bias[self.position_index].view(n, n, n_types, self.heads).permute(2, 3, 0, 1)
        if mask is not None:
            bias = bias + mask[:, None]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.reshape(1, n_types * self.heads, n, n).to(q.dtype))
        out = out.view(bw, n_types, self.heads, n, -1).permute(0, 1, 3, 2, 4).reshape(bw, n_types, n, c)
        return self.proj(out)


class EarthSpecificBlock(nn.Module):
    """Post-norm Swin-style 3D block; odd blocks use shifted windows."""

    def __init__(self, dim, heads, grid, shifted):
        super().__init__()
        self.shifted = shifted
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim)
        self.pad = tuple(_ceil_to(g, w) - g for g, w in zip(grid, WINDOW))
        z, h, _ = (g + p for g, p in zip(grid, self.pad))
        self.attn = EarthAttention3D(dim, heads, (z // WINDOW[0]) * (h // WINDOW[1]))
        if shifted:
            self.register_buffer("mask", _shift_mask(z, h), persistent=False)

    def _windows(self, x):
        b, z, h, w, c = x.shape
        wz, wh, ww = WINDOW
        x = x.view(b, z // wz, wz, h // wh, wh, w // ww, ww, c).permute(0, 5, 1, 3, 2, 4, 6, 7)
        return x.reshape(b * (w // ww), (z // wz) * (h // wh), wz * wh * ww, c)

    def _merge(self, x, shape):
        b, z, h, w, c = shape
        wz, wh, ww = WINDOW
        x = x.view(b, w // ww, z // wz, h // wh, wz, wh, ww, c).permute(0, 2, 4, 3, 5, 1, 6, 7)
        return x.reshape(b, z, h, w, c)

    def _attention(self, x):
        _, z, h, w, _ = x.shape
        x = F.pad(x, (0, 0, 0, self.pad[2], 0, self.pad[1], 0, self.pad[0]))
        shape = x.shape
        shift = tuple(s // 2 for s in WINDOW)
        if self.shifted:
            x = torch.roll(x, shifts=tuple(-s for s in shift), dims=(1, 2, 3))
        x = self._merge(self.attn(self._windows(x), self.mask if self.shifted else None), shape)
        if self.shifted:
            x = torch.roll(x, shifts=shift, dims=(1, 2, 3))
        return x[:, :z, :h, :w]

    def forward(self, x):
        x = x + self.norm1(self._attention(x))
        return x + self.norm2(self.mlp(x))


class EarthSpecificLayer(nn.Module):
    def __init__(self, depth, dim, heads, grid):
        super().__init__()
        self.blocks = nn.ModuleList([EarthSpecificBlock(dim, heads, grid, shifted=i % 2 == 1) for i in range(depth)])
        self.gradient_checkpointing = False

    def forward(self, x):
        for block in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return x


class DownSample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.linear = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        b, z, h, w, c = x.shape
        x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        h, w = x.shape[2], x.shape[3]
        x = x.view(b, z, h // 2, 2, w // 2, 2, c).permute(0, 1, 2, 4, 3, 5, 6).reshape(b, z, h // 2, w // 2, 4 * c)
        return self.linear(self.norm(x))


class UpSample(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim * 4, bias=False)
        self.norm = nn.LayerNorm(out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim, bias=False)

    def forward(self, x, size):
        b, z, h, w, _ = x.shape
        x = self.linear1(x)
        x = x.view(b, z, h, w, 2, 2, -1).permute(0, 1, 2, 4, 3, 5, 6).reshape(b, z, 2 * h, 2 * w, -1)
        x = x[:, :, : size[0], : size[1]]
        return self.linear2(self.norm(x))


class PanguNet(nn.Module):
    """Pangu-Weather backbone working on physical units.

    ``forward(upper, surface)`` takes ``upper`` (B, 5, L, H, W) and ``surface``
    (B, 4, H, W) in physical units and returns the advanced fields in the same
    layout.  Normalization statistics and the constant input fields (the 6th
    upper-air channel and the land-mask / soil-type / topography surface
    channels) are stored as buffers in the checkpoint.
    """

    def __init__(self, n_levels=13, height=721, width=1440, embed_dim=192, depths=(2, 6, 6, 2), heads=(6, 12, 12, 6)):
        super().__init__()
        self.n_levels, self.height, self.width = n_levels, height, width
        pz, ph, pw = PATCH
        self.pad_level = _ceil_to(n_levels, pz) - n_levels
        self.pad_lat = _ceil_to(height, ph) - height
        if width % pw:
            raise ValueError(f"width must be a multiple of {pw}")
        grid = (1 + (n_levels + self.pad_level) // pz, (height + self.pad_lat) // ph, width // pw)
        down = (grid[0], math.ceil(grid[1] / 2), math.ceil(grid[2] / 2))
        self.grid = grid

        self.register_buffer("upper_mean", torch.zeros(5, n_levels))
        self.register_buffer("upper_std", torch.ones(5, n_levels))
        self.register_buffer("surface_mean", torch.zeros(4))
        self.register_buffer("surface_std", torch.ones(4))
        self.register_buffer("upper_static", torch.zeros(1, n_levels, height, width))
        self.register_buffer("surface_static", torch.zeros(3, height + self.pad_lat, width))

        self.embed_upper = nn.Conv3d(6, embed_dim, PATCH, PATCH)
        self.embed_surface = nn.Conv2d(7, embed_dim, PATCH[1:], PATCH[1:])
        self.layer1 = EarthSpecificLayer(depths[0], embed_dim, heads[0], grid)
        self.downsample = DownSample(embed_dim)
        self.layer2 = EarthSpecificLayer(depths[1], embed_dim * 2, heads[1], down)
        self.layer3 = EarthSpecificLayer(depths[2], embed_dim * 2, heads[2], down)
        self.upsample = UpSample(embed_dim * 2, embed_dim)
        self.layer4 = EarthSpecificLayer(depths[3], embed_dim, heads[3], grid)
        self.recover_upper = nn.Linear(embed_dim * 2, 5 * pz * ph * pw)
        self.recover_surface = nn.Linear(embed_dim * 2, 4 * ph * pw)

    def set_gradient_checkpointing(self, enabled):
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            layer.gradient_checkpointing = bool(enabled)

    def set_bias_trainable(self, trainable):
        for name, param in self.named_parameters():
            if name.endswith("earth_bias"):
                param.requires_grad_(trainable)

    def _embed(self, upper, surface):
        b = upper.shape[0]
        upper = (upper - self.upper_mean[None, :, :, None, None]) / self.upper_std[None, :, :, None, None]
        upper = torch.cat([upper, self.upper_static.expand(b, -1, -1, -1, -1)], dim=1)
        upper = F.pad(upper, (0, 0, 0, self.pad_lat, 0, self.pad_level))
        surface = (surface - self.surface_mean[None, :, None, None]) / self.surface_std[None, :, None, None]
        surface = F.pad(surface, (0, 0, 0, self.pad_lat))
        surface = torch.cat([surface, self.surface_static.expand(b, -1, -1, -1)], dim=1)
        upper = self.embed_upper(upper)
        surface = self.embed_surface(surface).unsqueeze(2)
        return torch.cat([surface, upper], dim=2).permute(0, 2, 3, 4, 1).contiguous()

    def _recover(self, x):
        b, z, h, w, _ = x.shape
        pz, ph, pw = PATCH
        upper = self.recover_upper(x[:, 1:]).view(b, z - 1, h, w, 5, pz, ph, pw)
        upper = upper.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(b, 5, (z - 1) * pz, h * ph, w * pw)
        surface = self.recover_surface(x[:, 0]).view(b, h, w, 4, ph, pw)
        surface = surface.permute(0, 3, 1, 4, 2, 5).reshape(b, 4, h * ph, w * pw)
        upper = upper[:, :, : self.n_levels, : self.height]
        surface = surface[:, :, : self.height]
        upper = upper * self.upper_std[None, :, :, None, None] + self.upper_mean[None, :, :, None, None]
        surface = surface * self.surface_std[None, :, None, None] + self.surface_mean[None, :, None, None]
        return upper, surface

    def forward(self, upper, surface):
        x = self._embed(upper, surface)
        x = self.layer1(x)
        skip = x
        x = self.layer2(self.downsample(x))
        x = self.layer3(x)
        x = self.layer4(self.upsample(x, skip.shape[2:4]))
        return self._recover(torch.cat([skip, x], dim=-1))

    @classmethod
    def from_checkpoint(cls, path, **kwargs):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not (isinstance(ckpt, dict) and ckpt.get("format") == CKPT_FORMAT):
            raise ValueError(f"{path} is not a native Pangu checkpoint; convert the ONNX file with tools/convert_pangu_onnx.py")
        net = cls(**{**ckpt.get("config", {}), **kwargs})
        net.load_state_dict(ckpt["state_dict"])
        return net


@MODELS.register()
class PanguWeather(BasePredictor):
    """Deterministic 6h Pangu-Weather predictor backed by the native ``PanguNet``.

    Args:
        ckpt_6h: ``.pth`` produced by ``tools/convert_pangu_onnx.py`` from
            ``pangu_weather_6.onnx``.
        ckpt_24h: checkpoint converted from ``pangu_weather_24.onnx``; only
            loaded when ``use_24h_every > 0``.
        use_24h_every: replace the 6h step by a 24h jump every N steps
            (matches ``inference_iterative.py``; 4 means one 24h jump per day).
        latitude_ascending: set to True when the dataset stores latitude from
            -90 to 90; Pangu expects 90 to -90.
        train_bias: whether the Earth-specific bias tables (``earth_bias``) are
            trainable.
        gradient_checkpointing: recompute each transformer block during
            backward instead of storing its (very large) activations (default
            True while training; ignored for evaluation).
        q_scale: factor converting the dataset's specific humidity to kg/kg, the
            unit Pangu expects (0.001 when the dataset stores g/kg).
    """

    def __init__(
        self,
        ckpt_6h,
        ckpt_24h="",
        use_24h_every=0,
        latitude_ascending=False,
        train_bias=True,
        gradient_checkpointing=True,
        q_scale=1.0,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.logger = logging.getLogger(__name__)
        if self.in_names is None:
            raise ValueError("PanguWeather requires in_names so channels can be mapped by name.")
        if self.out_frames != 1:
            raise ValueError(f"PanguWeather predicts one step at a time, got out_frames={self.out_frames}")
        if self.in_frames != 1:
            raise ValueError(f"PanguWeather takes a single initial state, got in_frames={self.in_frames}")

        self.use_24h_every = int(use_24h_every)
        if self.use_24h_every not in (0, 4):
            raise ValueError("use_24h_every must be 0 (disabled) or 4 (one 24h jump per day) for six-hourly forecasts")
        self.latitude_ascending = bool(latitude_ascending)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.q_scale = float(q_scale)
        if self.q_scale <= 0:
            raise ValueError("q_scale must be positive")
        self._anchor = None

        upper_names = [f"{var}{level}" for var in UPPER_VARS for level in LEVELS]
        surface_names = list(SURFACE_VARS)
        missing = [name for name in upper_names + surface_names if name not in self.in_names]
        if missing:
            raise ValueError(f"in_names is missing Pangu channels: {missing}")
        if len(self.in_names) != N_UPPER + len(SURFACE_VARS):
            raise ValueError(
                f"PanguWeather only supports the required {N_UPPER} upper-air and {len(SURFACE_VARS)} surface channels, " f"got {len(self.in_names)}"
            )
        self.upper_idx = [self.in_names.index(name) for name in upper_names]
        self.surface_idx = [self.in_names.index(name) for name in surface_names]
        self.out_idx = self.upper_idx + self.surface_idx
        if self.out_chans != len(self.in_names):
            raise ValueError(f"out_chans={self.out_chans} must equal len(in_names)={len(self.in_names)}")

        self.net_6h = self._build_net(ckpt_6h, train_bias)
        self.net_24h = None
        if self.use_24h_every > 0 and ckpt_24h:
            self.net_24h = self._build_net(ckpt_24h, train_bias)
        self.logger.info(
            "PanguWeather ready: 6h=%s 24h=%s use_24h_every=%s latitude_ascending=%s train_bias=%s channels=%d",
            os.path.basename(ckpt_6h),
            os.path.basename(ckpt_24h) if self.net_24h is not None else "disabled",
            self.use_24h_every,
            self.latitude_ascending,
            train_bias,
            self.out_chans,
        )

    def _build_net(self, path, train_bias):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"missing converted Pangu checkpoint: {path}")
        net = PanguNet.from_checkpoint(path)
        net.set_gradient_checkpointing(self.gradient_checkpointing)
        net.set_bias_trainable(train_bias)
        return net

    # ------------------------------------------------------------ utilities
    @staticmethod
    def _index_tensor(index, reference):
        return torch.tensor(index, dtype=torch.long, device=reference.device)

    @staticmethod
    def _scale_humidity(upper, factor):
        """Scale the specific-humidity variable (index 1 of the 5 upper variables)."""
        if factor == 1.0:
            return upper
        return torch.cat([upper[:, :1], upper[:, 1:2] * factor, upper[:, 2:]], dim=1)

    def _denormalize(self, x):
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.std.to(device=x.device, dtype=x.dtype)
        return x * std + mean

    def _normalize(self, x):
        mean = self.mean.to(device=x.device, dtype=x.dtype)
        std = self.std.to(device=x.device, dtype=x.dtype)
        return (x - mean) / std

    def _use_24h(self, step):
        return self.net_24h is not None and step is not None and self.use_24h_every > 0 and step % self.use_24h_every == 0

    # -------------------------------------------------------------- forward
    def forward(self, data):
        if not self.training:
            return self.test(data)

        data = self.process_data(data)
        input = data["input"]
        targets = data["targets"]
        future_frames = targets.size(1)
        total_frames = self.start_frames + future_frames

        loss_dict = {}
        for t in range(self.start_frames, total_frames):
            k = t - self.start_frames
            target = targets[:, k : k + self.out_frames]
            input = self.reset_input(input)
            output = self.forward_step(input, step=k + 1)
            step_losses = self.compute_step_loss(output, target)
            for key, value in step_losses.items():
                loss_dict[key] = loss_dict.get(key, 0) + value
            input = torch.cat([input, output], dim=1)[:, -self.in_frames :]

        for key in loss_dict:
            loss_dict[key] = loss_dict[key] / future_frames
        return loss_dict

    def compute_step_loss(self, output, target):
        channel_weights = getattr(self, "channel_weights", None) if "channel_weights" in self._buffers else None
        weight = getattr(self, "weight", None)
        if channel_weights is not None and weight is not None:
            loss_weight = channel_weights * weight
        elif channel_weights is not None:
            loss_weight = channel_weights
        else:
            loss_weight = weight
        return {"loss_rec": charbonnier_loss(output, target, weight=loss_weight)}

    def forward_step(self, input, step=None):
        """Advance one step; ``input`` and the result are XMetAI-normalized (B,T,C,H,W)."""
        x = input[:, -self.in_frames :]
        physical = self._denormalize(x)
        batch, _, _, height, width = physical.shape
        if (height, width) != GRID:
            raise ValueError(f"Pangu expects a {GRID} grid, got {(height, width)}")
        state = physical[:, 0]

        # The official iterative schedule applies the 24h graph to the *anchor*
        # state of the previous jump every ``use_24h_every`` steps, not to the
        # current 6h-advanced state (see inference_iterative.py).
        use_24h = self._use_24h(step)
        if step == 1 or self._anchor is None or self._anchor.shape != state.shape:
            self._anchor = state.detach()
        source = self._anchor if use_24h else state

        upper = source.index_select(1, self._index_tensor(self.upper_idx, state)).reshape(batch, 5, 13, height, width)
        surface = source.index_select(1, self._index_tensor(self.surface_idx, state)).reshape(batch, 4, height, width)
        if self.latitude_ascending:
            upper = upper.flip(-2)
            surface = surface.flip(-2)

        net = self.net_24h if use_24h else self.net_6h
        parameter = next(net.parameters(), None)
        net_dtype = parameter.dtype if parameter is not None else upper.dtype
        upper = upper.to(net_dtype)
        surface = surface.to(net_dtype)
        upper = self._scale_humidity(upper, self.q_scale)

        out_upper, out_surface = net(upper, surface)
        out_upper = self._scale_humidity(out_upper, 1.0 / self.q_scale)
        advanced = torch.cat([out_upper.reshape(batch, N_UPPER, height, width), out_surface], dim=1)
        if self.latitude_ascending:
            advanced = advanced.flip(-2)

        output = state.new_zeros(batch, state.shape[1], height, width)
        output = output.index_copy(1, self._index_tensor(self.out_idx, state), advanced.to(output.dtype))
        if use_24h:
            self._anchor = output.detach()
        return self._normalize(output).unsqueeze(1)

    @torch.no_grad()
    def test_cascade(self, data):
        input = data["input"]
        total_step = max(self.test_frames)
        steps = np.array(self.test_frames) // self.out_frames
        assert sum(self.step_range) <= total_step

        # Keep only the evaluated channels: a 60-frame buffer over all 69 channels
        # at 721x1440 needs ~14 GiB in fp32, while the evaluators only read test_chans.
        height, width = input.shape[-2], input.shape[-1]
        saved_chans = [index % self.out_chans for index in self.test_chans] or list(range(self.out_chans))
        outputs = input.new_zeros(input.shape[0], len(steps), len(saved_chans), height, width)
        forecast_step = 0
        saved_index = 0
        for num_step in self.step_range:
            for _ in range(num_step):
                input = self.reset_input(input)
                forecast_step += 1
                output = self.forward_step(input, step=forecast_step)
                input = torch.cat([input, output], dim=1)[:, -self.in_frames :]
                if forecast_step in steps:
                    outputs[:, saved_index : saved_index + 1] += output[:, :, saved_chans]
                    saved_index += 1
        return outputs
