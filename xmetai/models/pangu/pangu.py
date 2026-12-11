"""Pangu-Weather adapted to the XMetAI training contract.

Pangu-Weather: https://arxiv.org/abs/2211.02556

The official release ships ONNX graphs only.  ``tools/convert_pangu_onnx.py``
turns those graphs into torch checkpoints (``*.pth``) that keep every ONNX
initializer as a trainable parameter, and ``PanguGraph`` (``graph.py``) executes
the very same graph with torch ops.  This gives a numerically equivalent but
fully differentiable Pangu model, so it can be trained / fine-tuned like
AFNONet or TianQuan.

Channel contract:
    upper  : Z, Q, T, U, V on 1000..50 hPa      (5 x 13)
    surface: MSL, U10, V10, T2M                 (4)
The graph works in physical units and carries its own normalization; the
predictor converts from / to the XMetAI-normalized space around it.
"""

import logging
import os

import numpy as np
import torch

from xmetai.core.base_predictor import BasePredictor
from xmetai.loss import charbonnier_loss
from xmetai.registries import MODELS

from .graph import PanguGraph

__all__ = ["PanguWeather"]

UPPER_VARS = ("z", "q", "t", "u", "v")
LEVELS = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50)
SURFACE_VARS = ("msl", "u10m", "v10m", "t2m")
GRID = (721, 1440)
N_UPPER = len(UPPER_VARS) * len(LEVELS)


@MODELS.register()
class PanguWeather(BasePredictor):
    """Deterministic 6h Pangu-Weather predictor backed by a converted torch graph.

    Args:
        ckpt_6h: ``.pth`` produced by ``tools/convert_pangu_onnx.py`` from
            ``pangu_weather_6.onnx``.
        ckpt_24h: checkpoint converted from ``pangu_weather_24.onnx``; only
            loaded when ``use_24h_every > 0``.
        use_24h_every: replace the 6h step by a 24h jump every N steps
            (matches ``inference_iterative.py``; 4 means one 24h jump per day).
        latitude_ascending: set to True when the dataset stores latitude from
            -90 to 90; Pangu expects 90 to -90.
        train_bias: whether the 16 expanded Earth-specific bias tensors
            (``onnx::Add_*``, ~2.5e8 parameters, the bulk of the model) are
            trainable.  Freezing them keeps fine-tuning cheap.
        gradient_checkpointing: recompute the graph during backward instead of
            storing its (very large) attention activations (default True while
            training; ignored for evaluation).
    """

    def __init__(
        self,
        ckpt_6h,
        ckpt_24h="",
        use_24h_every=0,
        latitude_ascending=False,
        train_bias=True,
        gradient_checkpointing=True,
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
        net = PanguGraph.from_checkpoint(path, train_weights=True, gradient_checkpointing=self.gradient_checkpointing)
        if not train_bias:
            net.set_weight_trainable(False)
        return net

    # ------------------------------------------------------------ utilities
    @staticmethod
    def _index_tensor(index, reference):
        return torch.tensor(index, dtype=torch.long, device=reference.device)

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

        fields = []
        for index in range(batch):
            out_upper, out_surface = net(upper[index], surface[index])
            fields.append(torch.cat([out_upper.reshape(N_UPPER, height, width), out_surface.reshape(4, height, width)], dim=0))
        advanced = torch.stack(fields, dim=0)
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
        saved_chans = [index % self.out_chans for index in self.test_chans]
        outputs = input.new_zeros(input.shape[0], len(steps), len(saved_chans), height, width)
        for num_step in self.step_range:
            curr_step = 0
            for step in range(num_step):
                input = self.reset_input(input)
                output = self.forward_step(input, step=step + 1)
                input = torch.cat([input, output], dim=1)[:, -self.in_frames :]
                if step + 1 in steps:
                    outputs[:, curr_step : curr_step + 1] += output[:, :, saved_chans]
                    curr_step += 1
        return outputs
