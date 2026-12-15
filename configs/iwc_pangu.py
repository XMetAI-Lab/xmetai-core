#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pangu-Weather training / fine-tuning config.

The official release ships ONNX only.  Convert the weights once into native
`PanguNet` (xmetai/models/pangu/pangu.py) checkpoints with

    python tools/convert_pangu_onnx.py pangu_weather_6.onnx  checkpoints/pangu_weather_6_native.pth
    python tools/convert_pangu_onnx.py pangu_weather_24.onnx checkpoints/pangu_weather_24_native.pth

``PanguWeather`` then loads those checkpoints as its initial weights and can be
trained / fine-tuned like AFNONet or TianQuan.

Run:
    python -m xmetai.cli.train --config-file configs/iwc_pangu.py --num-gpus 1
    python -m xmetai.cli.train --config-file configs/iwc_pangu.py --eval --num-gpus 1

Environment:
    DATA_DIR              0.25-degree ERA5 zarr root (as for the other iwc_* configs)
    OUTPUT_DIR            training / evaluation output directory
    PANGU_PTH_6H          converted native checkpoint (pangu_weather_6_native.pth)
    PANGU_PTH_24H         converted native checkpoint (pangu_weather_24_native.pth)
    PANGU_USE_24H_EVERY   use the 24h model every N steps (0 disables it)
    PANGU_LAT_ASCENDING   1 when the dataset latitude runs -90 -> 90
    PANGU_Q_SCALE         factor turning the dataset's q into kg/kg (0.001 for g/kg, default)
    PANGU_TRAIN_BIAS      0 freezes the Earth-specific bias tables
    PANGU_GRAD_CHECKPOINT 0 disables per-block recomputation during backward
    PANGU_TRAIN_YEARS     "19500101-00,20231231-18"
    PANGU_TEST_YEARS      "20240101-00,20241231-18" (must be inside DATA_DIR)
"""

import logging
import os

import numpy as np

from xmetai import DATASETS, METRICS, MODELS, build_test_loader, build_train_loader
from xmetai import LazyCall as L

from .iwc_base import (  # noqa: F401
    buffers,
    data_dir,
    dataloader,
    optimizer,
    output_dir,
    scheduler,
    total_batch_size,
    train,
)
from .iwc_base import (
    in_names as base_in_names,
)

logging.basicConfig(level=logging.INFO)

######################################################################
# Model settings
######################################################################
model_name = "PanguWeather"
freq = 6
levels = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]
pangu_vars = [
    *[f"z{level}" for level in levels],
    *[f"q{level}" for level in levels],
    *[f"t{level}" for level in levels],
    *[f"u{level}" for level in levels],
    *[f"v{level}" for level in levels],
    "msl",
    "u10m",
    "v10m",
    "t2m",
]
missing = [name for name in pangu_vars if name not in base_in_names]
if missing:
    raise ValueError(f"dataset is missing Pangu channels: {missing}")

needed_ids = [base_in_names.index(name) for name in pangu_vars]
buffers["channel_weights"] = buffers["channel_weights"][needed_ids]
buffers["mean"] = buffers["mean"][needed_ids]
buffers["std"] = buffers["std"][needed_ids]

in_names = pangu_vars
out_names = pangu_vars
in_chans = len(in_names)
out_chans = len(out_names)
in_frames = 1
out_frames = 1
logid = []
accumid = []
maskid = []

test_names = ["z500", "t2m", "msl", "u10m", "v10m", "t850", "q700"]
test_names = [name for name in test_names if name in out_names]
test_chans = [out_names.index(name) for name in test_names]
test_frames = np.arange(1, 61).tolist()
step_range = [max(test_frames)]

# Directory holding pangu_weather_{6,24}_native.pth. On the training server the
# converted checkpoints live under /workspace/data/fanpy/pangu.
pangu_root = os.environ.get("PANGU_ROOT", "/workspace/project/pangu-weather")
use_24h_every = int(os.environ.get("PANGU_USE_24H_EVERY", "0"))
# The 24h model only runs at step `use_24h_every`; the training rollout must reach it
# or its parameters would never receive gradients (DDP expects every parameter to be used).
train_fcst_frames = max(2, use_24h_every) if use_24h_every else 2
if use_24h_every:
    # do_train() replaces teacher_forcing with a one-step policy when teach_iters <= 0,
    # which would truncate the rollout before the 24h step. Pin the curriculum to the
    # full horizon so both networks receive gradients on every iteration.
    train.teacher_forcing.teach_iters = 1
    train.teacher_forcing.teach_start = use_24h_every
    train.teacher_forcing.teach_steps = use_24h_every
model = L(MODELS.get(model_name))(
    ckpt_6h=os.environ.get("PANGU_PTH_6H", f"{pangu_root}/pangu_weather_6_native.pth"),
    ckpt_24h=os.environ.get("PANGU_PTH_24H", f"{pangu_root}/pangu_weather_24_native.pth"),
    use_24h_every=use_24h_every,
    latitude_ascending=os.environ.get("PANGU_LAT_ASCENDING", "0") == "1",
    # The zarr store keeps q in g/kg (q1000 mean ~7) while Pangu expects kg/kg.
    q_scale=float(os.environ.get("PANGU_Q_SCALE", "0.001")),
    train_bias=os.environ.get("PANGU_TRAIN_BIAS", "1") == "1",
    gradient_checkpointing=os.environ.get("PANGU_GRAD_CHECKPOINT", "1") == "1",
    save_dir=output_dir + "/pred/",
    in_chans=in_chans,
    out_chans=out_chans,
    in_names=in_names,
    in_frames=in_frames,
    out_frames=out_frames,
    members=1,
    step_range=step_range,
    test_frames=test_frames,
    test_chans=test_chans,
    test_names=test_names,
    accumid=accumid,
    logid=logid,
    maskid=maskid,
    zero_accum=True,
    freq=freq,
)
model.buffers = "${buffers}"
model.precision = "fp32"

######################################################################
# Training settings
######################################################################
train.output_dir = output_dir
train.eval_period = 4000
# Keep FSDP parameters in fp32 when FSDP2 + bf16 reduce is enabled: Pangu inputs are
# physical pressures around 1e5 Pa, which lose too much resolution in bf16 before the
# network's internal normalization.
train.fsdp.precision.param_dtype = "fp32"
# The base config assumes one GPU (total batch 1); the loader divides the total batch by
# the world size, so use PANGU_TOTAL_BATCH = number of GPUs for one sample per GPU.
total_batch_size = int(os.environ.get("PANGU_TOTAL_BATCH", total_batch_size))
train.max_iter = int(os.environ.get("PANGU_MAX_ITER", train.max_iter // total_batch_size))

######################################################################
# Data settings
######################################################################
# Keep these inside DATA_DIR's coverage (the 1979-2024 store ends at
# 2024-12-31 18:00).  Override with PANGU_TRAIN_YEARS / PANGU_TEST_YEARS, e.g.
# PANGU_TEST_YEARS=20250101-00,20251215-18 when pointing DATA_DIR at a 2025 store.
train_years = os.environ.get("PANGU_TRAIN_YEARS", "19500101-00,20231231-18").split(",")
test_years = os.environ.get("PANGU_TEST_YEARS", "20240101-00,20241231-18").split(",")
train_times = (train_years[0].strip(), train_years[1].strip())
test_times = (test_years[0].strip(), test_years[1].strip())

dataloader.train = L(build_train_loader)(
    dataset=L(DATASETS.get("MultiZarrDataset"))(
        data_paths=[data_dir],
        hist_frames=in_frames,
        fcst_frames=train_fcst_frames,
        interval=1,
        freq=freq,
        training=True,
        years=train_times,
        in_names=in_names,
    ),
    total_batch_size=total_batch_size,
    num_workers=0,
    pin_memory=False,
)

dataloader.test = L(build_test_loader)(
    dataset=L(DATASETS.get("MultiZarrDataset"))(
        data_paths=[data_dir],
        hist_frames=in_frames,
        fcst_frames=test_frames,
        interval=16,
        freq=freq,
        training=False,
        inference_only=False,
        years=test_times,
        in_names=in_names,
        # Only load the evaluated target channels; all 69 channels are still
        # provided as inputs, but the 60-frame target tensor shrinks from ~16 GiB
        # to ~1.6 GiB per sample.
        target_names=test_names,
    ),
    total_batch_size=total_batch_size,
    num_workers=0,
    pin_memory=False,
)
dataloader.test_names = test_names
dataloader.test_times = test_times
dataloader.test_frames = test_frames

eval_times = [int(frame * freq) for frame in test_frames]
dataloader.evaluator = [
    # MSE supplies the "RMSE/z500" value that BestCheckpointer tracks; without it
    # no model_best.pth is written during training.
    L(METRICS.get("MSE"))(
        test_names=test_names,
        test_times=eval_times,
    ),
    L(METRICS.get("ForecastFidelity"))(
        test_names=test_names,
        test_times=eval_times,
        image_size=(721, 1440),
    ),
]
