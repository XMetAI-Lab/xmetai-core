#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared S2S config for jointly reading atmosphere, ORAS5, and land Zarr stores."""

import os
from datetime import datetime

import numpy as np

from xmetai import (
    LazyConfig,
    get_joint_data_info,
)
from xmetai.recipes import recipe_path

######################################################################
# Global settings
######################################################################
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32,expandable_segments:True"

CONFIG_PATH = os.path.dirname(__file__)
ROOT_PATH = os.path.join(CONFIG_PATH, "../")
data_dir = os.environ.get("DATA_DIR", "/workspace/data/zarr_refresh_v3/s2s.19500101_20260417.c76.1p5.h24.v1")
ocean_dir = os.environ.get("OCEAN_DATA_DIR", "/workspace/data/zarr_refresh_v3/oras5.1993_2024.c88.1p5.h24.v1")
land_dir = os.environ.get("LAND_DATA_DIR", "/workspace/data/zarr_refresh_v3/land.1950_2024.c8.1p5.h24.v1")
ocean_preset = os.environ.get("OCEAN_CHANNEL_PRESET", os.environ.get("EXP_OCEAN_PRESET", "shallow"))
ocean_custom = os.environ.get("OCEAN_CUSTOM_CHANNELS", os.environ.get("EXP_OCEAN_CUSTOM", ""))
output_dir = os.environ.get("OUTPUT_DIR", os.path.join(ROOT_PATH, "output/", os.path.basename(CONFIG_PATH)))
cur_date = datetime.now().strftime("%Y%m%d")

#####################################################################
# Training settings
#####################################################################
lr = float(os.environ.get("LR", 0.0005))
total_batch_size = 1
max_iter = 30 * 20000 // total_batch_size

train = LazyConfig.load(recipe_path("train")).train
optimizer = LazyConfig.load(recipe_path("optim")).AdamW
scheduler = LazyConfig.load(recipe_path("schedule")).cosine_lr

load_from_pretrain = False
if os.path.exists(f"{output_dir}/model_final.pth"):
    train.init_checkpoint = f"{output_dir}/model_best.pth"
    train.teacher_forcing.teach_iters = 100
    train.teacher_forcing.teach_steps = 20
    output_dir += f"/mstep-{cur_date}/"
    lr = 1.28e-5
    max_iter = max_iter // 3
    load_from_pretrain = True
    scheduler.scheduler.end_value = 1e-2

train.ac.enable = True
train.max_iter = max_iter
train.output_dir = output_dir
optimizer.lr = lr
######################################################################
# Model settings
######################################################################
data_info = get_joint_data_info(
    data_dir,
    ocean_dir=ocean_dir,
    land_dir=land_dir,
    ocean_channel_preset=ocean_preset,
    ocean_custom_csv=ocean_custom,
)
in_names = data_info["in_names"]
out_names = data_info["out_names"]
logid = data_info["logid"]
accumid = data_info["accumid"]
maskid = data_info["maskid"]
landid = data_info["landid"]
buffers = data_info["buffers"]
data_paths = data_info["data_paths"]

gt_loss_profiles = LazyConfig.load(recipe_path("gt_loss"), "gt_loss_profiles")
gt_loss_features = gt_loss_profiles["era_s2s"].features

test_names = ["z500", "u200", "u850", "msl", "t2m", "ttr", "tp", "stl1", "swvl1"]
if "sst" in out_names:
    test_names.insert(5, "sst")
elif "ot50" in out_names:
    test_names.insert(5, "ot50")
if "ssh" in out_names:
    test_names.append("ssh")
test_chans = [out_names.index(n) for n in test_names]
test_frames = np.arange(1, 43).tolist()
step_range = [max(test_frames)]

in_chans = len(in_names)
in_frames = 2
out_chans = len(out_names)
freq = 24

pinn_coeffs = {
    "mass": 0.0,
    "geo": 1e2,
    "hydro": 0.0,
    "energy": 0.0,
    "moisture": 1e6,
    "thermal": 0.0,
    "pv": 1e10,
}

depth_list = os.environ.get("DEPTH_LIST", "6,6,12,12")
depths = [int(x) for x in depth_list.split(",") if x.strip().isdigit()]

######################################################################
# Data settings
######################################################################
# ORAS5 starts in 1993; MultiZarrDataset intersects times across stores.
train_times = ("19930101", "20221231")
test_times = ("20230101", "20241231")
dataloader = LazyConfig.load(recipe_path("dataloader"), "zarr_dataloader")(
    data_paths=data_paths,
    train_times=train_times,
    test_times=test_times,
    eval_test_names=test_names,
    test_target_names=test_names,
    in_names=in_names,
    total_batch_size=total_batch_size,
)
if load_from_pretrain:
    dataloader.train.dataset.fcst_frames = train.teacher_forcing.teach_steps

export_onnx = False
if export_onnx:
    from xmetai.data import make_onnx

    train.use_ddp = False
    train.use_fsdp = False
    train.use_fsdp2 = False
    train.ac.enable = False
    dataloader.test.total_batch_size = 1
    dataloader.test.num_workers = 1
    dataloader.test.pin_memory = False
    dataloader.test.dataset.inference_only = True
    dataloader.test.dataset.fcst_frames = [1]

    make_onnx(
        model=train,
        dataloader_cfg=dataloader.test,
        mean=buffers.get("mean", None),
        std=buffers.get("std", None),
        in_names=in_names,
        output_dir=output_dir,
        embed_types=["step", "hour", "doy"],
        model_name="s2s_pred.onnx",
        device=train.device_type,
    )
