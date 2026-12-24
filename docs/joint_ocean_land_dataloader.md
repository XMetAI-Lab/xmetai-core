# 联合读取大气、ORAS5 与陆面 Zarr

当前 `MultiZarrDataset` 已经支持把多个 Zarr 按时间交集对齐，并在 `channel` 维拼接。联合训练还需要这些现有接口没有直接提供的事：

1. 按 preset 选择 ORAS5 通道，而不是一次读入全部 88 个海洋通道。
2. 当使用 `ot50` 时去掉 ERA5 `sst`，避免海温通道重复。
3. 接入陆面 8 个土壤变量：`stl1-4`、`swvl1-4`。
4. 把多套数据的 `mean/std`、海洋 mask 通道和陆面通道对齐到同一套 `in_names`。

## 数据要求

- 各套数据使用 `channel` 或 `level` 维，并带有可对齐的 `mean/std`。`MultiZarrDataset` 会把 `level` 重命名为 `channel` 后再拼接。
- 空间网格必须一致。1.5° 训练应使用 `s2s.*.1p5.*`、`oras5.*.1p5.*` 和 `land.*.1p5.*`。
- `MultiZarrDataset` 会对时间取交集。ORAS5 从 1993 年开始，联合训练时间范围应按交集设置。

官方数据目录见 [xmetai-dataset](https://github.com/XMetAI-Lab/xmetai-dataset)。

## 用法

```python
from xmetai import get_joint_data_info

data_info = get_joint_data_info(
    era5_dir,
    ocean_dir=ocean_dir,
    land_dir=land_dir,
    ocean_channel_preset="shallow",
)
dataloader = zarr_dataloader(
    data_paths=data_info["data_paths"],
    in_names=data_info["in_names"],
    train_times=("19930101", "20221231"),
    test_times=("20230101", "20241231"),
)
```

示例配置：`configs/s2s_joint_base.py`。默认同时读取大气、ORAS5 和陆面 8 变量。

可用环境变量：

| 变量 | 含义 | 默认 |
| --- | --- | --- |
| `DATA_DIR` | 大气 Zarr | `/workspace/data/zarr_refresh_v3/s2s.19500101_20260417.c76.1p5.h24.v1` |
| `OCEAN_DATA_DIR` | ORAS5 Zarr | `/workspace/data/zarr_refresh_v3/oras5.1993_2024.c88.1p5.h24.v1` |
| `LAND_DATA_DIR` | 陆面 Zarr，包含 `stl1-4`、`swvl1-4` | `/workspace/data/zarr_refresh_v3/land.1950_2024.c8.1p5.h24.v1` |
| `OCEAN_CHANNEL_PRESET` | `none/surface/surface_min/shallow/mid/full/custom` | `shallow` |
| `OCEAN_CUSTOM_CHANNELS` | `custom` 时的逗号分隔通道名 | 空 |

如果只想做海气联合、不读陆地，把 `LAND_DATA_DIR` 设为空字符串。

## preset

- `surface_min`: `ssh, ot50, ou50, ov50`
- `surface`: 在 `surface_min` 上增加 `sic, sit, mlt`
- `shallow`: 50/266/514/809 m 的 `os/ot/ou/ov`，再加表面通道
- `mid`: 50/8692/50863 m 的 `os/ot/ou/ov`，再加表面通道
- `full`: 该 ORAS5 存储中的全部通道

本说明只覆盖数据读取。FeatureGroup 分组和海气不同更新频率不在本次改动范围内。
