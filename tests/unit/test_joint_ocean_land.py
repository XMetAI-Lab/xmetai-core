"""Unit tests for joint atmosphere / ORAS5 / land Zarr reading helpers."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from xmetai.data.weather.data_util import get_data_info
from xmetai.data.weather.joint_ocean_land import get_joint_data_info, resolve_land_channel_names, resolve_ocean_channel_names
from xmetai.data.weather.multi_zarr_dataset import MultiZarrDataset

LAND_CHANNELS = ["stl1", "stl2", "stl3", "stl4", "swvl1", "swvl2", "swvl3", "swvl4"]


def _write_store(path, channels, *, times, lat, lon, fill_value=1.0):
    values = np.full((len(times), len(channels), len(lat), len(lon)), fill_value, dtype=np.float32)
    for channel_index in range(len(channels)):
        values[:, channel_index] = fill_value + channel_index
    mean = np.arange(len(channels), dtype=np.float32)
    std = np.arange(len(channels), dtype=np.float32) + 1.0
    dataset = xr.Dataset(
        {
            "data": (("time", "channel", "lat", "lon"), values),
            "mean": (("channel",), mean),
            "std": (("channel",), std),
        },
        coords={"time": times, "channel": list(channels), "lat": lat, "lon": lon},
    )
    dataset.to_zarr(path, consolidated=True, zarr_format=2)
    return mean, std


def _write_level_store(path, levels, *, times, lat, lon, fill_value=20.0):
    values = np.full((len(times), len(levels), len(lat), len(lon)), fill_value, dtype=np.float32)
    for level_index in range(len(levels)):
        values[:, level_index] = fill_value + level_index
    mean = np.arange(len(levels), dtype=np.float32)
    std = np.arange(len(levels), dtype=np.float32) + 1.0
    dataset = xr.Dataset(
        {
            "data": (("time", "level", "lat", "lon"), values),
            "mean": (("level",), mean),
            "std": (("level",), std),
        },
        coords={"time": times, "level": list(levels), "lat": lat, "lon": lon},
    )
    dataset.to_zarr(path, consolidated=True, zarr_format=2)
    return mean, std


def test_resolve_ocean_channel_names_presets():
    ocean_names = ["os50", "ot50", "ou50", "ov50", "os266", "ot266", "ou266", "ov266", "ssh", "sic", "sit", "mlt", "ot8692"]

    assert resolve_ocean_channel_names("none", all_ocean_names=ocean_names) == []
    assert resolve_ocean_channel_names("surface_min", all_ocean_names=ocean_names) == ["ssh", "ot50", "ou50", "ov50"]
    assert resolve_ocean_channel_names("surface", all_ocean_names=ocean_names) == ["ssh", "ot50", "ou50", "ov50", "sic", "sit", "mlt"]
    assert "ot266" in resolve_ocean_channel_names("shallow", all_ocean_names=ocean_names)
    assert resolve_ocean_channel_names("custom", custom_csv="ot50, sic", all_ocean_names=ocean_names) == ["ot50", "sic"]


def test_resolve_land_channel_names_requires_eight_soil_vars():
    assert resolve_land_channel_names(LAND_CHANNELS) == LAND_CHANNELS
    with pytest.raises(ValueError, match="missing required channels"):
        resolve_land_channel_names(["stl1", "swvl1"])


def test_resolve_ocean_channel_names_rejects_unknown_preset():
    with pytest.raises(ValueError, match="Unknown ocean_channel_preset"):
        resolve_ocean_channel_names("deep", all_ocean_names=["ot50"])


def test_get_joint_data_info_selects_ocean_subset_and_drops_sst(tmp_path):
    times = pd.date_range("1993-01-01", periods=4, freq="24h")
    lat = [0.0, 1.5]
    lon = [100.0, 101.5]
    era5_dir = tmp_path / "era5.zarr"
    ocean_dir = tmp_path / "oras5.zarr"
    land_dir = tmp_path / "land.zarr"

    era5_mean, era5_std = _write_store(era5_dir, ["z500", "t2m", "sst", "tp"], times=times, lat=lat, lon=lon, fill_value=1.0)
    ocean_mean, ocean_std = _write_store(
        ocean_dir,
        ["ot50", "ou50", "ov50", "ssh", "ot50863"],
        times=times,
        lat=lat,
        lon=lon,
        fill_value=10.0,
    )
    land_mean, land_std = _write_store(land_dir, LAND_CHANNELS, times=times, lat=lat, lon=lon, fill_value=20.0)

    data_info = get_joint_data_info(
        str(era5_dir),
        ocean_dir=str(ocean_dir),
        land_dir=str(land_dir),
        ocean_channel_preset="surface_min",
    )

    assert data_info["in_names"] == ["z500", "t2m", "tp", "ot50", "ou50", "ov50", "ssh", *LAND_CHANNELS]
    assert "sst" not in data_info["in_names"]
    assert data_info["ocean_channel_names"] == ["ot50", "ou50", "ov50", "ssh"]
    assert data_info["land_channel_names"] == LAND_CHANNELS
    assert data_info["maskid"] == [3, 4, 5, 6]
    assert data_info["landid"] == list(range(7, 15))
    np.testing.assert_allclose(
        data_info["buffers"]["mean"].reshape(-1),
        np.concatenate([era5_mean[[0, 1, 3]], ocean_mean[:4], land_mean]),
    )
    np.testing.assert_allclose(
        data_info["buffers"]["std"].reshape(-1),
        np.concatenate([era5_std[[0, 1, 3]], ocean_std[:4], land_std]),
    )


def test_multi_zarr_dataset_reads_joint_ocean_land_channels(tmp_path):
    times = pd.date_range("1993-01-01", periods=6, freq="24h")
    lat = [0.0, 1.5]
    lon = [100.0, 101.5]
    era5_dir = tmp_path / "era5.zarr"
    ocean_dir = tmp_path / "oras5.zarr"
    land_dir = tmp_path / "land.zarr"
    _write_store(era5_dir, ["z500", "sst"], times=times, lat=lat, lon=lon, fill_value=1.0)
    _write_store(ocean_dir, ["ot50", "ou50", "ssh"], times=times, lat=lat, lon=lon, fill_value=10.0)
    _write_store(land_dir, LAND_CHANNELS, times=times, lat=lat, lon=lon, fill_value=20.0)

    data_info = get_joint_data_info(
        str(era5_dir),
        ocean_dir=str(ocean_dir),
        land_dir=str(land_dir),
        ocean_channel_preset="surface_min",
    )
    dataset = MultiZarrDataset(
        data_paths=data_info["data_paths"],
        hist_frames=2,
        fcst_frames=1,
        freq=24,
        years=("19930101", "19930106"),
        in_names=data_info["in_names"],
    )
    sample = dataset[0]

    assert data_info["in_names"] == ["z500", "ot50", "ou50", "ssh", *LAND_CHANNELS]
    assert sample["inputs"].shape == (2, 12, 2, 2)
    assert sample["targets"].shape == (1, 12, 2, 2)
    assert sample["inputs"][0, 0, 0, 0] == 1.0
    assert sample["inputs"][0, 1, 0, 0] == 10.0
    assert sample["inputs"][0, 4, 0, 0] == 20.0


def test_joint_dataloader_reads_land_store_with_level_coord(tmp_path):
    times = pd.date_range("1993-01-01", periods=6, freq="24h")
    era5_dir = tmp_path / "era5.zarr"
    ocean_dir = tmp_path / "oras5.zarr"
    land_dir = tmp_path / "land.zarr"
    _write_store(era5_dir, ["z500"], times=times, lat=[0.0, 1.0], lon=[100.0, 101.0], fill_value=1.0)
    _write_store(ocean_dir, ["ot50", "ou50", "ssh"], times=times, lat=[0.0, 1.0], lon=[100.0, 101.0], fill_value=10.0)
    _write_level_store(land_dir, LAND_CHANNELS, times=times, lat=[0.0, 1.0], lon=[100.0, 101.0], fill_value=20.0)

    data_info = get_joint_data_info(
        str(era5_dir),
        ocean_dir=str(ocean_dir),
        land_dir=str(land_dir),
        ocean_channel_preset="surface_min",
    )
    dataset = MultiZarrDataset(
        data_paths=data_info["data_paths"],
        hist_frames=2,
        fcst_frames=1,
        freq=24,
        years=("19930101", "19930106"),
        in_names=data_info["in_names"],
    )
    sample = dataset[0]

    assert data_info["land_channel_names"] == LAND_CHANNELS
    assert data_info["in_names"] == ["z500", "ot50", "ou50", "ssh", *LAND_CHANNELS]
    assert sample["inputs"].shape == (2, 12, 2, 2)
    assert sample["inputs"][0, 4, 0, 0] == 20.0


def test_get_data_info_marks_oras5_channels_as_ocean(tmp_path):
    times = pd.date_range("1993-01-01", periods=2, freq="24h")
    ocean_dir = tmp_path / "oras5.zarr"
    _write_store(ocean_dir, ["ot50", "sic", "ssh"], times=times, lat=[0.0], lon=[100.0])

    data_info = get_data_info([str(ocean_dir)])
    assert data_info["maskid"] == [0, 1, 2]
