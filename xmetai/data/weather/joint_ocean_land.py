"""Helpers for jointly reading atmosphere, ORAS5 ocean, and land Zarr stores."""

from __future__ import annotations

from collections.abc import Sequence

import xarray as xr

from .data_util import channel_coord_name, get_data_info, is_oras5_ocean_channel

__all__ = [
    "LAND_CHANNEL_NAMES",
    "ORAS5_DEPTH_LEVELS",
    "ORAS5_SURFACE_VARS",
    "build_joint_data_paths",
    "get_joint_data_info",
    "is_oras5_ocean_channel",
    "list_zarr_channel_names",
    "resolve_land_channel_names",
    "resolve_ocean_channel_names",
]

ORAS5_DEPTH_LEVELS = [
    50,
    266,
    514,
    809,
    1177,
    1652,
    2275,
    3087,
    4118,
    5385,
    6902,
    8692,
    10803,
    13307,
    16316,
    19978,
    22114,
    27135,
    33386,
    41179,
    50863,
]
ORAS5_SURFACE_VARS = ("sit", "ssh", "sic", "mlt")
ORAS5_PREFIXES = ("os", "ot", "ou", "ov")
LAND_CHANNEL_NAMES = [
    "stl1",
    "stl2",
    "stl3",
    "stl4",
    "swvl1",
    "swvl2",
    "swvl3",
    "swvl4",
]


def list_zarr_channel_names(data_dir: str) -> list[str]:
    """Read channel names from a Zarr store without loading the full array."""
    try:
        store = xr.open_zarr(data_dir, consolidated=True, chunks=None)
    except (KeyError, ValueError):
        store = xr.open_zarr(data_dir, consolidated=False, chunks=None)
    try:
        try:
            coord_name = channel_coord_name(store)
        except ValueError as exc:
            raise ValueError(f"{data_dir} does not have channel or level") from exc
        return [str(name) for name in store.coords[coord_name].values.tolist()]
    finally:
        store.close()


def _channels_at_depths(prefixes: tuple[str, ...], depths: list[int]) -> list[str]:
    names: list[str] = []
    for depth in depths:
        for prefix in prefixes:
            names.append(f"{prefix}{depth}")
    return names


def resolve_ocean_channel_names(
    preset: str,
    *,
    custom_csv: str = "",
    all_ocean_names: Sequence[str] | None = None,
) -> list[str]:
    """Return ORAS5 channel names for a preset.

    Supported presets: none, surface, surface_min, shallow, mid, full, custom.
    """
    preset = (preset or "none").strip().lower()
    if preset in ("none", "off", "0"):
        return []

    if all_ocean_names is None:
        all_ocean_names = _channels_at_depths(ORAS5_PREFIXES, ORAS5_DEPTH_LEVELS) + list(ORAS5_SURFACE_VARS)
    available = [str(name) for name in all_ocean_names]

    if preset == "custom":
        wanted = [item.strip() for item in custom_csv.split(",") if item.strip()]
        if not wanted:
            raise ValueError("ocean_channel_preset='custom' requires ocean_custom_csv")
        missing = [name for name in wanted if name not in available]
        if missing:
            raise ValueError(f"Custom ocean channels not found: {missing}")
        return wanted

    if preset in ("surface", "sfc"):
        selected = ["ssh", "ot50", "ou50", "ov50", "sic", "sit", "mlt"]
    elif preset in ("surface_min", "sfc_min"):
        selected = ["ssh", "ot50", "ou50", "ov50"]
    elif preset == "shallow":
        selected = _channels_at_depths(ORAS5_PREFIXES, [50, 266, 514, 809]) + list(ORAS5_SURFACE_VARS)
    elif preset == "mid":
        selected = _channels_at_depths(ORAS5_PREFIXES, [50, 8692, 50863]) + list(ORAS5_SURFACE_VARS)
    elif preset in ("full", "all"):
        selected = list(available)
    else:
        raise ValueError(f"Unknown ocean_channel_preset: {preset}")

    resolved = [name for name in selected if name in available]
    if not resolved:
        raise ValueError(f"No ocean channels from preset {preset!r} were found in {available}")
    return resolved


def resolve_land_channel_names(all_land_names: Sequence[str]) -> list[str]:
    """Return the 8 ERA5-Land soil temperature and moisture channels."""
    available = [str(name) for name in all_land_names]
    resolved = [name for name in LAND_CHANNEL_NAMES if name in available]
    missing = [name for name in LAND_CHANNEL_NAMES if name not in available]
    if missing:
        raise ValueError(f"Land store is missing required channels: {missing}")
    return resolved


def build_joint_data_paths(era5_dir: str, ocean_dir: str = "", land_dir: str = "") -> list[str]:
    """Build MultiZarrDataset data_paths in atmosphere, ocean, land order."""
    data_paths = [era5_dir]
    if ocean_dir:
        data_paths.append(ocean_dir)
    if land_dir:
        data_paths.append(land_dir)
    return data_paths


def get_joint_data_info(
    era5_dir: str,
    ocean_dir: str = "",
    land_dir: str = "",
    ocean_channel_preset: str = "shallow",
    ocean_custom_csv: str = "",
    ignore_names: Sequence[str] | None = None,
    drop_sst_when_ot50: bool = True,
) -> dict:
    """Collect joint channel names, masks, and normalization buffers.

    MultiZarrDataset already concatenates multiple Zarr stores. This helper
    selects an ORAS5 subset, optionally drops ERA5 ``sst`` when ``ot50`` is
    present, appends the 8 land soil channels when ``land_dir`` is given, and
    returns the ``in_names`` that configs should pass to the dataloader.
    """
    ignore = [str(name) for name in (ignore_names or [])]
    ocean_names: list[str] = []
    land_names: list[str] = []
    data_paths = [era5_dir]

    if ocean_dir:
        all_ocean_names = list_zarr_channel_names(ocean_dir)
        ocean_names = resolve_ocean_channel_names(
            ocean_channel_preset,
            custom_csv=ocean_custom_csv,
            all_ocean_names=all_ocean_names,
        )
        unused_ocean = [name for name in all_ocean_names if name not in ocean_names]
        ignore.extend(unused_ocean)
        if ocean_names:
            data_paths.append(ocean_dir)
            if drop_sst_when_ot50 and "ot50" in ocean_names and "sst" not in ignore:
                ignore.append("sst")

    if land_dir:
        all_land_names = list_zarr_channel_names(land_dir)
        land_names = resolve_land_channel_names(all_land_names)
        unused_land = [name for name in all_land_names if name not in land_names]
        ignore.extend(unused_land)
        data_paths.append(land_dir)

    # Keep ignore order stable while removing duplicates.
    ignore = list(dict.fromkeys(ignore))
    data_info = get_data_info(data_paths, ignore_names=ignore)
    in_names = data_info["in_names"]
    data_info.update(
        {
            "data_paths": data_paths,
            "ignore_names": ignore,
            "ocean_channel_names": [name for name in in_names if name in ocean_names],
            "land_channel_names": [name for name in in_names if name in land_names],
        }
    )
    return data_info
