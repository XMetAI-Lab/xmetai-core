"""Channel validation and IGNORE_CHANNELS for TongYun group configs.

@Author  : Liu Junjie @ Anhui Climate Center
@Email   : junjie.liu.china@foxmail.com
"""

from pathlib import Path

import numpy as np
import pytest

import xmetai
from xmetai.config import LazyConfig
from xmetai.models.tongyun.group_config import validate_group_var_map


def test_validate_group_var_map_accepts_exact_match():
    validate_group_var_map({"a": ["x", "y"], "b": ["z"]}, ["x", "y", "z"])


def test_validate_group_var_map_reports_missing_and_empty_group():
    with pytest.raises(ValueError) as excinfo:
        validate_group_var_map({"a": ["x", "missing"], "empty": ["cloud"]}, ["x"])
    message = str(excinfo.value)
    assert "missing" in message
    assert "cloud" in message
    assert "empty" in message


def test_validate_group_var_map_reports_unassigned_channels():
    with pytest.raises(ValueError, match="not covered"):
        validate_group_var_map({"a": ["x"]}, ["x", "y"])


def test_validate_group_var_map_reports_duplicate_variables():
    with pytest.raises(ValueError, match="multiple groups"):
        validate_group_var_map({"a": ["x"], "b": ["x"]}, ["x"])


def _load_tongyun_config(monkeypatch, tmp_path, names, ignore=None):
    def fake_data_info(data_paths, ignore_names=()):
        ignored = set(ignore_names)
        kept = [name for name in names if name not in ignored]
        index = [names.index(name) for name in kept]
        return dict(
            in_names=kept,
            out_names=kept,
            logid=[i for i, name in enumerate(kept) if name == "tp"],
            accumid=[i for i, name in enumerate(kept) if name in {"ssr", "ssrd", "ttr", "tp"}],
            maskid=[i for i, name in enumerate(kept) if name == "sst"],
            buffers={
                "mean": np.arange(len(names), dtype=np.float32).reshape(-1, 1, 1)[index],
                "std": np.ones((len(names), 1, 1), np.float32)[index],
                "weight": np.ones((1, 4, 4), np.float32),
            },
        )

    monkeypatch.setattr(xmetai, "get_data_info", fake_data_info)
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path))
    if ignore is None:
        monkeypatch.delenv("IGNORE_CHANNELS", raising=False)
    else:
        monkeypatch.setenv("IGNORE_CHANNELS", ignore)
    return LazyConfig.load(str(Path(__file__).resolve().parents[2] / "configs/s2s_tongyun.py"))


def test_ignore_channels_unset_keeps_all_channels(monkeypatch, tmp_path):
    names = ["tp", "ttr", "ssr", "sst", "t2m", "z500"]
    config = _load_tongyun_config(monkeypatch, tmp_path, names)

    assert list(config.model.in_names) == names
    assert config.model.in_chans == len(names)
    assert list(config.dataloader.train.dataset.in_names) == names
    assert list(config.dataloader.test.dataset.in_names) == names
    assert list(config.model.test_names) == ["z500", "t2m", "sst", "ttr", "tp"]
    assert list(config.model.test_chans) == [5, 4, 3, 1, 0]


def test_ignore_channels_subsets_model_dataloader_and_buffers(monkeypatch, tmp_path):
    names = ["tp", "ttr", "ssr", "sst", "t2m", "z500"]
    config = _load_tongyun_config(monkeypatch, tmp_path, names, ignore="sst,ssr")

    expected = ["tp", "ttr", "t2m", "z500"]
    assert list(config.model.in_names) == expected
    assert config.model.in_chans == len(expected)
    assert list(config.dataloader.train.dataset.in_names) == expected
    assert list(config.dataloader.test.dataset.in_names) == expected
    assert list(config.dataloader.evaluator[0].test_names) == ["z500", "t2m", "ttr", "tp"]
    assert list(config.model.test_names) == ["z500", "t2m", "ttr", "tp"]
    assert list(config.model.test_chans) == [3, 2, 1, 0]
    assert list(config.model.logid) == [0]
    assert list(config.model.accumid) == [0, 1]
    assert config.buffers["mean"].flatten().tolist() == [0.0, 1.0, 4.0, 5.0]
    assert config.buffers["std"].shape[0] == len(expected)


def test_ignore_channels_remaps_indices_when_ignored_channels_precede_tp(monkeypatch, tmp_path):
    names = ["sst", "ssr", "tp", "ttr", "t2m", "z500"]
    config = _load_tongyun_config(monkeypatch, tmp_path, names, ignore="ssr")

    expected = ["sst", "tp", "ttr", "t2m", "z500"]
    assert list(config.model.in_names) == expected
    assert list(config.model.test_names) == ["z500", "t2m", "sst", "ttr", "tp"]
    assert list(config.model.test_chans) == [4, 3, 0, 2, 1]
    assert list(config.model.logid) == [1]
    assert list(config.model.accumid) == [1, 2]
    assert config.buffers["mean"].flatten().tolist() == [0.0, 2.0, 3.0, 4.0, 5.0]


def test_ignore_channels_parses_whitespace_and_empty_entries(monkeypatch, tmp_path):
    names = ["tp", "ssr", "ssrd", "ttr", "t2m", "z500"]
    config = _load_tongyun_config(monkeypatch, tmp_path, names, ignore=" ssr , , ssrd ")

    assert list(config.model.in_names) == ["tp", "ttr", "t2m", "z500"]
    assert config.model.in_chans == 4
