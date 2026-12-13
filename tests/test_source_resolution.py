"""Source resolution must not require an unmounted dev/test drop."""

from __future__ import annotations

import pytest

from st1.data.build import resolve_sources


def test_train_only_resolution_ignores_missing_dev_drop(tmp_path):
    (tmp_path / "2_training-release" / "EN").mkdir(parents=True)
    specs = resolve_sources(tmp_path, sources=("train",))
    assert set(specs) == {"train"}
    assert specs["train"].root == tmp_path / "2_training-release" / "EN"
    assert specs["train"].kind == "gold"


def test_default_resolution_still_requires_dev(tmp_path):
    (tmp_path / "2_training-release" / "EN").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="3_"):
        resolve_sources(tmp_path)


def test_unknown_sources_are_rejected(tmp_path):
    (tmp_path / "2_training-release" / "EN").mkdir(parents=True)
    with pytest.raises(ValueError, match="Unknown source"):
        resolve_sources(tmp_path, sources=("train", "test"))


def test_multiple_matching_releases_are_rejected(tmp_path):
    (tmp_path / "2_training-release" / "EN").mkdir(parents=True)
    (tmp_path / "2_training-release-old" / "EN").mkdir(parents=True)
    with pytest.raises(ValueError, match="Multiple folders"):
        resolve_sources(tmp_path, sources=("train",))
