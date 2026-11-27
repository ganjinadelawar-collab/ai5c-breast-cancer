"""Small sanity tests: data integrity, no leakage between splits, baseline behaviour."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bcd.data import feature_groups, load_wdbc, split_data  # noqa: E402
from bcd.models import SingleFeatureThreshold  # noqa: E402


def test_dataset_shape_and_labels():
    X, y = load_wdbc()
    assert X.shape == (569, 30)
    assert y.sum() == 212  # malignant cases


def test_splits_are_disjoint_and_stratified():
    X, y = load_wdbc()
    parts = split_data(X, y)
    indices = [set(parts[k][0].index) for k in ("train", "val", "test")]
    assert not (indices[0] & indices[1]) and not (indices[0] & indices[2]) \
        and not (indices[1] & indices[2])
    assert sum(len(i) for i in indices) == 569
    rates = [parts[k][1].mean() for k in ("train", "val", "test")]
    assert max(rates) - min(rates) < 0.02


def test_feature_groups_cover_all_columns():
    X, _ = load_wdbc()
    groups = feature_groups(X.columns)
    assert sum(len(v) for v in groups.values()) == 30


def test_threshold_rule_finds_separating_feature():
    rng = np.random.default_rng(0)
    informative = np.r_[rng.normal(0, 1, 50), rng.normal(6, 1, 50)]
    noise = rng.normal(0, 1, 100)
    y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    model = SingleFeatureThreshold().fit(np.c_[noise, informative], y)
    assert model.feature_ == 1
    assert (model.predict(np.c_[noise, informative]) == y).mean() > 0.95
