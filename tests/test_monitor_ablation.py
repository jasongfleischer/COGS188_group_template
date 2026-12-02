"""Tests for Task 1: feature ablation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from monitor_helpers import synthetic_runs
from warehouse_sabotage.monitor.ablation import FEATURE_SETS, run_feature_ablation
from warehouse_sabotage.monitor.dataset import build_windows, split_by_seed
from warehouse_sabotage.monitor.features import FEATURES


@pytest.fixture
def windows():
    w = build_windows(synthetic_runs(n_seeds=24, steps=120, seed=0))
    w["split"] = split_by_seed(w, seed=0)
    return w


def test_feature_sets_have_19_entries():
    assert len(FEATURE_SETS) == 19
    assert "full" in FEATURE_SETS
    assert "drop_work_features" in FEATURE_SETS
    assert "only_work_features" in FEATURE_SETS
    for f in FEATURES:
        assert f"no_{f}" in FEATURE_SETS


def test_full_equals_all_features():
    assert set(FEATURE_SETS["full"]) == set(FEATURES)
    assert len(FEATURE_SETS["full"]) == 12


def test_drop_work_features_excludes_deliveries_and_unrequested():
    fw = FEATURE_SETS["drop_work_features"]
    assert "deliveries" not in fw
    assert "unrequested_carried" not in fw
    assert len(fw) == 10


def test_only_work_features_is_just_two():
    assert FEATURE_SETS["only_work_features"] == ("deliveries", "unrequested_carried")


def test_ablation_runs_on_synthetic_data(windows):
    abl = run_feature_ablation(windows, split_seeds=(0,), out_dir="/tmp/test_ablation")
    assert len(abl) == 4  # 4 window lengths x 1 split seed
    assert "test_window_roc_auc" in abl.columns
    assert "test_detection_rate" in abl.columns
    assert "test_false_positive_rate" in abl.columns


def test_ablation_row_count(windows):
    # 4 window lengths + 19 feature sets = 23 configs x 1 split seed = 23 rows
    abl = run_feature_ablation(windows, split_seeds=(0,), out_dir="/tmp/test_ablation2")
    assert len(abl) == 23


def test_no_leaky_columns_used(windows):
    # FEATURES must not contain any leaky columns
    leaky = {"is_saboteur", "sabotage_active", "task_phase", "saboteur_behaviour",
             "plan_len", "plan_ms", "nodes_expanded", "replanned", "reward", "flagged"}
    assert not leaky.intersection(set(FEATURES))