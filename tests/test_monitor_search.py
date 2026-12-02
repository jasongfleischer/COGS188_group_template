"""Tests for Task 2: hill climbing vs simulated annealing."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from monitor_helpers import synthetic_runs
from warehouse_sabotage.monitor.dataset import build_windows, split_by_seed
from warehouse_sabotage.monitor.search import (BUDGET, Landscape, N_QUANTILES,
                                               PERSISTS, WINDOW_LENGTHS,
                                               compare_search, exhaustive,
                                               hill_climb, simulated_annealing)


@pytest.fixture
def train_val():
    w = build_windows(synthetic_runs(n_seeds=24, steps=120, seed=0))
    w["split"] = split_by_seed(w, seed=0)
    train = w[w["split"] == "train"]
    val = w[w["split"] == "val"]
    return train, val


def test_search_space_size():
    assert len(WINDOW_LENGTHS) == 7
    assert N_QUANTILES == 100
    assert len(PERSISTS) == 5
    assert 7 * 100 * 5 == 3500


def test_landscape_has_3500_states(train_val):
    train, val = train_val
    land = Landscape(train, val)
    assert len(land._j) == 3500
    assert land.n_fits == 7


def test_exhaustive_returns_best(train_val):
    train, val = train_val
    land = Landscape(train, val)
    state, j = exhaustive(land)
    assert isinstance(state.window, int)
    assert state.window in WINDOW_LENGTHS
    assert 0 <= state.q_idx < N_QUANTILES
    assert 0 <= state.p_idx < len(PERSISTS)
    assert np.isfinite(j)


def test_hill_climb_trace_nondecreasing(train_val):
    train, val = train_val
    land = Landscape(train, val)
    state, j, trace = hill_climb(land, budget=30, rng=np.random.default_rng(0))
    trace_arr = np.array(trace)
    assert np.all(np.diff(trace_arr) >= -1e-12), "best-so-far trace must be non-decreasing"


def test_simulated_annealing_trace_nondecreasing(train_val):
    train, val = train_val
    land = Landscape(train, val)
    state, j, trace = simulated_annealing(land, budget=30, rng=np.random.default_rng(1))
    trace_arr = np.array(trace)
    assert np.all(np.diff(trace_arr) >= -1e-12), "best-so-far trace must be non-decreasing"


def test_compare_search_gap_nonnegative(train_val):
    train, val = train_val
    land = Landscape(train, val)
    result = compare_search(land, n_runs=5, budget=50, seed=0)
    s = result["summary"]
    assert s["hc_gap_to_optimum"] >= 0
    assert s["sa_gap_to_optimum"] >= 0


def test_no_run_beats_exhaustive(train_val):
    train, val = train_val
    land = Landscape(train, val)
    result = compare_search(land, n_runs=5, budget=50, seed=0)
    s = result["summary"]
    assert s["hc_best_j"] <= s["exhaustive_j"] + 1e-12
    assert s["sa_best_j"] <= s["exhaustive_j"] + 1e-12