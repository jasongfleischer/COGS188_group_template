"""Week 9: the real Week 7 monitor (data/models/logistic_v2.joblib, gitignored) works with the current code.

Skipped when the file is absent, e.g. on a fresh clone; copy it from the Week 7 working folder or regenerate it
with scripts/train_monitor.py (docs/week7_results.md)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from warehouse_sabotage.monitor.features import FEATURES
from warehouse_sabotage.monitor.quarantine import load_monitor
from warehouse_sabotage.rl.fleet_env import FleetEnv

MODEL = Path(__file__).resolve().parents[1] / "data" / "models" / "logistic_v2.joblib"
pytestmark = pytest.mark.skipif(not MODEL.is_file(), reason="data/models/logistic_v2.joblib is not available")


def test_logistic_v2_loads_with_the_expected_windowing_and_features():
    m = load_monitor(MODEL)
    assert (m.window, m.stride) == (20, 10) and m.persist >= 1
    assert tuple(m.model.features) == FEATURES
    assert 0.0 < m.model.tau < 1.0


def test_logistic_v2_scores_a_zero_window_to_a_finite_probability():
    m = load_monitor(MODEL)
    scores = m.model.score(pd.DataFrame(0.0, index=range(3), columns=list(FEATURES)))
    assert np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()


def test_logistic_v2_runs_online_with_the_dqn_slot_driven_externally():
    env = FleetEnv("tiny", {"n_agents": 4, "max_steps": 80}, kind="goal_blocker", oracle=False, monitor=MODEL)
    env.reset(10000)
    for t in range(80):
        env.step(t % 5)
    scores = env.fleet.monitor.scores()
    assert set(scores) == {0, 1, 2, 3} and all(np.isfinite(v) for v in scores.values())
    assert env.fleet.ctx.quarantine == {}
