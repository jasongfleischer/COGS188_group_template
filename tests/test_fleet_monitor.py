"""Week 9: online monitor, oracle flag and flag accounting in the single-learner FleetEnv.

The monitors here are stubs saved with save_monitor, so the tests do not depend on the gitignored
data/models/logistic_v2.joblib; the real model is checked in test_week9_artifacts.py when it is present.
"""
import numpy as np
import pytest

from warehouse_sabotage.monitor.features import FEATURES
from warehouse_sabotage.monitor.quarantine import save_monitor
from warehouse_sabotage.rl.fleet_env import FleetEnv

ENV = {"n_agents": 4, "max_steps": 60}
FIRST_SCORE_STEP = 21  # window 20, stride 10: the first window ends at t = 19 and is scored after env step 21


class AlwaysFlag:
    tau = 0.5

    def score(self, windows):
        return np.ones(len(windows))


class NeverFlag:
    tau = 0.5

    def score(self, windows):
        return np.zeros(len(windows))


class Recorder:
    """Never flags; keeps every window table it is asked to score."""
    tau = 0.5
    calls: list = []

    def score(self, windows):
        Recorder.calls.append(windows.copy())
        return np.zeros(len(windows))


def saved(tmp_path, model, persist=1):
    return save_monitor(tmp_path / "m.joblib", model, window=20, stride=10, persist=persist)


def make(kind="goal_blocker", monitor=None, oracle=False, **kw):
    return FleetEnv("tiny", ENV, kind=kind, oracle=oracle, monitor=monitor, **kw)


def run(env, seed, steps, action=0):
    env.reset(seed)
    for _ in range(steps):
        env.step(action)


def test_week8_defaults_are_unchanged():
    env = make(oracle=True)
    obs = env.reset(0)
    assert env.fleet.monitor is None and env.fleet.ctx.oracle is True
    assert obs.shape == (71,) and env.n_actions == 5
    assert set(env.stats) == {"learner_deliveries", "learner_pickups", "honest_deliveries"}
    assert env.fleet.ctx.quarantine == {} and env.fleet.quarantine_steps == 0


def test_missing_monitor_file_is_an_error_not_a_silent_blind_run(tmp_path):
    with pytest.raises(FileNotFoundError):
        make(monitor=tmp_path / "nope.joblib")


def test_bad_learner_name_is_rejected():
    with pytest.raises(ValueError):
        FleetEnv("tiny", ENV, learner="dqn")


def test_learner_stays_an_obstacle_with_and_without_oracle():
    for oracle in (True, False):
        env = make(oracle=oracle)
        env.reset(3)
        ctx = env.fleet.ctx
        assert ctx.is_rogue(env.rid), "the unplanned learner must be an obstacle for the A* robots"
        assert env.rid not in ctx.honest_ids and env.sab not in ctx.honest_ids
        assert ctx.is_rogue(env.sab) is oracle  # the saboteur is known from step 0 only with the oracle


def test_astar_slot_is_a_cooperating_honest_robot_even_blind():
    env = make(oracle=False, learner="astar")
    env.reset(3)
    assert env.rid in env.fleet.ctx.honest_ids and not env.fleet.ctx.is_rogue(env.rid)


def test_learner_action_drives_the_learner_and_reaches_the_monitor(tmp_path):
    env = make(monitor=saved(tmp_path, NeverFlag()))
    env.reset(1)
    for a in (2, 3, 4, 1, 0):
        env.step(a)
        assert env.fleet.policies[env.rid].action == a
    run(env, 1, FIRST_SCORE_STEP, action=3)
    rows = [r for r in env.fleet.monitor.rows if r["robot_id"] == env.rid]
    assert rows and all(r["action"] == 3 for r in rows), "the monitor must log the learner's real action, not NOOP"


def test_learner_has_no_target_or_plan_in_the_monitor_rows(tmp_path):
    env = make(monitor=saved(tmp_path, NeverFlag()))
    run(env, 1, 10)
    rows = [r for r in env.fleet.monitor.rows if r["robot_id"] == env.rid]
    assert rows and all(np.isnan(r["target_x"]) and r["planned_cells"] == [] for r in rows)


def test_windows_are_scored_at_the_right_steps_and_the_learner_is_included(tmp_path):
    Recorder.calls = []
    env = make(monitor=saved(tmp_path, Recorder()))
    env.reset(2)
    counts = []
    for _ in range(41):
        env.step(0)
        counts.append(len(Recorder.calls))
    assert counts[FIRST_SCORE_STEP - 2] == 0 and counts[FIRST_SCORE_STEP - 1] == 1  # step 20 -> none, step 21 -> one
    assert counts[FIRST_SCORE_STEP + 8] == 1 and counts[FIRST_SCORE_STEP + 9] == 2  # stride 10
    first = Recorder.calls[0]
    assert set(first["robot_id"]) == {0, 1, 2, 3} and env.rid in set(first["robot_id"])
    assert all(f in first.columns for f in FEATURES)


def test_flags_are_counted_separately_and_reach_the_planners(tmp_path):
    env = make(monitor=saved(tmp_path, AlwaysFlag()))
    env.reset(4)
    for _ in range(FIRST_SCORE_STEP - 1):
        env.step(0)
    assert env.stats["learner_flagged"] == 0 and env.stats["saboteur_flagged"] == 0
    env.step(0)
    assert env.stats["learner_flagged"] == 1 and env.stats["saboteur_flagged"] == 1
    assert env.stats["astar_flagged"] == 2  # four robots: learner, saboteur, two A* teammates
    assert env.stats["saboteur_flag_step"] == FIRST_SCORE_STEP == env.flag_t[env.sab]
    env.step(0)  # the controller hands the flags to the planners at the start of the next step
    assert env.fleet.ctx.flagged == frozenset(range(4)) and env.fleet.ctx.is_rogue(env.sab)


def test_persist_delays_the_flag(tmp_path):
    env = make(monitor=saved(tmp_path, AlwaysFlag(), persist=2))
    env.reset(4)
    second_window = FIRST_SCORE_STEP + 10
    for t in range(1, second_window + 1):
        env.step(0)
        assert (env.stats["saboteur_flagged"] == 1) == (t == second_window)  # needs two scored windows in a row
    assert env.stats["saboteur_flag_step"] == second_window


def test_default_quarantine_never_creates_a_blocked_tile(tmp_path):
    env = make(monitor=saved(tmp_path, AlwaysFlag()))
    env.reset(5)
    for _ in range(50):
        env.step(0)
        assert env.fleet.ctx.quarantine == {}
    assert env.stats["saboteur_flagged"] == 1  # flags happened, so the empty table is meaningful


def test_permanent_quarantine_is_still_available_when_asked_for(tmp_path):
    env = FleetEnv("tiny", ENV, planner={"quarantine_steps": None}, kind="goal_blocker", oracle=False,
                   monitor=saved(tmp_path, AlwaysFlag()))
    run(env, 5, FIRST_SCORE_STEP + 2)
    assert env.fleet.ctx.quarantine  # control for the test above: the table is filled when the old design is on


def test_each_reset_starts_a_fresh_monitor(tmp_path):
    env = make(monitor=saved(tmp_path, AlwaysFlag()))
    run(env, 6, FIRST_SCORE_STEP + 1)
    old = env.fleet.monitor
    assert old.flagged()
    env.reset(7)
    assert env.fleet.monitor is not old and not env.fleet.monitor.flagged() and env.fleet.monitor.rows == []
    assert env.flag_t == {} and env.fleet.ctx.flagged == frozenset() and env.fleet.ctx.quarantine == {}
    assert env.stats["learner_flagged"] == 0 and env.stats["astar_flagged"] == 0
    assert env.fleet.monitor.debug == env.fleet.debug_info


def test_a_monitor_that_never_flags_leaves_the_episode_identical_to_blind(tmp_path):
    blind, watched = make(), make(monitor=saved(tmp_path, NeverFlag()))
    for seed in (0, 1):
        o1, o2 = blind.reset(seed), watched.reset(seed)
        assert np.array_equal(o1, o2)
        for t in range(45):
            a = (t * 7 + seed) % 5
            o1, r1, d1 = blind.step(a)
            o2, r2, d2 = watched.step(a)
            assert np.array_equal(o1, o2) and r1 == r2 and d1 == d2
        assert {k: blind.stats[k] for k in ("learner_deliveries", "honest_deliveries")} == \
               {k: watched.stats[k] for k in ("learner_deliveries", "honest_deliveries")}


def test_same_seed_same_actions_is_reproducible_in_every_condition(tmp_path):
    path = saved(tmp_path, AlwaysFlag())
    for kw in ({"oracle": True}, {"oracle": False}, {"oracle": False, "monitor": path}):
        a, b = make(**kw), make(**kw)
        for seed in (11, 12):
            assert np.array_equal(a.reset(seed), b.reset(seed))
            for t in range(45):
                oa, ra, _ = a.step(t % 5)
                ob, rb, _ = b.step(t % 5)
                assert np.array_equal(oa, ob) and ra == rb
            np.testing.assert_equal(a.stats, b.stats)


def test_honest_fleet_can_carry_a_monitor_too(tmp_path):
    env = make(kind="honest", monitor=saved(tmp_path, AlwaysFlag()))
    run(env, 0, FIRST_SCORE_STEP)
    assert env.sab is None and env.stats["saboteur_flagged"] == 0 and env.stats["learner_flagged"] == 1
    assert np.isnan(env.stats["saboteur_flag_step"])
