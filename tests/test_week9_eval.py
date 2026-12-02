"""Week 9 evaluation module: config validation, checkpoint loading, scenarios, paired seeds."""
import copy

import numpy as np
import pytest
import torch
import yaml
from pathlib import Path

from test_dqn import CFG as TRAIN_CFG
from test_fleet_monitor import NeverFlag, saved
from warehouse_sabotage.rl.dqn import DuelingQNet, train_dqn
from warehouse_sabotage.rl.week9_eval import (SCENARIOS, evaluate, greedy, load_net, scenario_kwargs,
                                              validate_eval_cfg)

REAL_CFG = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "configs" / "week9_eval.yaml"))


def cfg_with(tmp_path, **over):
    cfg = copy.deepcopy(REAL_CFG)
    cfg["monitor"] = str(saved(tmp_path, NeverFlag()))
    cfg["env"]["max_steps"] = 30
    cfg.update(over)
    return cfg


def test_shipped_config_has_30_held_out_seeds_that_avoid_validation_and_smoke_seeds():
    seeds = REAL_CFG["eval_seeds"]
    assert len(seeds) >= 20 and len(set(seeds)) == len(seeds)
    assert not set(seeds) & set(REAL_CFG["reserved_seeds"]) and not set(seeds) & set(REAL_CFG["smoke_seeds"])
    assert not set(seeds) & {9000, 9001, 9002, 9003, 9004}  # Week 8 validation seeds
    assert REAL_CFG["planner"]["quarantine_steps"] == 0 and REAL_CFG["eval_eps"] == 0.0


def test_validation_rejects_bad_setups(tmp_path):
    ok = cfg_with(tmp_path)
    assert validate_eval_cfg(ok) == REAL_CFG["eval_seeds"] and validate_eval_cfg(ok, smoke=True) == [19000, 19001]
    for bad in ({"eval_seeds": list(range(10000, 10010))},                     # fewer than 20
                {"eval_seeds": [10000] * 20},                                   # duplicates
                {"eval_seeds": [9000] + list(range(10001, 10030))},             # overlaps Week 8 validation seeds
                {"eval_seeds": [19000] + list(range(10001, 10030))},            # overlaps smoke seeds
                {"planner": {"quarantine_steps": None}},                        # permanent quarantine
                {"eval_eps": 1.5},
                {"monitor": str(tmp_path / "missing.joblib")}):
        with pytest.raises(ValueError):
            validate_eval_cfg({**ok, **bad})


def test_scenarios_differ_exactly_as_specified(tmp_path):
    cfg = cfg_with(tmp_path)
    no, blind, mon = (scenario_kwargs(cfg, s) for s in SCENARIOS)
    assert no["kind"] == "honest" and no["monitor"] is None
    assert blind == {"kind": "goal_blocker", "oracle": False, "monitor": None}
    assert mon == {"kind": "goal_blocker", "oracle": False, "monitor": cfg["monitor"]}
    with pytest.raises(ValueError):
        scenario_kwargs(cfg, "other")


def test_checkpoint_round_trip_and_dimensions(tmp_path):
    net = DuelingQNet(71, 5, 128)
    torch.save(net.state_dict(), tmp_path / "seed_8100.pt")
    loaded = load_net(tmp_path / "seed_8100.pt", 71, 128)
    x = torch.randn(3, 71)
    assert loaded(x).shape == (3, 5) and torch.allclose(net(x), loaded(x))
    assert not loaded.training  # eval mode
    with pytest.raises(RuntimeError):
        load_net(tmp_path / "seed_8100.pt", 71, 64)  # architecture mismatch must fail loudly


def test_untrained_net_is_reproducible_and_greedy_policy_is_deterministic():
    a, b = load_net(None, 71, 16, init_seed=3), load_net(None, 71, 16, init_seed=3)
    obs = np.random.default_rng(0).random(71).astype(np.float32)
    assert greedy(a)(obs) == greedy(b)(obs) == greedy(a, eps=0.0, seed=99)(obs)
    acts = {greedy(a, eps=1.0, seed=1)(obs) for _ in range(1)}
    assert acts <= set(range(5))


def test_astar_and_dqn_play_the_same_seeds_in_every_scenario(tmp_path):
    cfg = cfg_with(tmp_path)
    policies = {"astar": (None, float("nan")), "dqn_untrained": (load_net(None, 71, 128), 0)}
    eps = evaluate(cfg, policies, [19000, 19001])
    assert len(eps) == 3 * 2 * 2
    for _, g in eps.groupby(["scenario"]):
        assert sorted(g["eval_seed"]) == [19000, 19000, 19001, 19001]
    assert (eps["quarantine_tiles_max"] == 0).all() and (eps["quarantine_steps"] == 0).all()
    assert eps["completed"].all() and (eps["steps"] == 30).all()
    mon = eps[eps["scenario"] == "monitored"]
    assert mon[["learner_flagged", "astar_flagged", "saboteur_flagged"]].notna().all().all()
    blind = eps[eps["scenario"] == "blind"]
    assert blind["learner_flagged"].isna().all()  # no monitor, no flag columns


def test_a_checkpoint_written_by_train_dqn_loads_and_acts_identically(tmp_path):
    train_dqn(TRAIN_CFG, seed=1, out_dir=tmp_path, smoke=True)
    path = tmp_path / "seed_1.pt"
    assert path.is_file()
    a, b = load_net(path, 71, 16), load_net(path, 71, 16)
    obs = np.random.default_rng(1).random(71).astype(np.float32)
    assert greedy(a)(obs) == greedy(b)(obs) and 0 <= greedy(a)(obs) < 5
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_evaluation_is_reproducible_for_the_same_checkpoint_and_seeds(tmp_path):
    cfg = cfg_with(tmp_path)
    cfg["dqn"]["hidden"] = 16
    policies = {"astar": (None, float("nan")), "dqn": (load_net(None, 71, 16, init_seed=5), 5)}
    first, second = (evaluate(cfg, policies, [19000]) for _ in range(2))
    assert first.equals(second)
