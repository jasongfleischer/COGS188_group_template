"""Week 9 experiment configs: matched seeds, one-change-at-a-time variants, seed separation, no output clashes."""
from pathlib import Path

import pytest
import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load(name):
    return yaml.safe_load(open(CONFIGS / f"{name}.yaml"))


WEEK8, LONG, PILOT, EVAL = (load(n) for n in ("week8_dqn", "week9_dqn_long", "week9_dqn_pilot", "week9_eval"))


def test_long_run_is_a_fresh_1m_step_baseline_on_the_same_five_seeds():
    assert LONG["dqn"]["total_steps"] == 1_000_000 and LONG["seeds"] == [8100, 8101, 8102, 8103, 8104]
    assert LONG["layout"] == "tiny" and LONG["kind"] == "honest"
    same = {k: v for k, v in LONG["dqn"].items() if k != "total_steps"}
    assert same == {k: v for k, v in WEEK8["dqn"].items() if k != "total_steps"}  # Week 8 hyperparameters
    assert LONG["planner"]["quarantine_steps"] == 0


def test_every_run_has_its_own_output_directory_and_never_reuses_week8_names():
    names = [LONG["name"], PILOT["name"], EVAL["name"], WEEK8["name"]]
    assert len(set(names)) == len(names) and LONG["name"] != WEEK8["name"]
    out_dirs = {f"{PILOT['name']}_{v}" for v in PILOT["variants"]} | {LONG["name"], WEEK8["name"]}
    assert len(out_dirs) == len(PILOT["variants"]) + 2


def test_pilot_variants_each_change_exactly_one_setting_of_the_baseline():
    assert PILOT["variants"]["baseline"] == {}
    for name, over in PILOT["variants"].items():
        if name == "baseline":
            continue
        assert len(over) == 1, name
        (key, value), = over.items()
        assert key in PILOT["dqn"] and PILOT["dqn"][key] != value
    assert {k for v in PILOT["variants"].values() for k in v} == {"lr", "gamma", "eps_decay_frac", "pickup_bonus"}
    assert PILOT["dqn"]["total_steps"] == 300_000 and PILOT["seeds"] == [8100, 8101]
    assert PILOT["dqn"] == {**LONG["dqn"], "total_steps": 300_000}  # baseline = the long run's hyperparameters


def test_validation_and_held_out_seeds_are_separate_sets():
    validation = set(LONG["eval_seeds"])
    assert validation == set(PILOT["eval_seeds"])
    assert not validation & set(WEEK8["eval_seeds"]) and not validation & set(EVAL["eval_seeds"])
    assert not validation & set(EVAL["smoke_seeds"]) and validation <= set(EVAL["reserved_seeds"])
    assert not set(LONG["seeds"]) & set(EVAL["eval_seeds"]) and not set(LONG["seeds"]) & validation


def test_dqn_architecture_in_eval_config_matches_training():
    assert EVAL["dqn"]["hidden"] == LONG["dqn"]["hidden"] and EVAL["env"] == LONG["env"]
    assert EVAL["layout"] == LONG["layout"] and EVAL["planner"] == LONG["planner"]


def test_smoke_output_never_shares_a_directory_with_a_real_run():
    from warehouse_sabotage.rl.week9_eval import run_dir
    real = {run_dir(f"{PILOT['name']}_{v}") for v in PILOT["variants"]} | {run_dir(LONG["name"]), run_dir("week8_dqn")}
    smoke = {run_dir(f"{PILOT['name']}_{v}", smoke=True) for v in PILOT["variants"]} | {
        run_dir(LONG["name"], smoke=True), run_dir("week8_dqn", smoke=True), run_dir("anything", smoke=True)}
    assert not real & smoke and len(real) == len(PILOT["variants"]) + 2
    assert str(run_dir("week9_dqn_pilot_lr_low", smoke=True)) == "results/week9_dqn_pilot_lr_low_smoke"


def _per_seed(rows):
    import pandas as pd
    return pd.DataFrame([{"variant": v, "seed": s, "learner_deliveries": ld, "honest_deliveries": hd}
                         for v, s, ld, hd in rows])


def test_selection_keeps_the_baseline_unless_a_variant_clearly_and_consistently_wins():
    from warehouse_sabotage.rl.week9_eval import select_variant
    base = [("baseline", 0, 4.0, 50.0), ("baseline", 1, 6.0, 52.0)]
    # clear win: higher mean, worst seed no worse, fleet intact
    assert select_variant(_per_seed(base + [("lr_low", 0, 7.0, 51.0), ("lr_low", 1, 8.0, 50.0)]))[0] == "lr_low"
    # small gain below the margin
    assert select_variant(_per_seed(base + [("lr_low", 0, 4.5, 50.0), ("lr_low", 1, 6.5, 52.0)]))[0] == "baseline"
    # high mean from one lucky seed while the other is worse than the baseline's worst
    assert select_variant(_per_seed(base + [("gamma_low", 0, 1.0, 50.0), ("gamma_low", 1, 12.0, 52.0)]))[0] == "baseline"
    # more learner deliveries but the fleet loses more than 10 %
    assert select_variant(_per_seed(base + [("eps_slow", 0, 8.0, 30.0), ("eps_slow", 1, 9.0, 30.0)]))[0] == "baseline"
    # the best qualifying variant wins
    rows = base + [("lr_low", 0, 7.0, 51.0), ("lr_low", 1, 8.0, 50.0), ("eps_slow", 0, 9.0, 50.0),
                   ("eps_slow", 1, 10.0, 51.0)]
    assert select_variant(_per_seed(rows))[0] == "eps_slow"
    with pytest.raises(ValueError):
        select_variant(_per_seed([("lr_low", 0, 7.0, 51.0)]))


LONG_G = load("week9_dqn_long_gamma_low")


def test_final_long_config_is_the_selected_pilot_variant_with_1m_steps_and_five_seeds():
    selected = {**PILOT["dqn"], **PILOT["variants"]["gamma_low"]}
    assert LONG_G["dqn"] == {**selected, "total_steps": 1_000_000}
    assert LONG_G["dqn"]["gamma"] == 0.95 and LONG_G["dqn"]["lr"] == 0.0005 and LONG_G["dqn"]["eps_decay_frac"] == 0.5
    assert LONG_G["dqn"]["pickup_bonus"] == 1.0
    assert LONG_G["seeds"] == [8100, 8101, 8102, 8103, 8104] and LONG_G["seeds"][:2] == PILOT["seeds"]
    for key in ("layout", "kind", "env", "planner", "saboteur", "eval_seeds"):
        assert LONG_G[key] == PILOT[key], key
    assert LONG_G["eval_seeds"] == [9100, 9101, 9102, 9103, 9104] and LONG_G["kind"] == "honest"
    assert not set(LONG_G["eval_seeds"]) & set(EVAL["eval_seeds"])  # validation seeds only; held-out stay untouched
    assert LONG_G["name"] not in {LONG["name"], PILOT["name"], WEEK8["name"]} and LONG_G["name"] not in {
        f"{PILOT['name']}_{v}" for v in PILOT["variants"]}


def test_run_complete_needs_checkpoint_and_curves_that_reach_the_end(tmp_path):
    import pandas as pd
    from warehouse_sabotage.rl.week9_eval import run_complete
    d = tmp_path / "run"
    d.mkdir()

    def write(last_step, ev=1.0, seed=8100):
        pd.DataFrame({"seed": [seed, seed], "step": [500, last_step], "eval_learner_deliveries": [None, ev]}
                     ).to_csv(d / "curves_seed_8100.csv", index=False)

    write(1000)
    assert not run_complete("run", 8100, 1000, tmp_path)           # curves alone: not proof
    (d / "seed_8100.pt").write_bytes(b"weights")
    assert run_complete("run", 8100, 1000, tmp_path)
    write(900)
    assert not run_complete("run", 8100, 1000, tmp_path)           # stopped early
    write(1000, ev=None)
    assert not run_complete("run", 8100, 1000, tmp_path)           # no final evaluation
    write(1000, seed=8101)
    assert not run_complete("run", 8100, 1000, tmp_path)           # curves belong to another seed
    write(1000)
    (d / "seed_8100.pt").write_bytes(b"")
    assert not run_complete("run", 8100, 1000, tmp_path)           # empty checkpoint
