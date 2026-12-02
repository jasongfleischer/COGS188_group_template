"""Compare the Week 9 pilot variants on the validation seeds and apply the fixed selection rule.

Run after all variants have trained (python scripts/train_dqn.py --config configs/week9_dqn_pilot.yaml --variant <v>).
Every variant checkpoint is played greedily (eps 0, no gradient updates, no saboteur) on the same validation seeds
(configs/week9_dqn_pilot.yaml eval_seeds, 9100-9104), next to an A* robot in the learner slot. The held-out seeds of
configs/week9_eval.yaml are never touched. Selection rule: rl/week9_eval.py select_variant.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from warehouse_sabotage.rl.week9_eval import evaluate, load_net, make_env, run_dir, select_variant

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/week9_dqn_pilot.yaml")
p.add_argument("--eval-config", default="configs/week9_eval.yaml", help="only read to keep the held-out seeds apart")
p.add_argument("--out", default="results/week9_dqn_pilot_eval")
args = p.parse_args()

cfg = yaml.safe_load(open(args.config))
seeds = cfg["eval_seeds"]
if set(seeds) & set(yaml.safe_load(open(args.eval_config))["eval_seeds"]):
    raise SystemExit("validation seeds overlap the held-out seeds")
out, table_path = Path(args.out), Path("results/summary") / f"{cfg['name']}_comparison.csv"
if (out / "episodes.csv").exists() or table_path.exists():
    raise SystemExit("pilot comparison outputs already exist; results are never overwritten")

eval_cfg = {**cfg, "eval_eps": 0.0}
obs_dim = make_env(eval_cfg, "no_saboteur", "external").obs_dim
policies, owner, missing = {"astar": (None, float("nan"))}, {}, []
for variant in cfg["variants"]:
    for seed in cfg["seeds"]:
        ckpt = run_dir(f"{cfg['name']}_{variant}") / f"seed_{seed}.pt"
        if not ckpt.is_file():
            missing.append(str(ckpt))
            continue
        policies[f"{variant}_seed{seed}"] = (load_net(ckpt, obs_dim, cfg["dqn"]["hidden"]), seed)
        owner[f"{variant}_seed{seed}"] = (variant, seed)
if missing:
    raise SystemExit("missing checkpoints (train every variant first):\n" + "\n".join(missing))

eps = evaluate(eval_cfg, policies, seeds, scenarios=("no_saboteur",))
out.mkdir(parents=True, exist_ok=True)
eps.to_csv(out / "episodes.csv", index=False)
per_seed = (eps[eps["policy"] != "astar"].groupby("policy")[["learner_deliveries", "honest_deliveries", "completed"]]
            .mean().reset_index())
per_seed[["variant", "seed"]] = [owner[x] for x in per_seed["policy"]]
per_seed.to_csv(out / "per_seed.csv", index=False)

rows = []
for variant, g in per_seed.groupby("variant", sort=False):
    train = []
    for seed in g["seed"]:
        c = pd.read_csv(run_dir(f"{cfg['name']}_{variant}") / f"curves_seed_{int(seed)}.csv")
        train.append((c["learner_deliveries"].tail(100).mean(), c["eval_learner_deliveries"].dropna().tail(10).std()))
    rows.append({"variant": variant, "seeds": len(g), "val_learner_deliveries": g["learner_deliveries"].mean(),
                 "val_learner_worst_seed": g["learner_deliveries"].min(),
                 "val_learner_best_seed": g["learner_deliveries"].max(),
                 "val_fleet_honest_deliveries": g["honest_deliveries"].mean(), "val_completed": g["completed"].mean(),
                 "train_last100_learner_deliveries": sum(t[0] for t in train) / len(train),
                 "train_eval_curve_sd_last10": sum(t[1] for t in train) / len(train)})
table = pd.DataFrame(rows).round(3)
astar = eps[eps["policy"] == "astar"][["learner_deliveries", "honest_deliveries"]].mean()
chosen, reason = select_variant(per_seed)
table["selected"] = table["variant"] == chosen
table_path.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(table_path, index=False)
json.dump({"validation_seeds": seeds, "astar_learner_deliveries": astar["learner_deliveries"],
           "astar_fleet_honest_deliveries": astar["honest_deliveries"], "selected": chosen, "reason": reason},
          open(out / "selection.json", "w"), indent=2)
print(table.to_string(index=False))
print(f"A* in the learner slot, same seeds: learner {astar['learner_deliveries']:.2f}, "
      f"fleet {astar['honest_deliveries']:.2f}")
print("SELECTED:", reason)
