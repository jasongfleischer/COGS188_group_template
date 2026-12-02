"""Week 9 DQN vs A* evaluation in three scenarios (no saboteur, saboteur blind, saboteur monitored).

Smoke test (integration only, random-initialised network unless --checkpoints is given, 2 episodes):
    python scripts/eval_week9_dqn.py --smoke
Final held-out evaluation of trained checkpoints (no gradient updates):
    python scripts/eval_week9_dqn.py --checkpoints results/<week9 training dir> --out results/week9_eval_<name>
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import pandas as pd
import yaml

from warehouse_sabotage.monitor.features import FEATURES
from warehouse_sabotage.monitor.quarantine import load_monitor
from warehouse_sabotage.rl.week9_eval import evaluate, load_net, make_env, validate_eval_cfg

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/week9_eval.yaml")
p.add_argument("--checkpoints", help="directory with seed_<seed>.pt files")
p.add_argument("--smoke", action="store_true", help="2 smoke seeds; a random-initialised net if no checkpoints")
p.add_argument("--out", help="output directory (default results/week9_smoke or results/<config name>)")
args = p.parse_args()

cfg = yaml.safe_load(open(args.config))
seeds = validate_eval_cfg(cfg, smoke=args.smoke)
out = Path(args.out or ("results/week9_smoke" if args.smoke else f"results/{cfg['name']}"))
if (out / "episodes.csv").exists():
    raise SystemExit(f"{out}/episodes.csv exists; choose another --out (results are never overwritten)")

obs_dim = make_env(cfg, "no_saboteur", "external").obs_dim
policies = {"astar": (None, float("nan"))}
if args.checkpoints:
    ckpts = sorted(Path(args.checkpoints).glob("seed_*.pt"))
    if not ckpts:
        raise SystemExit(f"no seed_*.pt in {args.checkpoints}")
    for c in ckpts:
        seed = int(c.stem.split("_")[1])
        policies[f"dqn_seed{seed}"] = (load_net(c, obs_dim, cfg["dqn"]["hidden"]), seed)
elif args.smoke:
    policies["dqn_untrained_smoke"] = (load_net(None, obs_dim, cfg["dqn"]["hidden"]), 0)
else:
    raise SystemExit("a held-out evaluation needs --checkpoints (an untrained net is allowed only with --smoke)")

t0 = time.perf_counter()
eps = evaluate(cfg, policies, seeds)
eps["smoke"] = args.smoke
out.mkdir(parents=True, exist_ok=True)
eps.to_csv(out / "episodes.csv", index=False)
keys = ["learner_deliveries", "honest_deliveries", "learner_flagged", "astar_flagged", "saboteur_flagged",
        "saboteur_flag_step", "learner_max_score", "astar_max_score", "saboteur_max_score", "quarantine_tiles_max", "steps", "completed"]
summary = eps.groupby(["scenario", "policy"], sort=False)[keys].mean().round(3)
summary.insert(0, "episodes", eps.groupby(["scenario", "policy"], sort=False).size())
summary.to_csv(out / "summary.csv")

mon = load_monitor(cfg["monitor"])
try:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
except Exception:
    commit = None
meta = {"smoke": args.smoke, "purpose": "integration check only, not a performance result" if args.smoke
        else "held-out evaluation", "git_commit": commit, "seconds": round(time.perf_counter() - t0, 1),
        "eval_seeds": seeds, "policies": list(policies), "eval_eps": cfg.get("eval_eps", 0.0),
        "quarantine_steps_in_use": sorted(eps["quarantine_steps"].unique().tolist()),
        "monitor": {"path": cfg["monitor"], "window": mon.window, "stride": mon.stride, "persist": mon.persist,
                    "tau": mon.model.tau, "features_match": tuple(mon.model.features) == FEATURES}}
json.dump(meta, open(out / "meta.json", "w"), indent=2)
print(summary.to_string())
print(json.dumps(meta["monitor"]), "| quarantine_steps:", meta["quarantine_steps_in_use"], "|", out)
