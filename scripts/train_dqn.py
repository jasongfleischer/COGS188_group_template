"""Week 8 DQN honest robot.

Train:  python scripts/train_dqn.py --config configs/week8_dqn.yaml [--seed 8100] [--smoke]
Report: python scripts/train_dqn.py --config configs/week8_dqn.yaml --report   (after all seeds have trained)
"""
import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml

from warehouse_sabotage.rl.dqn import dqn_report, train_dqn
from warehouse_sabotage.rl.week9_eval import run_dir as run_dir_for
from warehouse_sabotage.viz.training import plot_dqn_progress

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/week8_dqn.yaml")
p.add_argument("--seed", type=int, help="train one seed (default: every seed in the config)")
p.add_argument("--smoke", action="store_true", help="1500 steps, 1 evaluation episode")
p.add_argument("--variant", help="pilot variant: one-change-at-a-time overrides of cfg['dqn'] from cfg['variants']; "
                                 "outputs go to results/<name>_<variant>")
p.add_argument("--report", action="store_true", help="summarise trained seeds and draw the figure")
args = p.parse_args()
logging.basicConfig(level=logging.INFO, format="%(message)s")

cfg = yaml.safe_load(open(args.config))
if args.variant:
    if args.variant not in cfg.get("variants", {}):
        raise SystemExit(f"unknown variant {args.variant!r}; choose from {sorted(cfg.get('variants', {}))}")
    cfg["dqn"].update(cfg["variants"][args.variant])
    cfg["name"] = f"{cfg['name']}_{args.variant}"
run_dir = run_dir_for(cfg["name"], args.smoke)  # smoke runs: results/<name>_smoke, never the real run's directory
if args.report:
    curves = pd.concat([pd.read_csv(f) for f in sorted(run_dir.glob("curves_seed_*.csv"))], ignore_index=True)
    summary, astar, noop = dqn_report(cfg, curves)
    table_dir, fig_dir = (run_dir, run_dir) if args.smoke else (Path("results/summary"), Path("docs/media"))
    table_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(table_dir / f"{cfg['name']}.csv", index=False)
    plot_dqn_progress(curves, astar, noop, fig_dir / f"{cfg['name']}_progress.png")
    print(summary.round(3).to_string(index=False))
else:
    # Week 9 runs are never overwritten; Week 8 configs keep their original (overwriting) behaviour.
    guard_overwrite = cfg["name"].startswith("week9") and not args.smoke
    for seed in [args.seed] if args.seed is not None else cfg["seeds"]:
        for f in (f"curves_seed_{seed}.csv", f"seed_{seed}.pt"):
            if guard_overwrite and (run_dir / f).exists():
                raise SystemExit(f"{run_dir}/{f} exists; runs are never overwritten")
        curves = train_dqn(cfg, seed, run_dir, smoke=args.smoke)
        curves.to_csv(run_dir / f"curves_seed_{seed}.csv", index=False)
        print(f"seed {seed}: {len(curves)} episodes, {curves['step'].iloc[-1]} steps, "
              f"{curves['seconds'].iloc[-1]:.0f} s")
