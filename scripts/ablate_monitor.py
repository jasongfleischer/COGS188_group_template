"""Feature ablation CLI for the Week 9 logistic monitor (Task 1).

python scripts/ablate_monitor.py [--prefix week7_data] [--data data] [--smoke]
                                 [--split-seeds 0 1 2]

Reads data/episodes/<prefix>__*/, builds windows, runs feature ablation,
writes results/summary/week9_ablation.csv, week9_ablation_summary.csv,
week9_feature_auc.csv.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from warehouse_sabotage.eval.logging import load_run
from warehouse_sabotage.monitor.ablation import run_feature_ablation
from warehouse_sabotage.monitor.dataset import build_windows

p = argparse.ArgumentParser()
p.add_argument("--prefix", default="week7_data")
p.add_argument("--data", default="data")
p.add_argument("--smoke", action="store_true",
               help="2 episodes per condition, small window, one split seed")
p.add_argument("--split-seeds", type=int, nargs="+", default=[0, 1, 2],
               help="split seeds to repeat over (exposes variance)")
args = p.parse_args()
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("ablate_monitor")

runs = sorted(d.name for d in (Path(args.data) / "episodes").glob(f"{args.prefix}__*"))
windows, missing = [], []
for r in runs:
    ep = load_run(args.data, r)
    if args.smoke:
        ep = ep.groupby(["run_name", "episode_seed"], group_keys=False).apply(lambda g: g.head(40))
    windows.append(build_windows(ep, window=20, stride=10))
    missing.append(ep.groupby("is_saboteur")["target_x"].apply(lambda s: s.isna().mean()))
windows = pd.concat(windows, ignore_index=True)
log.info("%d windows from %d runs", len(windows), len(runs))
log.info("share of rows without a planner target, by is_saboteur: %s",
         pd.concat(missing).groupby(level=0).mean().round(4).to_dict())

split_seeds = [0] if args.smoke else args.split_seeds
run_feature_ablation(windows, split_seeds=tuple(split_seeds))
print("done")