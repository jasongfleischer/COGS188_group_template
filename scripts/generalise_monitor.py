"""Leave-one-behaviour-out generalisation CLI (Task 3).

python scripts/generalise_monitor.py [--prefix week7_data] [--data data]
                                     [--split-seeds 0 1 2]

Reads data/episodes/<prefix>__*/, builds windows, runs leave-one-behaviour-out,
writes results/summary/week9_generalisation.csv and week9_generalisation_summary.csv.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from warehouse_sabotage.eval.logging import load_run
from warehouse_sabotage.monitor.dataset import build_windows
from warehouse_sabotage.monitor.generalisation import leave_one_behaviour_out

p = argparse.ArgumentParser()
p.add_argument("--prefix", default="week7_data")
p.add_argument("--data", default="data")
p.add_argument("--split-seeds", type=int, nargs="+", default=[0, 1, 2])
args = p.parse_args()
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("generalise_monitor")

runs = sorted(d.name for d in (Path(args.data) / "episodes").glob(f"{args.prefix}__*"))
windows = []
for r in runs:
    ep = load_run(args.data, r)
    windows.append(build_windows(ep, window=20, stride=10))
windows = pd.concat(windows, ignore_index=True)
log.info("%d windows from %d runs", len(windows), len(runs))

leave_one_behaviour_out(windows, split_seeds=tuple(args.split_seeds))
print("done")