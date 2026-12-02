"""Hill climbing vs simulated annealing search for the monitor (Task 2).

python scripts/search_monitor.py [--prefix week7_data] [--data data] [--smoke]
                                 [--n-runs 20] [--budget 150]

Reads data/episodes/<prefix>__*/, builds windows at length 20 stride 10,
runs the local-search comparison, writes results/summary/week9_search_runs.csv,
week9_search_trace.csv, week9_search_landscape.csv, week9_search_best.csv.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from warehouse_sabotage.eval.logging import load_run
from warehouse_sabotage.monitor.dataset import build_windows, split_by_seed
from warehouse_sabotage.monitor.search import (WINDOW_LENGTHS, PERSISTS,
                                               QUANTILE_LEVELS, Landscape,
                                               compare_search, exhaustive,
                                               hill_climb, simulated_annealing)

p = argparse.ArgumentParser()
p.add_argument("--prefix", default="week7_data")
p.add_argument("--data", default="data")
p.add_argument("--smoke", action="store_true",
               help="smaller budget, fewer runs, one split seed")
p.add_argument("--n-runs", type=int, default=20, help="independent runs per method")
p.add_argument("--budget", type=int, default=150, help="objective call budget per run")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("search_monitor")

runs = sorted(d.name for d in (Path(args.data) / "episodes").glob(f"{args.prefix}__*"))
episodes = []
for r in runs:
    ep = load_run(args.data, r)
    if args.smoke:
        ep = ep.groupby(["run_name", "episode_seed"], group_keys=False).apply(lambda g: g.head(40))
    episodes.append(ep)
episodes = pd.concat(episodes, ignore_index=True)
windows = build_windows(episodes, window=20, stride=10)
windows["split"] = split_by_seed(windows, seed=args.seed)
train = windows[windows["split"] == "train"]
val = windows[windows["split"] == "val"]
test = windows[windows["split"] == "test"]
log.info("train %d windows, val %d, test %d", len(train), len(val), len(test))

landscape = Landscape(train, val)
log.info("landscape: %d states, %d model fits", len(landscape._j), landscape.n_fits)

result = compare_search(landscape, n_runs=args.n_runs, budget=args.budget, seed=args.seed)
s = result["summary"]

out = Path("results/summary")
out.mkdir(parents=True, exist_ok=True)

rows = []
for i, j in enumerate(result["hc_results"]):
    rows.append({"method": "hill_climb", "run": i, "best_j": j})
for i, j in enumerate(result["sa_results"]):
    rows.append({"method": "simulated_annealing", "run": i, "best_j": j})
pd.DataFrame(rows).to_csv(out / "week9_search_runs.csv", index=False)

trace_rows = []
for i, trace in enumerate(result["hc_traces"]):
    for call, j in enumerate(trace):
        trace_rows.append({"method": "hill_climb", "run": i, "call": call, "best_j": j})
for i, trace in enumerate(result["sa_traces"]):
    for call, j in enumerate(trace):
        trace_rows.append({"method": "simulated_annealing", "run": i, "call": call, "best_j": j})
pd.DataFrame(trace_rows).to_csv(out / "week9_search_trace.csv", index=False)

land_rows = []
for state, j in result["all_states"]:
    land_rows.append({
        "window": state.window, "q_idx": state.q_idx, "p_idx": state.p_idx,
        "tau": state.tau, "persist": state.persist, "J": j,
    })
pd.DataFrame(land_rows).to_csv(out / "week9_search_landscape.csv", index=False)

hc_best_state, hc_best_j, _ = hill_climb(landscape, budget=args.budget,
                                          rng=np.random.default_rng(42))
sa_best_state, sa_best_j, _ = simulated_annealing(landscape, budget=args.budget,
                                                   rng=np.random.default_rng(43))
exh_state, exh_j = exhaustive(landscape)

best_rows = [
    {"method": "hill_climb", "window": hc_best_state.window, "q_idx": hc_best_state.q_idx,
     "p_idx": hc_best_state.p_idx, "tau": hc_best_state.tau, "persist": hc_best_state.persist,
     "J": hc_best_j},
    {"method": "simulated_annealing", "window": sa_best_state.window, "q_idx": sa_best_state.q_idx,
     "p_idx": sa_best_state.p_idx, "tau": sa_best_state.tau, "persist": sa_best_state.persist,
     "J": sa_best_j},
    {"method": "exhaustive", "window": exh_state.window, "q_idx": exh_state.q_idx,
     "p_idx": exh_state.p_idx, "tau": exh_state.tau, "persist": exh_state.persist,
     "J": exh_j},
]
pd.DataFrame(best_rows).to_csv(out / "week9_search_best.csv", index=False)

print(f"Exhaustive best: window={exh_state.window}, tau={exh_state.tau:.4f}, persist={exh_state.persist}, J={exh_j:.4f}")
print(f"HC best J: {hc_best_j:.4f}, gap: {exh_j - hc_best_j:.4f}")
print(f"SA best J: {sa_best_j:.4f}, gap: {exh_j - sa_best_j:.4f}")
print("done")