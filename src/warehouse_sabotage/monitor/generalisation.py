"""Leave-one-behaviour-out generalisation for the Week 9 monitor (Task 3).

Does the monitor detect a saboteur behaviour it never saw? For each behaviour
b in {goal_blocker, corridor_parker, shelf_squatter, shelf_hider}:
  * Exclude EVERY run of b (saboteur and honest robots) from training and validation.
  * Fit on the remaining behaviours plus negative runs (no_saboteur, idle_robot).
  * Choose tau and persist on validation windows that also exclude b.
  * Test on b plus the negative runs, test seeds only.
  * Repeat over split seeds 0, 1, 2.

Outputs: results/summary/week9_generalisation.csv (12 rows),
         results/summary/week9_generalisation_summary.csv.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .ablation import _eval_split, _tau_grid, MAX_FPR, MIN_DETECTION, PERSISTS
from .dataset import build_windows, split_by_seed
from .features import FEATURES
from .logistic import fit_logistic, select_tau
from .selection import select_flagging

log = logging.getLogger("generalisation")

BEHAVIOURS = ("goal_blocker", "corridor_parker", "shelf_squatter", "shelf_hider")
NEGATIVE = ("no_saboteur", "idle_robot")


def leave_one_behaviour_out(windows: pd.DataFrame, split_seeds: tuple[int, ...] = (0, 1, 2),
                            out_dir: Path | str = Path("results/summary")) -> pd.DataFrame:
    """Run leave-one-behaviour-out generalisation and write CSVs.

    Returns the generalisation DataFrame (one row per behaviour x split_seed).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    for behaviour in BEHAVIOURS:
        # Exclude every run of this behaviour from training and validation
        excl = windows[windows["saboteur_behaviour"] == behaviour]["run_name"].unique()
        remaining = windows[~windows["run_name"].isin(excl)].copy()

        for split_seed in split_seeds:
            remaining["split"] = split_by_seed(remaining, seed=split_seed)
            train = remaining[remaining["split"] == "train"]
            val = remaining[remaining["split"] == "val"]

            # Test on the held-out behaviour plus negatives, test seeds only
            test_behav = windows[windows["saboteur_behaviour"] == behaviour]
            test_neg = windows[windows["saboteur_behaviour"].isin(NEGATIVE)]
            test = pd.concat([test_behav, test_neg], ignore_index=True)
            test["split"] = split_by_seed(test, seed=split_seed)
            test = test[test["split"] == "test"]

            if len(train) == 0 or len(val) == 0 or len(test) == 0:
                log.warning("behaviour %s seed %d: empty split (train=%d val=%d test=%d)",
                            behaviour, split_seed, len(train), len(val), len(test))
                continue

            row = _eval_split(train, val, test, FEATURES, split_seed)
            row.update({"experiment": "generalisation", "name": behaviour,
                        "held_out_behaviour": behaviour})
            rows.append(row)

    gen = pd.DataFrame(rows)
    gen_path = out_dir / "week9_generalisation.csv"
    gen.to_csv(gen_path, index=False)
    log.info("wrote %s (%d rows)", gen_path, len(gen))

    summary = gen.groupby("name", sort=False).agg(
        n_features=("n_features", "first"),
        tau=("tau", "mean"),
        persist=("persist", "mean"),
        useful=("useful", "mean"),
        val_detection_rate=("val_detection_rate", "mean"),
        val_ttd_mean=("val_ttd_mean", "mean"),
        val_false_positive_rate=("val_false_positive_rate", "mean"),
        test_window_roc_auc=("test_window_roc_auc", ["mean", "std"]),
        test_detection_rate=("test_detection_rate", ["mean", "std"]),
        test_ttd_mean=("test_ttd_mean", ["mean", "std"]),
        test_early_flag_rate=("test_early_flag_rate", ["mean", "std"]),
        test_false_positive_rate=("test_false_positive_rate", ["mean", "std"]),
    )
    summary.columns = ["_".join(c) if isinstance(c, tuple) else c for c in summary.columns]
    summary = summary.reset_index()
    summary_path = out_dir / "week9_generalisation_summary.csv"
    summary.to_csv(summary_path, index=False)
    log.info("wrote %s (%d rows)", summary_path, len(summary))

    return gen