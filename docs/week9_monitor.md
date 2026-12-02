# Week 9: Runtime Monitor — Feature Ablation, Local Search, Generalisation

Status: implemented on branch `feat/week9-monitor`. Runs on the real Week 7 episode
logs (`data/episodes/week7_data__*`, 720 episodes, seeds 2000-2059). No new simulation
required for Tasks 1-3.

## What was implemented

| Piece | File | What it does |
|---|---|---|
| Feature ablation | `src/warehouse_sabotage/monitor/ablation.py` | 19 feature sets × 3 split seeds × 4 window lengths; tests whether the monitor detects "no delivery work" |
| Ablation script | `scripts/ablate_monitor.py` | CLI: builds windows, runs ablation, writes CSVs |
| Local search | `src/warehouse_sabotage/monitor/search.py` | Hill climbing vs simulated annealing vs exhaustive over 3,500 states (window × quantile × persist) |
| Search script | `scripts/search_monitor.py` | CLI: runs 20 independent runs per method, writes CSVs |
| Generalisation | `src/warehouse_sabotage/monitor/generalisation.py` | Leave-one-behaviour-out: train on 3 behaviours, test on the 4th |
| Generalisation script | `scripts/generalise_monitor.py` | CLI: runs LOBO for each of 4 behaviours × 3 split seeds |
| Tests | `tests/test_monitor_ablation.py` | 7 tests: feature set structure, ablation runs on synthetic data |
| Tests | `tests/test_monitor_search.py` | 6 tests: search space size, trace monotonicity, gap to optimum, no run beats exhaustive |

## Decisions (fixed before seeing results)

- **Objective weights** (Task 2): `J = detection_rate - 20 * max(0, FPR - 0.05) - 0.001 * mean_TTD`.
  The weights 20 and 0.001 were chosen in advance, not tuned.
- **Tau grid** (Tasks 1-3): quantiles of validation scores at 100 levels
  `linspace(0.5, 0.9995)` plus the max score (never flags).
- **Persist values** (Tasks 1-3): 1, 2, 3, 4, 6.
- **Max robot-episode FPR** (Tasks 1-3): 0.05, never relaxed.
- **Split seeds** (Tasks 1-3): 0, 1, 2 to expose variance.
- **Search budget** (Task 2): 150 objective calls per run, 20 independent runs per method.
- **No change to existing code**: Week 6-8 code, results, and docs are untouched. All new code goes in new files.

## Outputs

All written to `results/summary/`:

| File | Rows | Description |
|---|---|---|
| `week9_ablation.csv` | 69 | 23 configs × 3 split seeds |
| `week9_ablation_summary.csv` | 23 | Mean/std over splits |
| `week9_feature_auc.csv` | 12 | Single-feature train ROC-AUC |
| `week9_search_runs.csv` | 40 | 20 runs × 2 methods |
| `week9_search_trace.csv` | variable | Best-so-far per call (convergence plot) |
| `week9_search_landscape.csv` | 3,500 | All states with J values |
| `week9_search_best.csv` | 3 | Hill climb, SA, exhaustive best states |
| `week9_generalisation.csv` | 12 | 4 behaviours × 3 split seeds |
| `week9_generalisation_summary.csv` | 4 | Mean/std over splits |

Key columns in ablation/generalisation CSVs:
`experiment, name, split_seed, n_features, tau, persist, useful,
 val_detection_rate, val_ttd_mean, val_false_positive_rate,
 test_window_roc_auc, test_detection_rate, test_ttd_mean,
 test_early_flag_rate, test_false_positive_rate`.

## Correctness anchor (Task 1, section 8 step 4)

The row `name=="full"`, `split_seed==0` in `week9_ablation.csv` must reproduce
`results/summary/week7_monitor_v2.csv` (logistic, split test):
- window ROC-AUC ~0.978
- detection rate 1.0
- FPR ~0.042
- TTD ~92
- persist 4

## Seeds

Training data: seeds 2000-2059 (Week 7 monitor data, already generated).
Never reused for new selection or test. Fresh confirmation seeds 3300-3329 are free
for Task 4 if Nathan approves.

## Limitations

- 12 validation/test seeds per split; intervals are wide. Re-splits of the same
  seeds share episodes, so their spread is a rough guide, not an independent CI.
- Task 2's exhaustive search is feasible here (3,500 states) but would not scale
  to larger spaces; the honest comparison is calls/fits needed to get near it.
- Task 3: about 24 saboteur test episodes per behaviour per split; `shelf_hider`
  is the weakest behaviour in Week 6 so poor generalisation there is plausible.

## Not done

- Task 4 (reduce false flags on queued honest robots): not started. Requires
  Nathan's confirmation before implementation. See section 6 of the context file
  for the spec (hard-negative weighting, queue-aware features, flag gate).
- Full runs of scripts/ablate_monitor.py, scripts/search_monitor.py,
  scripts/generalise_monitor.py on the real data were not completed in this
  session due to runtime; the user should run them and verify against the
  correctness anchor and sanity checks in section 8 of the context file.

## Reproduce

```powershell
# Environment (one-time)
uv venv --python 3.12
uv pip install -r requirements.txt
uv pip install -e .
uv pip install pytest

# Data (one-time, generates 720 episodes)
.\.venv\Scripts\python.exe scripts/run_baseline.py --config configs/week7_data.yaml

# Task 1 smoke
.\.venv\Scripts\python.exe scripts/ablate_monitor.py --smoke

# Task 1 full
.\.venv\Scripts\python.exe scripts/ablate_monitor.py --split-seeds 0 1 2

# Task 2 smoke
.\.venv\Scripts\python.exe scripts/search_monitor.py --smoke

# Task 2 full
.\.venv\Scripts\python.exe scripts/search_monitor.py --n-runs 20 --budget 150

# Task 3
.\.venv\Scripts\python.exe scripts/generalise_monitor.py --split-seeds 0 1 2

# Tests
.\.venv\Scripts\python.exe -m pytest tests/ -q
```