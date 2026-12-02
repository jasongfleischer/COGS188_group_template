# Week 9: longer DQN training, small hyperparameter screen, DQN vs A* with and without the monitor

Scope (Yiming, from the Week 9 plan): train the Double/Dueling DQN for 1M steps on 5 seeds, run a small hyperparameter
screen, and compare DQN with A* with no saboteur, a saboteur without the monitor, and a saboteur with the Week 7
monitor, on 20+ held-out episodes. Feature ablation and local search (Nathan) and the tabular / final fleet table
(Rohan) are not part of this page.

## Summary

- **Training.** gamma 0.95 ("gamma_low") was chosen by a pre-defined rule from a 5-variant pilot (300k steps, 2 seeds
  each). Five new 1M-step runs (seeds 8100-8104) took 919-952 s each. The validation curves rise to about 9 learner
  deliveries and then fluctuate (+-1.2); they are not clearly converged.
- **Held-out evaluation.** 3 scenarios x (A* + 5 DQN checkpoints) x 30 seeds (10000-10029) = 540 episodes, all 500 steps.
  With no saboteur, the DQN learner delivers 10.0 per episode on average against 16.3 for an A* robot in the same slot
  (62%; checkpoints 48-69%).
- **Monitor.** The monitored fleet delivers more than the blind fleet in this setting (goal_blocker on `tiny`). Learner:
  A* +3.70 deliveries [2.90, 4.53], DQN +1.40 [0.97, 1.81]. About 80% of the DQN fleet gain goes to the A* teammates
  (+5.61 [4.98, 6.24]); the DQN learner itself gains +1.40. The saboteur was flagged in 180 of 180 monitored episodes;
  A* teammates were never flagged (0 of 360 robot-episodes); the DQN learner was flagged in 2 of 150.
- **Not claimed:** that gamma_low beats the baseline at 1M steps (no 1M baseline was run), that longer training
  caused the improvement over Week 8, or that the monitor helps in other layouts or against other saboteur behaviours.
  See Limitations.

## Implementation

- `FleetEnv` (`src/warehouse_sabotage/rl/fleet_env.py`) takes `oracle` (default `True`) and `monitor` (path of a saved
  `QuarantineMonitor`). Week 8 behaviour is unchanged when neither is given. A fresh monitor is loaded in every `reset`
  and watches all four robots, the learner included.
- The learner's action is set before the fleet step. Earlier the monitor would have logged it as `NOOP`.
- `LearnerContext` keeps the learner an obstacle for the A* robots in every condition. With `oracle=False` the base
  planner would otherwise treat the unplanned learner as a cooperating robot.
- The learner has no plan or target (`planned_cells = []`, `target = NaN`). The monitor was trained on A* traces, so
  this is a distribution shift. It is not patched; flags are measured instead.
- `quarantine_steps: 0` (PR #8): only the flagged robot's current tile is avoided; no tile is blocked permanently.
  Flags still make `FleetContext.is_rogue` true, so honest A* robots plan around the flagged robot.
- Blind and monitored runs use `oracle=False`; the no-saboteur runs use `oracle=True` (irrelevant without a saboteur).
- The saboteur's -50 reward on first flag (`SabotageRewardWrapper`) goes only into the saboteur's own reward entry.
  Nothing in the evaluation reads it (the scripted saboteur and A* robots do not use rewards, the DQN is frozen, and the
  learner is never the saboteur), so it cannot change any outcome here.
- Flag accounting (`env.stats`, monitored runs): `saboteur_flagged`, `saboteur_flag_step`, `learner_flagged`,
  `astar_flagged` (A* teammates), and the highest window score per role. Monitor `data/models/logistic_v2.joblib`
  (gitignored; from Week 7): window 20, stride 10, persist 4, tau 0.860, 12 features equal to `FEATURES`.
- A flag needs 4 consecutive scored windows, the first scored after step 21 and then every 10 steps, so the earliest
  possible flag is at step 51.

## Experiments and seeds

| stage | config | output (local, gitignored) |
|---|---|---|
| pilot | `configs/week9_dqn_pilot.yaml` | `results/week9_dqn_pilot_<variant>/` |
| long training | `configs/week9_dqn_long_gamma_low.yaml` | `results/week9_dqn_long_gamma_low/` |
| held-out evaluation | `configs/week9_eval.yaml` | `results/week9_eval_gamma_low/` |

Seeds: training 8100-8104 (pilot 8100, 8101); validation (training-time monitoring and variant choice) 9100-9104;
held-out final 10000-10029; smoke 19000-19001. The Week 8 validation seeds 9000-9004 were not reused. Held-out seeds
were not used for any selection. The 1M runs are new training, not a resume of Week 8 or pilot checkpoints.

## Pilot: one-change-at-a-time screen

300k steps, seeds 8100 and 8101, greedy evaluation on validation seeds 9100-9104, no saboteur
(`results/summary/week9_dqn_pilot_comparison.csv`). A* in the same slot on the same seeds: learner 16.0, fleet 63.4.

| variant | change from baseline | learner deliveries | worst seed | fleet honest deliveries |
|---|---|---:|---:|---:|
| baseline | - | 4.0 | 2.4 | 47.7 |
| lr_low | lr 0.0001 | 4.1 | 3.6 | 49.0 |
| gamma_low | gamma 0.95 | **8.5** | 8.2 | 54.0 |
| eps_slow | eps_decay_frac 0.8 | 3.8 | 3.4 | 48.8 |
| no_shaping | pickup bonus 0 | 3.2 | 2.2 | 51.0 |

Selection rule, fixed before the runs: a variant replaces the baseline only if its mean learner deliveries exceed the
baseline's by at least 1.0, its worst seed is at least the baseline's worst seed, and its fleet deliveries stay above
90% of the baseline's. Only gamma_low qualified. This is a screen on 2 seeds and 5 validation episodes, not evidence
that one setting is better.

## Long training: gamma_low, 1M steps x 5 seeds

Hyperparameters: Week 8 baseline except gamma 0.95 (lr 0.0005, eps 1.0 to 0.05 over the first 50% of steps, pickup bonus
1.0, hidden 128, batch 64, buffer 100k, target sync 2000). Curves on the validation seeds:
![learning curves](media/week9_gamma_low_curves.png)

| seed | seconds | train last-100 learner deliveries | validation eval, final | last 10 evals mean (sd) |
|---|---:|---:|---:|---:|
| 8100 | 950 | 9.96 | 9.8 | 9.20 (1.25) |
| 8101 | 946 | 8.64 | 9.4 | 8.96 (0.79) |
| 8102 | 952 | 9.80 | 9.6 | 9.04 (0.96) |
| 8103 | 949 | 10.05 | 10.8 | 9.36 (1.25) |
| 8104 | 919 | 9.15 | 8.6 | 8.72 (1.93) |

For reference, Week 8 (baseline, 300k steps) had 4.8 +- 2.3 in the last 100 training episodes. That comparison mixes
gamma, training length and seeds; it does not isolate either. The final checkpoint of each run is used (not the best).

## Held-out evaluation: DQN vs A*, three scenarios

Protocol: `scripts/eval_week9_dqn.py`; greedy policy, no gradient updates; every policy plays the same 30 seeds in
every scenario (10000-10029); saboteur = `goal_blocker` on `tiny`; blind and monitored use `oracle=False`; monitored uses
`logistic_v2`, `quarantine_steps` 0. Tables are produced by `scripts/analyze_week9_eval.py` from `episodes.csv`
(`results/summary/week9_gamma_low_*.csv`). **Learner deliveries** are the controlled robot's; **teammate deliveries** are
the other honest robots'; `honest_deliveries` in the raw CSV is learner plus teammates.

Mean deliveries per episode (DQN = mean of the five checkpoints):

| scenario | A* learner | DQN learner | A* teammates | DQN teammates |
|---|---:|---:|---:|---:|
| no saboteur (4 honest robots) | 16.27 | 10.02 | 48.57 | 46.55 |
| saboteur, blind | 9.43 | 5.75 | 20.13 | 18.37 |
| saboteur, monitored | 13.13 | 7.15 | 25.47 | 23.99 |

Fleet totals differ in robot count across scenarios (4 honest robots without a saboteur, 3 with one), so compare them
only within the two saboteur scenarios or per robot. The no-saboteur learner slot is also drawn from 4 robots instead of 3,
so it is a normal-operation reference, not a seed-paired control.

Paired difference Monitored - Blind (per evaluation seed, 95% percentile bootstrap, 10,000 resamples, seed 0):

| metric | policy | mean diff | 95% CI | seeds better / equal / worse |
|---|---|---:|---|---|
| learner | A* | +3.70 | [2.90, 4.53] | 28 / 2 / 0 |
| learner | DQN pooled | +1.40 | [0.97, 1.81] | 24 / 2 / 4 |
| teammates | A* | +5.33 | [3.97, 6.73] | 27 / 1 / 2 |
| teammates | DQN pooled | +5.61 | [4.98, 6.24] | 30 / 0 / 0 |
| learner + teammates | A* | +9.03 | [7.60, 10.43] | 30 / 0 / 0 |
| learner + teammates | DQN pooled | +7.01 | [6.16, 7.86] | 30 / 0 / 0 |

DQN pooled averages the five checkpoints within each evaluation seed, giving 30 seed-level differences (not 150
independent observations). Resampling checkpoints as well as seeds widens the intervals but they still exclude zero:
learner [0.77, 2.01], teammates [4.76, 6.47], fleet [5.89, 8.17]. Per checkpoint, the learner gain is +1.87, +1.30,
+1.13, +1.77, +0.93 (8100-8104); these per-checkpoint rows are exploratory (up to 8 of 30 seeds are worse).
All 540 episodes ran the full 500 steps.

Detection and false flags (monitored scenario):

| policy | saboteur flagged | flag step median (mean) | learner flagged | A* teammates flagged |
|---|---:|---:|---:|---:|
| A* | 30 / 30 | 61 (69.3) | 0 / 30 | 0 / 60 |
| DQN (each of 5 checkpoints) | 30 / 30 each | 71-106 (87-112) | 0 / 30 each except 8103: 2 / 30 | 0 / 60 each |

- The earliest possible flag step is 51. DQN episodes are flagged later than A* episodes on average (pooled median 91
  vs 61; later in 24 of 30 seeds). The reason is not established.
- Both learner flags are checkpoint 8103 (seeds 10001 and 10014). Two flags out of 150 is a descriptive rate; if flags
  fell at random among the 540 honest robot-episodes, the chance that both land on a DQN learner is 0.077. The mean
  learner window score is lower for the DQN (0.63) than for the A* robot in the learner slot (0.75), so the data do
  not show DQN behaviour to be systematically more suspicious. A flag on the learner changes nothing here, because the
  learner is already an obstacle for the A* robots.
- A single window score above tau happened for a teammate in 114 of 180 monitored episodes and for the learner in 33
  of 180. No robot was flagged only because a flag requires 4 consecutive windows; the false-flag result depends on that
  persistence rule.
- `quarantine_tiles_max` was 0 in every episode.

## What the evidence supports

- With a saboteur present (goal_blocker, `tiny`), turning the online monitor on raises honest deliveries compared with
  the same fleet without it, for an A* robot or a DQN robot in the learner slot, in all five checkpoints.
- The monitor trained on A* traces detected the saboteur in every episode when a DQN robot was in the fleet, and
  flagged the DQN robot in 2 of 150 episodes.
- The mechanism is the fleet planner: a flag makes the honest A* robots treat the saboteur as an obstacle at its current
  tile. The blind A* fleet does not treat it as an obstacle at all. The DQN does not see flags (its observation and
  reward carry no monitor information); its gain is a side effect of its A* teammates replanning.

## Limitations

- One saboteur behaviour (goal_blocker) on one layout (`tiny`). The other behaviours and `tiny_choke`/`small` were not
  run, so no claim is made about them. Deadlock rate was not recorded.
- The size of the monitor's effect depends on the blind baseline, which ignores the saboteur completely. No oracle
  upper bound was run. There is no monitored no-saboteur run, so the cost of the monitor when no saboteur exists is
  not measured.
- No 1M-step baseline (gamma 0.99) was trained, and the pilot used 2 seeds, so gamma_low is not shown to beat the
  baseline, and the gain over Week 8 cannot be attributed to gamma or to training length. The epsilon schedule scales
  with total steps, so a 1M run is not a continuation of a 300k run. Validation curves fluctuate (sd about 1.2).
- The A* robot in the learner slot takes part in cooperative reservations; the DQN does not, and the A* teammates treat
  it as an obstacle. Fleet differences between A* and DQN cannot be attributed to the learning algorithm alone.
- The DQN was trained with no saboteur and is not monitor-aware. 30 evaluation seeds support the main effects; they
  are too few for per-checkpoint comparisons or for estimating small false-flag rates (0 of 360 teammate
  robot-episodes bounds the per-robot-episode rate only at about 0.8%).
- The evaluation ran on the working tree on top of commit `253a632` before the code was committed (`meta.json`
  records that base commit). No source, config or test file changed between the start of long training and the
  evaluation (file modification times).

## Reproduce

Two levels, which need different files.

**A. Re-derive the tables and figure from committed data (fresh clone, no torch, no monitor file needed).**
The per-episode evaluation table and the training curves are committed under
`results/summary/week9_gamma_low_eval/` (`episodes.csv`, `meta.json`) and `results/summary/week9_gamma_low_train/`
(`curves_seed_*.csv`):

```
python scripts/analyze_week9_eval.py --eval results/summary/week9_gamma_low_eval --train results/summary/week9_gamma_low_train
```

This regenerates `results/summary/week9_gamma_low_{paired,levels,detection,training}.csv` and
`docs/media/week9_gamma_low_curves.png`; re-running it on the committed inputs leaves them byte-identical. Always pass
`--eval` and `--train`: the defaults point at the gitignored `results/week9_*` run directories, and `--train` with no
curves present would overwrite the committed training CSV and figure with empty output. The pilot table
`week9_dqn_pilot_comparison.csv` is committed output of `scripts/compare_pilot.py` and needs the pilot checkpoints to
regenerate.

**B. Re-run the experiments (needs torch, rware, the Week 7 monitor file).**

```
python -m pytest -q
caffeinate -i bash scripts/run_week9_pilot.sh            # pilot, about 70-80 min, then compare_pilot.py
caffeinate -i bash scripts/run_week9_long.sh             # long training, about 80 min
python scripts/eval_week9_dqn.py --checkpoints results/week9_dqn_long_gamma_low --out results/week9_eval_gamma_low
```

`data/models/logistic_v2.joblib` is gitignored and must exist (copy from the Week 7 run or regenerate with
`scripts/train_monitor.py`). Checkpoints (`seed_*.pt`), logs and the original run directories stay in `results/` on the
local machine; a PR does not carry model weights. Re-running the training commands reproduces them (same seeds, same
configs). The three tests in `tests/test_week9_artifacts.py` check the monitor file's contents and are skipped when it
is absent, so a fresh clone is expected to report 3 skipped (not yet confirmed on a clean clone).

`configs/week9_dqn_long.yaml` (baseline gamma 0.99, 1M steps, same seeds) was prepared but **not run**; it is the config
for the 1M baseline control listed under limitations. `train_dqn.py` refuses to overwrite an existing Week 9 checkpoint
or curves file; Week 8 configs keep their original behaviour.
