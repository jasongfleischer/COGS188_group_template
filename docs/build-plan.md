# Map Diversity × Sensor Noise in MetaDrive: Guided Build Plan

> **How to use this plan:** this is a *learning* plan. The team writes the code; Claude explains, reviews, and answers questions. Work one task at a time. Each task has five parts:
> - **Concept:** why the task exists
> - **Build:** the exact names and files to create; you write the bodies
> - **Check:** tests and commands that prove it works
> - **Questions:** answer these before moving on; ask Claude if you're stuck
> - **Owner**
>
> Checkboxes (`- [ ]`) track progress.

**Goal:** Train PPO driving agents in MetaDrive under a 2×2 design ({5, 50 maps} × {clean, noisy LiDAR training}) and measure generalization and robustness on held-out maps at noise levels L0–L3.

**Architecture:** Code that has to run as a DataHub job lives in `src/` and `scripts/` as plain Python files. Exploration and understanding happen in your working notebook, `notebooks/01_explore.ipynb`, which imports from `src/`. The final report notebook only loads saved CSVs and figures; it never trains.

**Tech stack:** Python 3.11, `metadrive-simulator==0.4.3`, `stable-baselines3` (PPO), `gymnasium`, `numpy`, `pandas`, `matplotlib`, `pytest`.

**Spec:** [`docs/design.md`](design.md) (read §6–§7 before starting).

## Global constraints

- Python **3.11**. The PyPI MetaDrive wheel does not support 3.12.
- Env config, identical in every run: `traffic_density=0.1`, `accident_prob=0.8`, `horizon=1000`, `use_render=False`.
- Splits by `(start_seed, num_scenarios)`: train-fixed `(1000, 5)`, train-varied `(1000, 50)`, validation `(500, 20)`, test `(0, 50)`.
- Noise levels (σ, dropout p, range clip c):

  | Level | σ | p | c |
  |---|---|---|---|
  | L0 | 0 | 0 | 1.0 |
  | L1 | 0.05 | 0.10 | 0.8 |
  | L2 | 0.10 | 0.25 | 0.6 |
  | L3 | 0.20 | 0.50 | 0.4 |

- **Noise order:** noise on hit beams only (<1.0), then clip to [0,1], then range clip (>c becomes 1.0), then dropout (becomes 1.0).
- PPO: SB3 defaults except the learning rate, which comes from the sweep over {1e-4, 3e-4, 1e-3}. Use 8 `SubprocVecEnv` envs.
- Evaluation: deterministic actions, the final checkpoint only, and the **test split touched once** (Task 9).
- Training runs headless on DataHub (1080 Ti available; pick CPU or GPU by benchmark). Rendering and the demo happen on the Mac.

## Review focus

These are the failure modes most likely to quietly ruin results. Each one has a test in the task named in brackets.

1. **SB3 auto-reset reorders scenarios,** so evaluation isn't reproducible. Evaluating twice must give identical rows. [Task 5]
2. **LiDAR slice in the wrong place,** so noise corrupts speed or navigation instead of LiDAR. Non-LiDAR dimensions must be unchanged. [Task 3]
3. **Resumed training restarts its step counter,** so runs silently get different budgets. A resumed run must end at exactly `total_steps`. [Task 4]
4. **Simultaneous terminal flags** (crash and out-of-road on the same step). Rates are counted independently, and safe completion requires arriving with no crash and no departure. [Task 6]
5. **Test-seed leakage.** Split seed ranges must not overlap. [Task 2]

## Team ownership

| Owner | Tasks | Why it's a good fit |
|---|---|---|
| **Zahir** | 1, 2, 3, 10 | Environment, splits, noise wrapper, demo: the core of the novel experiment |
| **Yasir** | 4, 7, 8 | Training script, benchmark, sweep, DataHub jobs |
| **Muhammad** | 5, 6, 9 | Evaluator, statistics, figures, run registry |
| **Everyone** | 0, 11 | Setup on your own machine; writing the report |

Tasks 4 and 5–6 can start in parallel once Task 2 is done. Each owner explains their part to the others at a check-in. Everyone must understand the whole pipeline for the report.

## Schedule

| Date | Tasks |
|---|---|
| Nov 29–30 | 0, 1, 2, 3, 4 |
| Dec 1–2 | 5, 6, 7 |
| Dec 3–5 | 8 |
| Dec 6 | 9 |
| Dec 7–8 | 10, 11 |
| Dec 9 | Submit |

## File map

```
src/envs.py            # Task 2: config, splits, make_env
src/noise_wrapper.py   # Task 3: corrupt_lidar, LidarNoiseWrapper
src/analysis.py        # Task 6: metrics + paired bootstrap
scripts/train.py       # Task 4: train one condition/seed, checkpoint+resume
scripts/eval.py        # Task 5: evaluate a model on a split at a noise level
scripts/sweep.py       # Task 7: LR sweep driver
scripts/record.py      # Task 10: top-down demo video (Mac)
jobs/                  # Task 4/8: DataHub job scripts
tests/test_envs.py, tests/test_noise.py, tests/test_train.py, tests/test_eval.py, tests/test_analysis.py
notebooks/01_explore.ipynb   # your working notebook
results/  (episodes/, figures/, run_registry.csv, budget.md, lr_sweep.csv)
```

---

### Task 0: Environment setup (everyone, each on your own machine; Yasir also on DataHub)

**Concept:** reproducibility starts here. Pinned versions mean everyone's results are comparable and the TA can rerun them. MetaDrive needs Python 3.11.

- [ ] Create a Python 3.11 environment (conda or venv). Install `metadrive-simulator==0.4.3 stable-baselines3 gymnasium numpy pandas matplotlib pytest`.
- [ ] Create the folders from the file map. Write `requirements.txt` with the exact versions from `pip freeze` for these packages.
- [ ] **Check:** `python -c "from metadrive.envs import MetaDriveEnv; e=MetaDriveEnv(dict(use_render=False)); o,_=e.reset(); print(o.shape); e.close()"` prints `(259,)`.
- [ ] **DataHub (Yasir):**
  - Run the same check on DataHub.
  - Note the pod's CPU count (`nproc`), its RAM, and any job time limit in `results/budget.md`.
  - If MetaDrive won't install, write that down. The Mac becomes the training machine.
- [ ] Commit `requirements.txt` and the folders.

**Questions:**
1. Why does 3.12 fail?
2. What would go wrong if two teammates had different MetaDrive versions?

---

### Task 1: Explore the environment in your notebook (Zahir)

**Concept:** before you design anything around the observation, look at it. This is the PEAS lecture in practice. You're identifying the agent's Sensors (the 259-dim observation), its Actuators (the 2-dim action), and the Performance signals (the reward and the `info` flags).

- [x] In `notebooks/01_explore.ipynb`, create an env and print `observation_space`, `action_space`, and `env.config` for traffic, accidents, and horizon.
- [x] Step through one episode with random actions. Print the `info` keys at termination. Find the flags for arrival, crash with a vehicle or object, out-of-road, and timeout, plus the route-completion value.
- [x] **Find the LiDAR slice.** Look at the obs as you drive toward a vehicle or cone, and work out which 240 indices are LiDAR (they should drop below 1.0 as you get close). Expect them at the end: `obs[19:259]`. Confirm by reading `metadrive/obs/state_obs.py` (`LidarStateObservation.observe`).
- [x] Write in the notebook: the index layout, the info-key names, and what value means "no hit."

**Check:** you can say which indices are LiDAR, and why 1.0 means "nothing within 50 m."

**Questions:**
1. Is this task fully observable? Why or why not? (Agents lecture: environment properties.)
2. Why does setting dropped beams to 0.0 mislead the policy?
3. Which `info` flags could both be True on the same step?

---

### Task 2: `src/envs.py`: config, splits, env factory (Zahir)

**Concept:** experiments are only fair if every condition uses the same environment and only the training maps differ. A single factory function enforces that. Disjoint seed ranges are what make the test set "unseen" (the generalization theme from the function-approximation lecture).

**Interfaces, produced:**
- `ENV_CONFIG: dict` holds the global env settings.
- `SPLITS: dict[str, tuple[int, int]]`, with keys `"train_fixed"`, `"train_varied"`, `"val"`, `"test"`, mapped to `(start_seed, num_scenarios)`.
- `LIDAR_SLICE: slice`, as confirmed in Task 1.
- `make_env(split: str, noise_level: str | tuple = "L0", train_noise: bool = False, seed: int | None = None) -> gymnasium.Env`. Pass `train_noise=True` to sample from L0–L2 at every reset (Task 3).

- [x] **Write failing tests** in `tests/test_envs.py`:

```python
def test_splits_disjoint():
    ranges = {k: set(range(s, s + n)) for k, (s, n) in SPLITS.items()}
    assert not ranges["test"] & (ranges["train_varied"] | ranges["val"])
    assert not ranges["val"] & ranges["train_varied"]
    assert ranges["train_fixed"] <= ranges["train_varied"]

def test_make_env_obs_shape():
    env = make_env("val"); obs, _ = env.reset(seed=500)
    assert obs.shape == (259,); env.close()

def test_config_values():
    assert ENV_CONFIG["traffic_density"] == 0.1 and ENV_CONFIG["accident_prob"] == 0.8
    assert ENV_CONFIG["horizon"] == 1000 and ENV_CONFIG["use_render"] is False
```

- [x] Run `pytest tests/test_envs.py -v` and confirm it fails (import error).
- [x] Implement `src/envs.py`. `make_env` builds `MetaDriveEnv({**ENV_CONFIG, "start_seed": s, "num_scenarios": n})` and wraps it in `LidarNoiseWrapper` unless the noise level is L0 and `train_noise=False`. You can stub the wrapper until Task 3.
- [x] Run the tests and confirm they pass. Commit.

**Questions:**
1. Why is `train_fixed` a subset of `train_varied` rather than a separate set? What confound does that avoid?
2. What would happen to your RQ1 result if a test seed slipped into training?

---

### Task 3: `src/noise_wrapper.py`: the sensor-degradation model (Zahir)

**Concept:** this is your novel contribution. It corrupts the **S** in PEAS. Noisy observations make the problem a POMDP: the observation no longer fully determines the state (MDP lecture, "MDP can work even in non-Markov problems"). Noisy training is domain randomization. The order of operations is fixed by the spec, and the tests pin it down.

**Interfaces, produced:**
- `NOISE_LEVELS: dict[str, tuple[float, float, float]]` maps each level to `(sigma, p_drop, clip)`, using the values from Global constraints.
- `corrupt_lidar(lidar: np.ndarray, level: tuple[float, float, float], rng: np.random.Generator) -> np.ndarray`
- `class LidarNoiseWrapper(gymnasium.ObservationWrapper)`, constructed as `__init__(env, level="L0", train_levels: list[str] | None = None, seed=None)`. If `train_levels` is set, it samples one level uniformly at every `reset`. It only corrupts `obs[LIDAR_SLICE]`. `reset(seed=s)` also reseeds its RNG from `s`, so each scenario gets identical noise across policies.

- [x] **Write failing tests** in `tests/test_noise.py`:

```python
rng = lambda: np.random.default_rng(0)
x = np.linspace(0.05, 1.0, 240)

def test_L0_identity():
    assert np.array_equal(corrupt_lidar(x, NOISE_LEVELS["L0"], rng()), x)

def test_no_return_stays_exactly_one():
    ones = np.ones(240)
    for lvl in NOISE_LEVELS.values():
        assert np.all(corrupt_lidar(ones, lvl, rng()) == 1.0)

def test_output_in_unit_interval():
    out = corrupt_lidar(x, NOISE_LEVELS["L3"], rng())
    assert out.min() >= 0.0 and out.max() <= 1.0

def test_range_clip():
    out = corrupt_lidar(np.full(240, 0.7), (0.0, 0.0, 0.6), rng())
    assert np.all(out == 1.0)

def test_dropout_rate_and_value():
    out = corrupt_lidar(np.full(240_000, 0.3), (0.0, 0.25, 1.0), rng())
    dropped = out == 1.0
    assert abs(dropped.mean() - 0.25) < 0.01

def test_deterministic_given_seed():
    a = corrupt_lidar(x, NOISE_LEVELS["L2"], rng()); b = corrupt_lidar(x, NOISE_LEVELS["L2"], rng())
    assert np.array_equal(a, b)

def test_wrapper_leaves_non_lidar_dims():
    env = make_env("val", noise_level="L3")
    clean = make_env("val")
    o_noisy, _ = env.reset(seed=500); o_clean, _ = clean.reset(seed=500)
    mask = np.ones(259, bool); mask[LIDAR_SLICE] = False
    assert np.allclose(o_noisy[mask], o_clean[mask])
    env.close(); clean.close()
```

- [x] Run and confirm the tests fail.
- [x] Implement `corrupt_lidar` (about 6 lines of numpy) and the wrapper. Hint: `hit = lidar < 1.0`.
- [x] Run and confirm the tests pass. Then plot clean vs. L1/L2/L3 LiDAR for one frame in your notebook. That plot becomes a report figure.
- [x] Commit.

**Questions:**
1. Why sample the level per *episode* rather than per *step*?
2. Why hold L3 out of training?
3. Which real-world conditions does each corruption stand in for, and which doesn't it capture (e.g., flooding)?

---

### Task 4: `scripts/train.py`, benchmark, and smoke test (Yasir)

**Concept:** PPO is policy-gradient, which the course didn't cover, so learn it through what it did:
- the critic is value-function approximation (L21-22)
- the advantage uses GAE(λ), which is TD(λ) from L19-20
- the update is gradient ascent on a clipped objective (hill-climbing lecture)

Checkpoint and resume protect runs against DataHub job limits. The benchmark answers the TA's question about CPU vs. GPU.

**Interfaces:**
- Consumes `make_env(split, train_noise=...)` from Task 2.
- Produces `train(condition: str, seed: int, total_steps: int, lr: float, out_dir: str, n_envs: int = 8, device: str = "cpu") -> str`, which returns the final model path.
  - `condition` is one of `"F-C"`, `"F-N"`, `"V-C"`, `"V-N"` (F means `train_fixed`, V means `train_varied`, N means `train_noise=True`).
  - It saves `out_dir/ckpt_<steps>.zip` every 250k steps, `out_dir/final.zip`, `out_dir/config.json` (every setting plus the git commit), and a monitor CSV of episode rewards.
  - If checkpoints exist, it resumes from the latest one with `reset_num_timesteps=False`.
- CLI: `python scripts/train.py --condition V-C --seed 0 --steps 3000000 --lr 3e-4 --out runs/V-C_s0`

- [ ] **Write failing tests** in `tests/test_train.py`, using tiny budgets:

```python
def test_train_writes_final_and_config(tmp_path):
    p = train("F-C", 0, 4096, 3e-4, str(tmp_path), n_envs=2)
    assert os.path.exists(p) and os.path.exists(tmp_path / "config.json")

def test_resume_reaches_exact_budget(tmp_path):
    train("F-C", 0, 4096, 3e-4, str(tmp_path), n_envs=2)        # pretend it was interrupted
    p = train("F-C", 0, 8192, 3e-4, str(tmp_path), n_envs=2)     # resume
    assert PPO.load(p).num_timesteps == 8192
```

(For the test, set the checkpoint frequency so a 4096-step run saves one checkpoint. Make it a parameter.)

- [ ] Run and confirm the tests fail. Implement. Run and confirm they pass. Commit.
- [ ] **Benchmark on DataHub:** run 100k steps each with `device="cpu"` and `device="cuda"`. Record steps/s for both in `results/budget.md`. Use the spec's budget table to pick the per-run steps and seed count. Write the decision and the date.
- [ ] **Smoke test:** run V-C for 50k steps. In a *fresh* Python process, load `final.zip` and run 3 episodes without errors.
- [ ] Write `jobs/train_job.sh`, which takes condition, seed, and steps as arguments. Commit.

**Questions:**
1. What is λ in GAE, and what do λ=0 and λ=1 reduce to? (L19-20)
2. Why is PPO "on-policy," and why does that rule out DQN-style replay? (Monte Carlo lecture)
3. Why might the GPU *not* be faster here?

---

### Task 5: `scripts/eval.py`: the evaluator (Muhammad)

**Concept:** evaluation must be deterministic and paired. Every policy sees the same scenarios with the same noise, so differences come from the policy and not from luck. SB3's auto-reset breaks this (review focus #1), so use a manual loop with `env.reset(seed=s)`.

**Interfaces:**
- Consumes `make_env(split, noise_level)`. The wrapper reseeds its RNG on `reset(seed)`.
- Produces `evaluate(model_path: str | None, split: str, noise_level: str, run_id: str, policy: str = "ppo") -> pandas.DataFrame`, with one row per scenario.
  - Columns: `run_id, condition, train_seed, scenario_seed, noise_level, steps, arrived, crash_vehicle, crash_object, collided, out_of_road, timeout, route_completion, episode_return`.
  - `collided = crash_vehicle or crash_object`, counted if it happened at any step.
  - Use `model.predict(obs, deterministic=True)`.
  - `policy="idm"` runs MetaDrive's built-in IDM or expert policy as the floor. If it isn't compatible, use constant throttle and record that.
- CLI: writes `results/episodes/<run_id>_<split>_<level>.csv`.

- [ ] **Write failing tests** in `tests/test_eval.py`, using the Task 4 smoke model:

```python
def test_one_row_per_scenario():
    df = evaluate(SMOKE, "val", "L0", "smoke")
    assert len(df) == 20 and set(df.scenario_seed) == set(range(500, 520))

def test_reproducible():
    a = evaluate(SMOKE, "val", "L2", "smoke"); b = evaluate(SMOKE, "val", "L2", "smoke")
    pd.testing.assert_frame_equal(a, b)

def test_flags_are_bool_and_progress_in_range():
    df = evaluate(SMOKE, "val", "L0", "smoke")
    assert df[["arrived", "collided", "out_of_road", "timeout"]].dtypes.eq(bool).all()
    assert df.route_completion.between(0, 1).all()
```

- [ ] Run and confirm they fail. Implement. Run and confirm they pass. Commit.

**Questions:**
1. Why deterministic actions at evaluation but stochastic ones in training? (Bandits: exploration vs. exploitation)
2. Why are the per-scenario rows *paired* across policies, and how does that help the statistics?

---

### Task 6: `src/analysis.py`: metrics and the decision rule (Muhammad)

**Concept:** this is the TA's "how will you accept or reject your hypothesis?" A paired bootstrap resamples *scenarios*. Seeds are averaged within each scenario first, so 3 seeds × 50 scenarios is never counted as 150 independent samples.

**Interfaces, produced:**
- `summarize(df) -> pandas.DataFrame`, one row per `(condition, noise_level)`, with columns `safe_completion, collision_rate, departure_rate, route_progress, mean_return` (rates in %) plus `per_seed_sd` for safe completion.
  - `safe = arrived & ~collided & ~out_of_road`.
- `paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]` returns the mean of (a−b) and the 95% CI. `a` and `b` are per-scenario values aligned by scenario.
- `robustness_drop(df, condition, level) -> np.ndarray` gives the per-scenario safe completion at L0 minus at `level`, after averaging seeds.

- [ ] **Write failing tests** in `tests/test_analysis.py`:

```python
def test_safe_requires_no_crash_no_departure():
    df = pd.DataFrame(dict(condition="X", noise_level="L0", train_seed=0, scenario_seed=[0,1,2],
        arrived=[True, True, True], collided=[False, True, False], out_of_road=[False, False, True],
        route_completion=1.0, episode_return=0.0))
    assert summarize(df).safe_completion.iloc[0] == pytest.approx(100/3)

def test_bootstrap_zero_difference():
    a = np.random.default_rng(1).random(50)
    m, lo, hi = paired_bootstrap(a, a.copy())
    assert m == 0 and lo <= 0 <= hi

def test_bootstrap_detects_clear_difference():
    b = np.zeros(50); a = np.full(50, 0.3)
    m, lo, hi = paired_bootstrap(a, b)
    assert m == pytest.approx(0.3) and lo > 0
```

- [ ] Run and confirm they fail. Implement. Run and confirm they pass. Commit.

**Questions:**
1. Why resample scenarios and not episodes?
2. Write H1 and H2 as statements about the CI.
3. What does a CI that includes 0 let you conclude, and what doesn't it?

---

### Task 7: Learning-rate sweep (Yasir; Muhammad evaluates)

**Concept:** this is the project's model-selection component. Selecting on *validation* keeps the test set clean. The learning rate is the gradient step size (hill-climbing lecture).

- [ ] `scripts/sweep.py`: for each lr in {1e-4, 3e-4, 1e-3}, call `train("V-C", 0, 500_000, lr, f"runs/sweep_lr{lr}")`, then `evaluate(..., "val", "L0", ...)`. Run the three as separate DataHub jobs if you can.
- [ ] Write `results/lr_sweep.csv` with lr, val safe completion, and val collision rate. Pick the highest safe completion, breaking ties by lower collision rate.
- [ ] Record the chosen learning rate in `results/budget.md`. **Freeze it.** Plot validation learning curves for the report.

**Questions:**
1. What would picking the learning rate on the test split do to your conclusions?
2. Why is it fine to sweep on V-C only?

---

### Task 8: Final training runs (Yasir runs the jobs; Muhammad keeps the registry; Zahir can run Mac fallback jobs)

**Concept:** 4 conditions × 3 seeds (2 at minimum) at the budget from Task 4. The registry is your audit trail. Every run gets reported, including the ones that look bad.

- [ ] Launch all 12 jobs with the frozen learning rate and budget.
- [ ] `results/run_registry.csv`, maintained by Muhammad: one row per run with `run_id, condition, seed, lr, steps_target, steps_done, commit, job_id, machine, status, path`.
- [ ] Check jobs twice a day. Resume interrupted runs (Task 4 handles the step count).
- [ ] **Exit gate:** every run reaches `steps_target`, or the team records a reduction to 2 seeds *before* Task 9.

**Questions:**
1. Why not rerun a seed that "didn't learn"?
2. What has to be identical across the 12 runs?

---

### Task 9: Test evaluation and figures (Muhammad; everyone reviews)

**Concept:** this is the one and only use of the test split, so everything gets frozen before you start.

- [ ] Run `evaluate` for 12 runs × {L0, L1, L2, L3} on `"test"`, plus IDM at the 4 levels. Save the episode CSVs.
- [ ] Compute `summarize` and save `results/summary.csv`.
- [ ] Decision tests (spec §7):
  - H1: `paired_bootstrap(V-C at L0, F-C at L0)`
  - H2: `paired_bootstrap(drop V-C at L2, drop V-N at L2)`, and the same for F
  - RQ3: the interaction of the drops

  Save `results/hypothesis_tests.csv`.
- [ ] Figures in `results/figures/`:
  - learning curves by condition (mean ± SD)
  - 2×2 safe-completion bars at L0
  - safe completion vs. noise level, one line per condition plus IDM
  - collision and departure breakdown
- [ ] Pick 3–5 failure episodes, chosen by category rather than by how good they look, and note their scenario seeds for Task 10.

**Questions:**
1. Did H1 replicate MetaDrive's Fig. 8 trend?
2. Read the noise curve at L3: does training noise generalize to an unseen severity?

---

### Task 10: Demo video (Zahir, on the Mac)

**Concept:** video illustrates results but isn't evidence. Use top-down 2D rendering, because 3D has open Apple Silicon bugs.

- [ ] `scripts/record.py --model <path> --scenario <seed> --noise <level> --out demos/<name>.mp4`: render with `env.render(mode="topdown")` and save the frames with imageio.
- [ ] Record V-C vs. V-N on the same test scenario at L0 and at L2, plus 2 failure examples from Task 9.
- [ ] Commit short clips, or links if they're too large.

---

### Task 11: Report and proposal update (everyone)

**Concept:** the final notebook must follow the template sections exactly. Spec §6 has a section-to-content map and a course-concept table.

- [ ] Update the proposal sections (change list in the conversation and spec): title, abstract, Background, RQ1–3, Data, Solution, Metrics, a dated Week 1/2 timeline, and the repo link.
- [ ] Final notebook: copy the template and fill the sections in order. Results cells load the `results/` CSVs and figures only.

  | Section | Writer |
  |---|---|
  | Abstract, Background, Problem Statement | Zahir |
  | Data, Proposed Solution (including the PPO-in-course-terms paragraph) | Yasir |
  | Evaluation Metrics, Results | Muhammad |
  | Discussion | All |

- [ ] README: setup, the reproduction commands from Tasks 4, 5, 7 and 9, and where results live. Delete `Proposal_Project_YourGroupNameHere.ipynb`. Update the dates in ROADMAP.md.
- [ ] Final check that everyone has reviewed it, then submit by Dec 9, 11:59 p.m., and save the confirmation.
