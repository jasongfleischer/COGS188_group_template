# Design: Map Diversity vs. Sensor Degradation in RL Driving (MetaDrive)

**Course:** COGS 188 final project · **Team:** Zahir Ali, Yasir Rizvi, Muhammad Omer
**Deadline:** Wednesday, December 9, 2026 · **Written:** November 29, 2026
**Repo:** https://github.com/zahiraIi/COGS188_Final_Project

## 1. Intent

The team wants to understand how autonomous vehicles learn to avoid obstacles and how that holds up under real-world problems. In 2026, weather and sensor problems were among the most visible AV failures: the NHTSA probe into Tesla FSD in reduced visibility (EA26002), Waymo's flood recall and service pauses, and Zoox's smoke recall. The project trains RL driving agents and measures two things: how map diversity helps them generalize, and whether that benefit holds up when the LiDAR is degraded.

The TA asked whether the MetaDrive paper had already tested this hypothesis. The answer: the paper (Li et al. 2022, Sec. 5.2, Fig. 8) tested map diversity (1–1000 training maps) but **not** sensor noise. RQ1 is therefore presented as a replication. RQ2 and the interaction between the two are the new contribution. Noise-augmented training on its own is already established in the literature (SA-MDP, Sensor Dropout, domain randomization), so the claim is "a controlled factorial study of an interaction that, to our knowledge, has not been tested," not a new phenomenon.

### TA feedback on the proposal (3.5/4) and where this design answers it

| Feedback | Answered by |
|---|---|
| Has the MetaDrive paper already tested this hypothesis? | §1 framing; Background cites MetaDrive Fig. 8 and positions RQ1 as a replication |
| Make metrics concrete: exact definitions, how they are tracked, and how the hypothesis is accepted or rejected | §7 metric table, per-episode logging, pre-registered bootstrap decision rules |
| Experiment parameters, and what changes if only a CPU is available | §6 conditions, splits, noise levels, PPO settings, throughput-based budget table |
| Timeline by week | §9 (copied into ROADMAP.md) |
| GitHub repo link | Under the title of the final notebook |
| Follow the final template sections exactly | §8 deliverable 3 |

## 2. Research questions and hypotheses

- **RQ1 (replication):** Does training on 50 procedurally generated maps beat training on 5 maps for safe completion on held-out maps?
  *H1:* V-C > F-C on clean test.
- **RQ2 (robustness):** Do policies trained on diverse maps lose performance when LiDAR is degraded, and does training with noise reduce that loss?
  *H2:* the drop from clean to noisy testing is smaller for noise-trained policies (V-N, F-N) than for clean-trained ones (V-C, F-C).
- **RQ3 (interaction, exploratory):** Do map diversity and noise training add up, or does one substitute for the other? This is reported descriptively, with no significance claim.

## 3. Goals, non-goals, anti-goals

**Goals:** a fair 2×2 comparison; reproducible code; held-out evaluation; at least 4 metrics; a learning-rate sweep for model selection; a final notebook that follows the course template exactly and answers every piece of TA feedback; a recorded demo.

**Non-goals:** camera or vision perception; real-vehicle deployment; modeling water or flood depth (that goes in Background and Future Work only, because flood failures are decision failures, not sensor noise); TD3 or SAC comparisons; adversarial scenario generation.

**Anti-goals (failure even if the code runs):** tuning on the test set; changing hypotheses after seeing results; choosing seeds or videos that look good; presenting 150 episodes as 150 independent runs; claiming real-world safety.

## 4. Constraints

- 10 days, 3 people, with exams and the holiday period.
- **Compute:**
  - **DataHub/DSMLP:** a GTX 1080 Ti is available. Training runs MetaDrive **headless** there (LiDAR only, `use_render=False`); no display is needed.
  - **M2 Pro Mac (16 GB):** rendering and the demo video, plus a second training machine.
  - Training speed is limited by the simulator, which runs on CPU cores. PPO with a 64×64 MLP runs as fast or faster on CPU (SB3 warns about this), so the GPU is optional. The setup step benchmarks `device="cpu"` vs `device="cuda"` and keeps the faster one.
  - **Fallback:** if MetaDrive won't install on DataHub, train on the Mac. Overnight runs at 8 envs; use the 2-seed row of the budget table if needed.
- MetaDrive's PyPI release (0.4.3) supports Python up to 3.11, so **use Python 3.11.**
- Only one MetaDrive instance can run per process, so use `SubprocVecEnv`.

## 5. Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| A. 3 conditions (Fixed, Varied, Varied+Noise) | Cheapest, but cannot separate the effect of noise training from the effect of map diversity | Rejected |
| **B. 2×2 factorial ({5, 50 maps} × {clean, noisy training})** | Adds one cheap condition; directly measures the interaction, which is the new claim | **Chosen by the team** |
| C. Switch to obstacle or behavior transfer, or emergency braking | Stronger safety story, but needs custom NPC code; higher risk in 10 days | Rejected |
| D. Switch simulator (CARLA, highway-env, GPUDrive) | CARLA and GPUDrive need GPUs; highway-env has little map diversity | Rejected; highway-env is the emergency fallback only |

## 6. Experiment design

### Environment (fixed for all conditions)
- `MetaDriveEnv` with defaults, except: `traffic_density=0.1`, `accident_prob=0.8` (cones and warning triangles on most blocks, which keeps obstacle avoidance central; *our call, confirm in the pilot that it can still be solved*), `horizon=1000`, `use_render=False`.
- Observation: the default `LidarStateObservation`, a (259,) vector in [0,1] with 240 LiDAR beams at 50 m. Action: Box(−1,1,(2,)) for steering and throttle/brake.
- Reward and termination: MetaDrive defaults. Record the effective config to a JSON file on every run.

### Scenario splits (disjoint seed ranges)
| Split | `start_seed` | `num_scenarios` |
|---|---|---|
| Train, fixed (F) | 1000 | 5 |
| Train, varied (V) | 1000 | 50 (contains F's 5) |
| Validation | 500 | 20 |
| Test | 0 | 50 |

The test split is used only once, for final evaluation.

### Sensor noise (custom Gymnasium wrapper, LiDAR dimensions only)
Three corruption types, applied together at a severity level:

| Level | Gaussian σ | Beam dropout p | Range clip |
|---|---|---|---|
| L0 (clean) | 0 | 0 | none |
| L1 | 0.05 | 0.10 | 0.8 |
| L2 | 0.10 | 0.25 | 0.6 |
| L3 (held out from training) | 0.20 | 0.50 | 0.4 |

- **Dropped beams are set to 1.0** ("no return"), not 0.0. MetaDrive's built-in `dropout_prob` sets them to 0.0, which reads as an obstacle touching the car; the report explains why this matters.
- **Order of operations (our call):**
  1. Add Gaussian noise **only to beams that hit something** (original value < 1.0), then clip to [0,1].
  2. Range clip: set values above c to 1.0.
  3. Dropout: set dropped beams to 1.0.

  With this order, a "no return" reading is always exactly 1.0. A real LiDAR beam that hits nothing doesn't produce a noisy distance. Fix the order and unit-test it before any noisy-training run, because changing it later invalidates those runs.
- **Noisy training (N):** at each reset, sample a level uniformly from {L0, L1, L2}. **Clean training (C):** always L0.
- **Testing:** every policy is run at all four levels. L3 checks generalization to a severity never seen in training.
- First implementation task: confirm the index range of the 240 LiDAR dimensions inside the 259-dim vector.

### Conditions
F-C, F-N, V-C, V-N. **3 seeds each (12 runs), with 2 as the floor.** All use the same PPO settings, network, and step budget.

### Model selection (validation only)
- PPO learning rate in {1e-4, 3e-4, 1e-3}. Each run is V-C, 1 seed, 500k steps, scored on the validation split at L0.
- Select by validation safe-completion rate, breaking ties by lower collision rate. The selected rate is frozen for all 12 runs.
- Other PPO hyperparameters: SB3 defaults (MLP 64×64, `n_steps=2048`, `batch_size=64`, γ=0.99), recorded.
- **Checkpoint rule:** use the final checkpoint, with no selection, to avoid any risk of leaking test information.

### Training budget (answers the TA's CPU question)
Benchmark steps/s on DSMLP with 8 subprocess envs before setting the budget.

| Measured throughput | Per-run budget | Seeds |
|---|---|---|
| ≥ 800 steps/s | 3M steps | 3 |
| 400–800 steps/s | 2M steps | 3 |
| < 400 steps/s | 1M steps | 2 |

The decision is recorded before the final runs start. Estimate: 12 runs × 3M steps at about 1k steps/s comes to about 10 CPU-hours, which can run as parallel jobs.

**DSMLP limits are unknown so far.** During setup, find out CPUs per pod, how many pods can run at once, and the maximum job length. Either way, build checkpoint-and-resume into training from day one (our call): save the model every ~250k steps and resume to the same step count. That way a job time limit or preemption costs minutes, not a run. If only one or two pods can run at once, use the 2-seed row of the budget table.

### Reference floor
MetaDrive's built-in IDM/expert policy runs on the same test split at every noise level, if it works with the chosen MetaDrive version. Otherwise use a constant-action policy.

## 7. Evaluation

For each of the 12 policies × 4 noise levels × 50 test scenarios, with deterministic actions and a fixed noise RNG seed per scenario so all policies see identical corruption, log one row per episode: run ID, condition, training seed, scenario seed, noise level, steps, arrived, collided, out_of_road, timeout, route progress, return.

| Metric | Definition (E = episodes) |
|---|---|
| Safe completion rate | 100·S/E, S = arrived before timeout with no collision and no road departure |
| Collision rate | 100·C/E, episodes with ≥1 collision with a vehicle or object |
| Road-departure rate | 100·D/E |
| Mean route progress | (1/E)·Σ fraction of route completed |
| Robustness drop | safe completion at L0 − safe completion at Lk |
| Mean return (secondary) | (1/E)·Σ episode return |

**Pre-registered decision rules:** use a paired bootstrap over the 50 test scenarios with 10,000 resamples, averaging seeds within each scenario.
- **H1 supported** if V-C − F-C safe completion at L0 is > 0 and its 95% CI excludes 0.
- **H2 supported** if robustness drop at L2 for V-C minus the drop for V-N is > 0 and its 95% CI excludes 0. The same test is reported for F-C vs. F-N.
- **RQ3:** report (drop F-C − drop F-N) − (drop V-C − drop V-N) with its CI, framed descriptively.
- Also report the per-seed mean ± SD, and state that 3 seeds limits any claims about variation between training runs.

**Figures:** learning curves (training reward vs. steps, per condition, mean ± SD across seeds); a 2×2 bar chart at L0; safe completion vs. noise level (L0–L3), one line per condition; collision and departure breakdowns; 3–5 example failures with a short taxonomy.

## 8. Deliverables

1. Code: `src/envs.py` (config and splits), `src/noise_wrapper.py`, `scripts/train.py`, `scripts/eval.py`, `scripts/sweep.py`, `scripts/analyze.py` (metrics, bootstrap, plots), `scripts/record.py`, DSMLP job scripts, and a pinned `requirements.txt`.
2. Results: `results/episodes/*.csv`, `results/summary.csv`, `results/figures/`, and a run registry (config, seed, commit, steps, status).
3. A final notebook built from `FinalProject_YourGroupNameHere.ipynb`, with the sections in template order and the repo link under the title. Results and Discussion load the saved CSVs; no training happens inside the notebook.
4. A demo video: top-down 2D render of V-C vs. V-N at L0 and L2 on the same scenario.
5. A README covering setup, reproduction commands, and where results are stored.
6. Cleanup: remove the unused `Proposal_Project_YourGroupNameHere.ipynb` template copy and update `ROADMAP.md` to the Dec 9 schedule.

### Course concept connections (state these explicitly in Background and Discussion)
Source: lecture slides in `~/COGS 188/lecture slides`. **The course does not cover policy-gradient methods, actor-critic, or PPO.** The lectures end at neural-network value approximation (L21-22), and A4 used DQN. The NN slide on action function approximation even calls continuous-action control "ongoing research with as yet no clear resolution." The report must therefore explain PPO in course terms (one paragraph in Proposed Solution) and frame it as the step beyond the course that continuous steering and throttle require.

| Lecture | Connection |
|---|---|
| Agents and AI (PEAS, environment properties) | PEAS description of the driving agent. The noise wrapper corrupts the **S** (Sensors). The task is partially observable, stochastic, sequential, dynamic, and continuous. |
| MDP | State, action, and reward formulation; terminal states. LiDAR noise breaks the Markov property of observations (it becomes a POMDP). This ties to the slide point "MDP can work even in non-Markov problems." |
| Bandits | Exploration vs. exploitation: PPO samples from a stochastic Gaussian policy during training, and evaluation uses deterministic actions. |
| Monte Carlo methods | On-policy vs. off-policy (PPO is on-policy); sampled returns from rollouts. |
| TD(0) (L17-18) | PPO's critic learns V(s) by bootstrapping, and the TD error δ is the building block of the advantage. |
| TD(λ) and eligibility traces (L19-20) | **GAE(λ) is the λ-return applied to advantages.** SB3's `gae_lambda=0.95` is the course's λ. This is the strongest single link. |
| Neural networks / VFA (L21-22), A4 DQN | The critic is value-function approximation with an MLP, trained with minibatch gradient descent. DQN (A4) needs discrete actions, which is why we use PPO. |
| Hill-climbing and gradient descent | PPO does gradient ascent on a clipped surrogate objective. The learning rate is the step size, and the sweep is the model-selection component. |

Generalization (5 vs 50 maps, held-out test maps) connects to the "allow generalization" theme of the function-approximation lecture.

### Rubric argument for "reasonably complex action space"
The action space is 2 continuous dimensions, the same count the rubric calls simple. The report must argue complexity from the task instead:
- 3D vehicle physics (Bullet)
- procedurally generated multi-block road networks
- moving traffic plus static obstacles
- a 259-dim LiDAR state
- 1000-step horizons
- generalization to unseen maps

This is the rubric's "complex 3-D mountain car with realistic dynamics" case, not the simplified 2D one.

### Where each piece goes in the final template
| Template section | Content |
|---|---|
| Title, repo link, names | Title; link to github.com/zahiraIi/COGS188_Final_Project; 3 members |
| Abstract (<200 words) | Problem, data source, 2×2 method, headline numbers with metric names |
| Background (≥5 inline citations) | Industry motivation (NHTSA EA26002, Waymo flood recall); MetaDrive Fig. 8 (the TA's question); robust RL (SA-MDP, Sensor Dropout, domain randomization); LiDAR weather (Robo3D or fog simulation); GIGAFLOW |
| Problem Statement | MDP formulation, RQ1–RQ3, why it is quantifiable, measurable, and replicable |
| Data | Simulator-generated transitions; 259-dim observation breakdown; splits by seed; total transitions logged |
| Proposed Solution | PPO, the noise wrapper and its order of operations, the 2×2 design, benchmarks (F-C baseline and IDM floor), CPU budget table |
| Evaluation Metrics | §7 table, decision rules |
| Results | (1) environment and throughput check; (2) LR sweep and validation curve; (3) learning curves; (4) RQ1 at L0; (5) RQ2 noise curves and RQ3 interaction; (6) failure examples |
| Discussion | Interpreting the results; Limitations (3 seeds, simulated noise ≠ real weather, MetaDrive maps); Future work (flood and decision failures, real-data ScenarioNet, camera input); Ethics & Privacy; Conclusion |
| Footnotes | All references with links |

## 9. Schedule

**Week 1 (Nov 29–Dec 5):** setup, sweep, training. **Week 2 (Dec 6–9):** evaluation, write-up, submit.

| Dates | Work | Exit gate |
|---|---|---|
| Nov 29–30 | Install, smoke test (50k steps), confirm LiDAR indices, noise wrapper with unit test, benchmark throughput on DSMLP and the Mac | Checkpoint reloads in a fresh process; budget picked from the table |
| Dec 1–2 | LR sweep; build the evaluator and analysis scripts; start drafting Background and Methods | LR frozen; evaluator tested on the smoke-test model |
| Dec 3–5 | 12 final training runs (parallel jobs) | All runs done, or a documented reduction to 2 seeds |
| Dec 6 | Full evaluation on the test split; analysis and figures | Results table locked |
| Dec 7–8 | Write Results and Discussion; record the demo; README | Full draft reviewed by all 3 |
| Dec 9 | Final checks, submit | Submission confirmation saved |

## 10. Roles (from the proposal; the team confirms)

- **Zahir:** environment config, splits, noise wrapper, demo recording.
- **Yasir:** PPO training, LR sweep, DSMLP jobs.
- **Muhammad:** evaluator, bootstrap analysis, figures, run registry.
- **All:** report sections; everyone reviews Methods and Results.

## 11. Risks

| Risk | Response |
|---|---|
| Policies don't learn with `accident_prob=0.8` | Lower it to 0.3 during the pilot and record the change before final runs |
| Low throughput or DSMLP queue delays | Use the budget table; drop to 2 seeds before weakening anything else |
| Mac rendering bugs | Use the top-down 2D renderer; fall back to a DSMLP-rendered video |
| SB3 auto-reset makes scenario order non-reproducible | Evaluate with a manual loop that calls `env.reset(seed=s)` for each test seed |
| Null results | Report them as they are; the hypotheses don't change |

## 12. Left to the builder

Internal code structure, logging library (CSV, plus TensorBoard if useful), plotting style, the exact DSMLP job script format, and how runs are spread across jobs.
