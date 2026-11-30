# Roadmap and status

**Deadline: Wed Dec 9, 2026, 11:59 p.m. Pacific.** Design: [`docs/design.md`](docs/design.md). Task details: [`docs/build-plan.md`](docs/build-plan.md).

Update this file when you start a task, finish one, get blocked, or make a decision. It's the one place to check where things stand.

## Task board

| # | Task | Owner | Depends on | Target | Status |
|---|---|---|---|---|---|
| 0 | Environment setup (each machine; DataHub too) | All (Yasir: DataHub) | none | Nov 30 | Zahir's Mac done ✅ · Yasir ☐ · Muhammad ☐ · DataHub ☐ |
| 1 | Explore env: observation layout, LiDAR slice, info flags | Zahir | 0 | Nov 30 | ☐ |
| 2 | `src/envs.py`: config, splits, `make_env` | Zahir | 1 | Nov 30 | ☐ |
| 3 | `src/noise_wrapper.py`: LiDAR corruption | Zahir | 2 | Nov 30 | ☐ |
| 4 | `scripts/train.py`, checkpoint/resume, CPU vs GPU benchmark, smoke test | Yasir | 2 | Dec 1 | ☐ |
| 5 | `scripts/eval.py`: deterministic paired evaluator, IDM floor | Muhammad | 2 (smoke model from 4) | Dec 2 | ☐ |
| 6 | `src/analysis.py`: metrics, paired bootstrap | Muhammad | none (synthetic tests) | Dec 2 | ☐ |
| 7 | Learning-rate sweep on validation | Yasir (+ Muhammad evaluates) | 3, 4, 5 | Dec 2 | ☐ |
| 8 | 12 final training runs + run registry | Yasir runs · Muhammad registry · Zahir Mac fallback | 7 | Dec 5 | ☐ |
| 9 | Test evaluation, hypothesis tests, figures | Muhammad | 8 | Dec 6 | ☐ |
| 10 | Demo video (top-down, Mac) | Zahir | 9 | Dec 8 | ☐ |
| 11 | Proposal update, final report, README commands | All (sections below) | runs alongside | Dec 8 | ☐ |

**Can start now:** Task 1 (Zahir), Task 6 (Muhammad, uses synthetic data only), Task 0 on DataHub (Yasir). Yasir can also read up on PPO for Task 4. In course terms: the critic is neural-network value approximation (L21-22), the advantage uses GAE(λ), which is TD(λ) (L19-20), and the update is gradient ascent on a clipped objective.

## Report sections

| Section | Owner |
|---|---|
| Abstract, Background, Problem Statement | Zahir |
| Data, Proposed Solution (including PPO explained in course terms) | Yasir |
| Evaluation Metrics, Results | Muhammad |
| Discussion (interpretation, limitations, future work, ethics, conclusion) | All |

## Schedule

- **Week 1 (Nov 29 – Dec 5):** setup, environment and noise code, training/eval tooling, LR sweep, final training runs.
- **Week 2 (Dec 6 – Dec 9):** test evaluation, figures, writing, demo, submit.

Check-ins: twice a week (times TBD in the group chat). Each owner demos their piece so everyone understands the whole pipeline.

## Decisions log

| Date | Decision | Why |
|---|---|---|
| Nov 29 | Deadline is Dec 9 (not Dec 2) | Confirmed by the team |
| Nov 29 | 2×2 design: {5, 50 maps} × {clean, noisy LiDAR training} | The MetaDrive paper already tested map diversity but not sensor noise (TA question); this tests the interaction, which is new |
| Nov 29 | Noise order: Gaussian on hit beams only, then range clip, then dropout; dropped beams = 1.0 | 0.0 would read as an obstacle touching the car; "no return" must stay exactly 1.0 |
| Nov 29 | Training on DataHub headless (1080 Ti; CPU vs GPU decided by benchmark); demo on the Mac | Training speed is limited by the simulator, which runs on the CPU, not the GPU |
| Nov 29 | Python 3.11, `metadrive-simulator==0.4.3` | The pip release doesn't support 3.12 |
| TBD | Per-run step budget and seed count | From the Task 4 benchmark, using the table in design §6 |
| TBD | Learning rate | From the Task 7 sweep |

## Blockers

None yet.

## Open questions for course staff

- None currently. (Ask at office hours if the TA wants the proposal notebook resubmitted with the updates.)
