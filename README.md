# Learning to Drive Under Sensor Noise

**COGS 188 final project · Zahir Ali, Yasir Rizvi, Muhammad Omer · Due Wed Dec 9, 2026, 11:59 p.m.**

We train PPO driving agents in the [MetaDrive](https://github.com/metadriverse/metadrive) simulator. The experiment asks two things:
1. Does training on more varied maps help the agent drive on maps it has never seen?
2. Does that still hold when the car's LiDAR is degraded by noise, dropped beams, or reduced range (standing in for rain, fog, or dirty sensors)? And does training with noise fix it?

| | Clean training | Noisy-LiDAR training |
|---|---|---|
| **5 training maps** | F-C | F-N |
| **50 training maps** | V-C | V-N |

Every policy is tested on 50 held-out maps at four noise levels (L0 = clean through L3 = severe). RQ1 replicates MetaDrive's map-diversity result. RQ2 and RQ3 (robustness to sensor noise, and how it interacts with map diversity) are new.

## Start here (teammates)

1. Read [`docs/design.md`](docs/design.md) for **what** we're doing and why. §6–7 cover the experiment and the metrics.
2. Open [`docs/build-plan.md`](docs/build-plan.md) for **how** we build it. Find the tasks with your name. Each has the concept, the exact files and function names, tests, and questions to check your understanding.
3. Check [`ROADMAP.md`](ROADMAP.md) for **status**: who's on what, what's blocked, and decisions made.
4. The report is in [`FinalProject_YourGroupNameHere.ipynb`](FinalProject_YourGroupNameHere.ipynb). Each section lists its owner and what goes in it.

## Setup

MetaDrive's pip release needs **Python 3.11**; 3.12 will fail.

```bash
conda create -n cogs188-drive python=3.11 -y
conda activate cogs188-drive
pip install -r requirements.txt
python -m ipykernel install --user --name cogs188-drive   # for notebooks
```

Check that it works. The last line should print `(259,)`:

```bash
python -c "from metadrive.envs import MetaDriveEnv; e=MetaDriveEnv(dict(use_render=False)); o,_=e.reset(); print(o.shape); e.close()"
```

That check runs headless, so no window opens. Training always runs headless. To watch the simulator and drive it yourself with W/A/S/D, run from a terminal (not Jupyter):

```bash
python -c "from metadrive.envs import MetaDriveEnv; e=MetaDriveEnv(dict(use_render=True, manual_control=True, accident_prob=0.8)); e.reset(); [e.step([0,0]) for _ in range(3000)]; e.close()"
```

**On DataHub (GPU pod):** use the same steps. `torch` in `requirements.txt` was pinned on a Mac. If the CUDA build differs, install DataHub's CUDA build of torch first, then the rest.

## Repository layout

```
docs/design.md         experiment design (source of truth for decisions)
docs/build-plan.md     task-by-task build plan with owners and tests
src/                   importable code: envs.py, noise_wrapper.py, analysis.py
scripts/               entry points: train.py, eval.py, sweep.py, record.py
jobs/                  DataHub job scripts
tests/                 pytest tests (run: pytest)
notebooks/             personal exploration notebooks (prefix with your name)
results/               small outputs that ARE committed: CSVs, figures, budget.md
demos/                 demo clips (videos are gitignored; commit links or short clips)
COGS188_Proposal.ipynb             submitted proposal (being updated per TA feedback)
FinalProject_YourGroupNameHere.ipynb   final report (follows the course template exactly)
```

Model checkpoints (`runs/`, `*.zip`) are **gitignored** because they're too large for git. Keep them on DataHub, and record each run's path in `results/run_registry.csv`.

## How we work

- **One branch per task:** `git checkout -b task3-noise-wrapper`. Open a PR into `main`, and another teammate reviews it before it merges. Keep PRs small.
- **Tests first:** each task in the build plan lists its tests. `pytest` must pass before you merge.
- **Reusable code goes in `src/` and `scripts/`, not notebooks.** Notebooks import from `src/`. The final report notebook never trains anything; it only loads files from `results/`.
- **No magic numbers:** env settings, splits and noise levels live in one place (`src/envs.py`, `src/noise_wrapper.py`) and match `docs/design.md`. Changing them means updating the design doc and the ROADMAP decisions log.
- **Never touch the test split** (seeds 0–49) until Task 9. Model selection uses validation only.
- **Pull before you push:** run `git pull --rebase` first.
- **Blocked for more than 24h?** Say so in the group chat and note it in ROADMAP.md.

## Reproducing results

Exact commands go here as each script is finished (Tasks 4, 5, 7, 9).
