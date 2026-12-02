"""Summarise the Week 9 held-out evaluation and the long training runs from the saved CSVs (no simulation).

    python scripts/analyze_week9_eval.py [--eval results/week9_eval_gamma_low] [--train results/week9_dqn_long_gamma_low]

Writes small tables to results/summary/ (committed). Paired differences are Monitored - Blind per evaluation seed.
The DQN rows pool the five checkpoints within each evaluation seed (30 seed-level differences, not 150 observations);
the "two-level" interval also resamples the checkpoints. Bootstrap: percentile, 10,000 resamples, seed 0.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--eval", default="results/week9_eval_gamma_low")
p.add_argument("--train", default="results/week9_dqn_long_gamma_low")
p.add_argument("--tag", default="week9_gamma_low")
args = p.parse_args()
out = Path("results/summary")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
B = 10_000

df = pd.read_csv(Path(args.eval) / "episodes.csv")
df["teammate_deliveries"] = df["honest_deliveries"] - df["learner_deliveries"]  # honest_deliveries includes the learner
dq = sorted(p for p in df["policy"].unique() if p.startswith("dqn_seed"))
seeds = sorted(df["eval_seed"].unique())


def wide(scenario, col):
    return df[df.scenario == scenario].pivot(index="eval_seed", columns="policy", values=col)


def ci(x):
    x = np.asarray(x, float)
    m = x[rng.integers(len(x), size=(B, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


# 1. paired Monitored - Blind
rows = []
for col in ("learner_deliveries", "teammate_deliveries", "honest_deliveries"):
    blind, mon = wide("blind", col), wide("monitored", col)
    diff = mon - blind
    groups = {"astar": diff["astar"], "dqn_pooled": diff[dq].mean(1), **{c: diff[c] for c in dq}}
    for name, d in groups.items():
        lo, hi = ci(d)
        pooled = name == "dqn_pooled"
        row = {"metric": col, "policy": name, "blind": blind[dq].mean(1).mean() if pooled else blind[name].mean(),
               "monitored": mon[dq].mean(1).mean() if pooled else mon[name].mean(),
               "diff": d.mean(), "ci_lo": lo, "ci_hi": hi, "better": int((d > 0).sum()), "equal": int((d == 0).sum()),
               "worse": int((d < 0).sum()), "n_seeds": len(d)}
        if pooled:
            arr = diff[dq].to_numpy()
            two = [arr[np.ix_(rng.integers(len(seeds), size=len(seeds)), rng.integers(len(dq), size=len(dq)))].mean()
                   for _ in range(B)]
            row["two_level_ci_lo"], row["two_level_ci_hi"] = np.percentile(two, [2.5, 97.5])
        rows.append(row)
paired = pd.DataFrame(rows)
paired.round(3).to_csv(out / f"{args.tag}_paired.csv", index=False)

# 2. levels per scenario and policy (fleet totals are not comparable across scenarios: 4 honest robots without a saboteur, 3 with one)
lv = df.groupby(["scenario", "policy"])[["learner_deliveries", "teammate_deliveries", "honest_deliveries"]].mean()
lv["honest_robots"] = np.where(lv.index.get_level_values(0) == "no_saboteur", 4, 3)
lv["honest_per_robot"] = lv["honest_deliveries"] / lv["honest_robots"]
lv.round(3).reset_index().to_csv(out / f"{args.tag}_levels.csv", index=False)

# 3. detection and false flags (monitored scenario)
m = df[df.scenario == "monitored"]
tau = None
meta = Path(args.eval) / "meta.json"
if meta.is_file():
    import json
    tau = json.load(open(meta))["monitor"]["tau"]
det = m.groupby("policy").agg(
    episodes=("eval_seed", "size"), saboteur_flagged=("saboteur_flagged", "sum"),
    flag_step_mean=("saboteur_flag_step", "mean"), flag_step_median=("saboteur_flag_step", "median"),
    flag_step_max=("saboteur_flag_step", "max"), learner_flagged=("learner_flagged", "sum"),
    teammate_flags=("astar_flagged", "sum"), learner_max_score_mean=("learner_max_score", "mean"),
    teammate_max_score_mean=("astar_max_score", "mean"), saboteur_max_score_min=("saboteur_max_score", "min"))
if tau is not None:
    det["episodes_learner_window_above_tau"] = m.assign(x=m.learner_max_score > tau).groupby("policy").x.sum()
    det["episodes_teammate_window_above_tau"] = m.assign(x=m.astar_max_score > tau).groupby("policy").x.sum()
det.round(3).reset_index().to_csv(out / f"{args.tag}_detection.csv", index=False)

# 4. training summary per seed
tr = []
for f in sorted(Path(args.train).glob("curves_seed_*.csv")):
    c = pd.read_csv(f)
    ev = c.dropna(subset=["eval_learner_deliveries"])["eval_learner_deliveries"]
    tr.append({"seed": int(c["seed"].iloc[0]), "steps": int(c["step"].iloc[-1]), "seconds": round(c["seconds"].iloc[-1]),
               "train_last100_learner_deliveries": c["learner_deliveries"].tail(100).mean(),
               "val_eval_final": ev.iloc[-1], "val_eval_last10_mean": ev.tail(10).mean(), "val_eval_last10_sd": ev.tail(10).std(),
               "val_eval_best": ev.max()})
pd.DataFrame(tr).round(3).to_csv(out / f"{args.tag}_training.csv", index=False)

# 5. learning curves (validation seeds 9100-9104, eps 0.05)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for f in sorted(Path(args.train).glob("curves_seed_*.csv")):
        c = pd.read_csv(f).dropna(subset=["eval_learner_deliveries"])
        ax.plot(c["step"] / 1e6, c["eval_learner_deliveries"].rolling(5, min_periods=1).mean(), lw=1.2,
                label=f"seed {int(c['seed'].iloc[0])}")
    ax.set_xlabel("training steps (millions)")
    ax.set_ylabel("learner deliveries (validation, 5-eval moving mean)")
    ax.set_title("gamma_low, 1M steps x 5 seeds (validation seeds 9100-9104)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    Path("docs/media").mkdir(parents=True, exist_ok=True)
    fig.savefig(f"docs/media/{args.tag}_curves.png", dpi=130)
except ImportError:
    print("matplotlib not available: learning-curve figure skipped")
print(paired.round(2).to_string(index=False))
