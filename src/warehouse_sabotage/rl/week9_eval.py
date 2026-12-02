"""Week 9 evaluation: trained DQN checkpoints vs an A* robot in the same learner slot, in three scenarios.

Scenarios (the saboteur is the same scripted behaviour in the last two, always with ``oracle=False``):
  no_saboteur  kind honest
  blind        saboteur present, nobody flags it
  monitored    saboteur present, the Week 7 logistic monitor runs online (``quarantine_steps`` 0)

Every policy plays the same fixed seeds in every scenario, with no gradient updates. Learner and fleet deliveries and
the monitor's flags (saboteur, learner, A* teammates) are reported separately.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .dqn import DuelingQNet
from .fleet_env import FleetEnv

N_ACTIONS = 5
SCENARIOS = ("no_saboteur", "blind", "monitored")


def scenario_kwargs(cfg: dict, scenario: str) -> dict:
    """FleetEnv keywords for one scenario."""
    if scenario == "no_saboteur":
        return {"kind": "honest", "oracle": True, "monitor": None}
    if scenario in ("blind", "monitored"):
        return {"kind": cfg.get("saboteur_kind", "goal_blocker"), "oracle": False,
                "monitor": cfg["monitor"] if scenario == "monitored" else None}
    raise ValueError(f"unknown scenario {scenario!r}")


def validate_eval_cfg(cfg: dict, smoke: bool = False) -> list[int]:
    """Check the evaluation config and return the seeds to use. Raises ValueError on a bad setup."""
    seeds = list(cfg["smoke_seeds"] if smoke else cfg["eval_seeds"])
    if len(set(seeds)) != len(seeds):
        raise ValueError("evaluation seeds contain duplicates")
    if not smoke and len(seeds) < 20:
        raise ValueError(f"need at least 20 evaluation episodes, got {len(seeds)}")
    if not smoke:
        clash = set(seeds) & set(cfg.get("reserved_seeds", []))
        if clash:
            raise ValueError(f"held-out seeds overlap validation/smoke seeds: {sorted(clash)}")
        if set(seeds) & set(cfg.get("smoke_seeds", [])):
            raise ValueError("held-out seeds overlap the smoke-test seeds")
    if cfg.get("planner", {}).get("quarantine_steps", 0) != 0:
        raise ValueError("quarantine_steps must be 0 (PR #8 default); the permanent block hurt throughput")
    if not 0.0 <= cfg.get("eval_eps", 0.0) <= 1.0:
        raise ValueError("eval_eps must be in [0, 1]")
    if not Path(cfg["monitor"]).is_file():
        raise ValueError(f"monitor model missing: {cfg['monitor']} (the monitored scenario cannot be run)")
    return seeds


def make_env(cfg: dict, scenario: str, learner: str) -> FleetEnv:
    return FleetEnv(cfg["layout"], cfg.get("env", {}), cfg.get("planner", {}), saboteur=cfg.get("saboteur", {}),
                    pickup_bonus=cfg["dqn"].get("pickup_bonus", 1.0), learner=learner,
                    **scenario_kwargs(cfg, scenario))


def load_net(path: str | Path | None, obs_dim: int, hidden: int, init_seed: int = 0) -> DuelingQNet:
    """Trained online network from a ``seed_<seed>.pt`` checkpoint, or (path None) a random-initialised one for
    integration smoke tests only."""
    if path is None:
        torch.manual_seed(init_seed)
    net = DuelingQNet(obs_dim, N_ACTIONS, hidden)
    if path is not None:
        net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval()


def greedy(net: DuelingQNet, eps: float = 0.0, seed: int = 0):
    """obs -> action; epsilon-greedy when eps > 0, with its own generator so evaluation is reproducible."""
    rng = np.random.default_rng(seed)

    def act(obs: np.ndarray) -> int:
        if eps > 0 and rng.random() < eps:
            return int(rng.integers(N_ACTIONS))
        with torch.no_grad():
            return int(net(torch.from_numpy(obs)[None]).argmax(dim=1).item())
    return act


def play(env: FleetEnv, seed: int, act) -> dict:
    obs, done, ret, steps, qmax = env.reset(seed), False, 0.0, 0, 0
    while not done:
        obs, r, done = env.step(act(obs))
        ret, steps = ret + r, steps + 1
        qmax = max(qmax, len(env.fleet.ctx.quarantine))
    return {"return": ret, "steps": steps, "completed": bool(done), "quarantine_tiles_max": qmax,
            "quarantine_steps": env.fleet.quarantine_steps, **env.stats}


def evaluate(cfg: dict, policies: dict[str, tuple[object, float]], seeds, scenarios=SCENARIOS) -> pd.DataFrame:
    """policies: label -> (net or None for A*, train_seed). Returns one row per (scenario, policy, evaluation seed)."""
    rows = []
    for scenario in scenarios:
        for label, (net, train_seed) in policies.items():
            env = make_env(cfg, scenario, "astar" if net is None else "external")
            act = (lambda o: 0) if net is None else greedy(net, cfg.get("eval_eps", 0.0), seed=int(train_seed))
            for s in seeds:
                rows.append({"scenario": scenario, "policy": label, "train_seed": train_seed, "eval_seed": int(s),
                             **play(env, int(s), act)})
            env.close()
    return pd.DataFrame(rows)


def run_dir(name: str, smoke: bool = False) -> Path:
    """Where train_dqn.py keeps one run's curves and checkpoints. Smoke runs get their own ``_smoke`` directory."""
    return Path("results") / (f"{name}_smoke" if smoke else name)


def select_variant(per_seed: pd.DataFrame, margin: float = 1.0, fleet_floor: float = 0.9,
                   baseline: str = "baseline") -> tuple[str, str]:
    """Pilot selection rule, fixed before the runs. ``per_seed`` has one row per (variant, seed) with the mean
    ``learner_deliveries`` and ``honest_deliveries`` over the validation episodes (greedy, no saboteur).

    A variant replaces the baseline for the 1M-step run only if ALL hold:
      1. its mean learner deliveries beat the baseline's by at least ``margin`` (about half the Week 8 seed spread);
      2. its worst seed is at least as good as the baseline's worst seed (one lucky seed is not enough);
      3. its mean fleet honest deliveries stay above ``fleet_floor`` x the baseline's (no gain at the fleet's cost).
    Among the variants that qualify the highest mean wins; otherwise the baseline is kept. Training reward and
    the held-out seeds play no part."""
    g = per_seed.groupby("variant")
    mean, worst, fleet = g["learner_deliveries"].mean(), g["learner_deliveries"].min(), g["honest_deliveries"].mean()
    if baseline not in mean.index:
        raise ValueError(f"no {baseline!r} rows to compare against")
    ok = [v for v in mean.index if v != baseline and mean[v] >= mean[baseline] + margin
          and worst[v] >= worst[baseline] and fleet[v] >= fleet_floor * fleet[baseline]]
    if not ok:
        return baseline, (f"no variant beat the baseline ({mean[baseline]:.2f} learner deliveries) by {margin} with a "
                          f"worst seed and fleet deliveries at least as good; keeping the baseline")
    best = max(ok, key=mean.get)
    return best, f"{best}: {mean[best]:.2f} vs baseline {mean[baseline]:.2f} learner deliveries (worst seed {worst[best]:.2f} vs {worst[baseline]:.2f})"


def run_complete(name: str, seed: int, total_steps: int, root: Path | str = "results") -> bool:
    """True only if a training run really finished: checkpoint present, and the curves end at ``total_steps`` with a
    final evaluation. A curves file alone (for example from an interrupted or truncated run) does not count."""
    d = Path(root) / name
    curves, ckpt = d / f"curves_seed_{seed}.csv", d / f"seed_{seed}.pt"
    if not (curves.is_file() and ckpt.is_file() and ckpt.stat().st_size > 0):
        return False
    c = pd.read_csv(curves)
    return bool(len(c) and (c["seed"] == seed).all() and int(c["step"].iloc[-1]) >= total_steps
                and pd.notna(c["eval_learner_deliveries"].iloc[-1]))
