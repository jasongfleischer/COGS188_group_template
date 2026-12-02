"""Local search over the monitor's window length, threshold and persistence: hill climbing vs simulated annealing.

State = (window length, threshold quantile index, persistence index). For a window length the logistic model is fitted
once on the training seeds (cached, and the expensive part), and the threshold is a quantile of the validation scores,
so changing the threshold or persistence only replays validation windows. Objective, on the validation split only:

    J = detection_rate - fpr_penalty * max(0, robot-episode FPR - max_fpr) - ttd_weight * mean TTD

A feasible, fast, accurate monitor scores highest; a monitor over the FPR budget is penalised, not forbidden, so the
search landscape stays connected. Both searches get the same budget of objective calls. Because the space is small
(window lengths x 100 quantiles x persistence values), ``exhaustive`` scores every state and is the benchmark: it says how
close each local search gets and whether local search was needed at all. ``fits`` counts distinct window lengths a run
visited, the proxy for the expensive part (one model fit per length). The test split is read only by ``Landscape.report``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..eval.metrics import detection_metrics, monitor_report
from .ablation import candidate_taus
from .dataset import split_by_seed
from .features import FEATURES
from .logistic import fit_logistic
from .selection import Replay

State = tuple  # (window length, quantile index, persistence index)


@dataclass
class _Fit:
    model: object
    test: pd.DataFrame
    val_score: np.ndarray
    taus: np.ndarray
    replay: Replay


class Landscape:
    def __init__(self, windows_by_length: dict[int, pd.DataFrame], split_seed: int = 0, features=FEATURES,
                 max_fpr: float = 0.05, quantiles=None, persists=(1, 2, 3, 4, 6), ttd_weight: float = 0.001,
                 fpr_penalty: float = 20.0, seed: int = 0):
        self.frames, self.split_seed, self.features, self.seed = windows_by_length, split_seed, features, seed
        self.lengths = sorted(windows_by_length)
        self.quantiles = np.linspace(0.5, 0.9995, 100) if quantiles is None else np.asarray(quantiles, float)
        self.persists, self.max_fpr = tuple(persists), max_fpr
        self.ttd_weight, self.fpr_penalty = ttd_weight, fpr_penalty
        self._fits: dict[int, _Fit] = {}
        self._scores: dict[State, dict] = {}

    def fit(self, w: int) -> _Fit:
        if w not in self._fits:
            windows = self.frames[w]
            split = split_by_seed(windows, seed=self.split_seed)
            train, val, test = (windows[split == s] for s in ("train", "val", "test"))
            model = fit_logistic(train, features=self.features, seed=self.seed)
            v = model.score(val)
            self._fits[w] = _Fit(model, test, v, np.quantile(v, self.quantiles), Replay(val))
        return self._fits[w]

    def metrics(self, state: State) -> dict:
        if state not in self._scores:
            w, qi, pi = state
            f = self.fit(w)
            m = detection_metrics(f.replay.flags(f.val_score > f.taus[qi], self.persists[pi]))
            fpr, det, ttd = m["false_positive_rate"], m["detection_rate"], m["ttd_mean"]
            j = det - self.fpr_penalty * max(0.0, fpr - self.max_fpr) - self.ttd_weight * ttd
            self._scores[state] = {"objective": j, "detection_rate": det, "false_positive_rate": fpr, "ttd_mean": ttd}
        return self._scores[state]

    def objective(self, state: State) -> float:
        return self.metrics(state)["objective"]

    def states(self):
        return ((w, qi, pi) for w in self.lengths for qi in range(len(self.quantiles)) for pi in range(len(self.persists)))

    def random_state(self, rng) -> State:
        return (int(rng.choice(self.lengths)), int(rng.integers(len(self.quantiles))), int(rng.integers(len(self.persists))))

    def neighbours(self, state: State) -> list[State]:
        w, qi, pi = state
        k = self.lengths.index(w)
        out = [(self.lengths[j], qi, pi) for j in (k - 1, k + 1) if 0 <= j < len(self.lengths)]
        out += [(w, j, pi) for j in (qi - 5, qi - 1, qi + 1, qi + 5) if 0 <= j < len(self.quantiles)]
        out += [(w, qi, j) for j in (pi - 1, pi + 1) if 0 <= j < len(self.persists)]
        return out

    def describe(self, state: State) -> dict:
        w, qi, pi = state
        return {"window": w, "quantile": float(self.quantiles[qi]), "tau": float(self.fit(w).taus[qi]),
                "persist": self.persists[pi]}

class _Run:
    """Counts objective calls (cache hits included), tracks the best state and the best-so-far trace."""""""""

    def __init__(self, land: Landscape, budget: int):
        self.land, self.budget, self.calls = land, budget, 0
        self.best_j, self.best_state, self.trace, self.lengths = -np.inf, None, [], set()

    def __call__(self, state: State) -> float:
        if self.calls >= self.budget:
            raise _Done
        self.calls += 1
        self.lengths.add(state[0])
        j = self.land.objective(state)
        if j > self.best_j:
            self.best_j, self.best_state = j, state
        self.trace.append(self.best_j)
        return j

    def result(self) -> dict:
        return {"best_state": self.best_state, "best_j": self.best_j, "trace": self.trace,
                "calls": self.calls, "fits": len(self.lengths)}


class _Done(Exception):
    pass


def hill_climb(land: Landscape, rng, budget: int) -> dict:
    """Steepest-ascent hill climbing with random restarts: move to the best neighbour until none improves."""
    run = _Run(land, budget)
    try:
        while True:
            s = land.random_state(rng)
            cur = run(s)
            while True:
                nbrs = land.neighbours(s)
                vals = [run(n) for n in nbrs]
                j = int(np.argmax(vals))
                if vals[j] <= cur:
                    break
                s, cur = nbrs[j], vals[j]
    except _Done:
        pass
    return run.result()


def simulated_annealing(land: Landscape, rng, budget: int, t_start: float = 0.1, t_end: float = 0.001) -> dict:
    """Random neighbour each step; accept a worse state with probability exp(delta / T), T cooling geometrically."""
    run = _Run(land, budget)
    try:
        s = land.random_state(rng)
        cur = run(s)
        while True:
            t = t_start * (t_end / t_start) ** (run.calls / budget)
            nbrs = land.neighbours(s)
            n = nbrs[int(rng.integers(len(nbrs)))]
            j = run(n)
            if j >= cur or rng.random() < np.exp((j - cur) / t):
                s, cur = n, j
    except _Done:
        pass
    return run.result()


def exhaustive(land: Landscape) -> pd.DataFrame:
    """Every state's validation metrics (the benchmark for both searches)."""
    rows = [{"window": w, "quantile": float(land.quantiles[qi]), "persist": land.persists[pi],
             "state": (w, qi, pi), **land.metrics((w, qi, pi))} for w, qi, pi in land.states()]
    return pd.DataFrame(rows)


def compare_search(land: Landscape, budget: int = 150, runs: int = 20, seed: int = 0, tolerance: float = 0.01) -> dict:
    """Run both searches ``runs`` times with the same budget. Returns (per-run table, trace table, landscape table)."""
    grid = exhaustive(land)
    best = grid.loc[grid["objective"].idxmax()]
    rows, traces = [], []
    for method, fn in (("hill_climbing", hill_climb), ("simulated_annealing", simulated_annealing)):
        for r in range(runs):
            res = fn(land, np.random.default_rng((seed, r)), budget)
            trace = np.asarray(res["trace"])
            hit = np.nonzero(trace >= best["objective"] - tolerance)[0]
            rows.append({"method": method, "run": r, "best_objective": res["best_j"],
                         "gap_to_optimum": float(best["objective"] - res["best_j"]),
                         "hit_optimum": bool(len(hit)), "calls_to_optimum": float(hit[0] + 1) if len(hit) else np.nan,
                         "calls": res["calls"], "fits": res["fits"], "best_state": res["best_state"]})
            traces += [{"method": method, "run": r, "call": i + 1, "best_so_far": v} for i, v in enumerate(trace)]
    return pd.DataFrame(rows), pd.DataFrame(traces), grid