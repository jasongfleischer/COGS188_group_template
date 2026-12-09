"""Drift experiments: the same methods as in the main comparison, run while click rates change over time.

Everything the functions need is passed in, so nothing here depends on variables in the notebook:
    grids, best_params   the method classes and the tuned settings from the main comparison
    best_slate           function that returns (best expected clicks per shopper, best slate) for a click-rate array
    R, K, n, CHECK       repetitions, number of items, number of simulated shoppers, rounds between checkpoints
    rng                  numpy random generator (pass the notebook's own, so seeds work as before)
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Methods that forget. Each one is its normal method plus one extra step:
# every round, multiply everything it remembers by gamma (a number just below 1).
# Old evidence fades; the memory lasts about 1 / (1 - gamma) rounds.
# ---------------------------------------------------------------------------
def discounted_methods(grids):
    EpsGreedy = grids["ε-greedy"][0]
    Optimistic = grids["Optimistic init"][0]
    UCB = grids["UCB"][0]
    Thompson = grids["Thompson sampling"][0]

    class DiscountedEpsGreedy(EpsGreedy):
        def __init__(self, R, K, T, gamma, **settings):
            super().__init__(R, K, T, **settings)
            self.gamma = gamma
            # counts without forgetting, for the exposure measure
            self.exposure = np.zeros((R, K))
        def update(self, items, clicks, u):
            self.shown *= self.gamma
            self.clicked *= self.gamma
            super().update(items, clicks, u)
            self.exposure[self.rows, items] += 1

    class DiscountedOptimistic(Optimistic):
        def __init__(self, R, K, T, gamma, **settings):
            super().__init__(R, K, T, **settings)
            self.gamma = gamma
            self.exposure = np.zeros((R, K))
        def update(self, items, clicks, u):
            self.shown *= self.gamma
            self.clicked *= self.gamma
            super().update(items, clicks, u)
            self.exposure[self.rows, items] += 1

    class DiscountedUCB(UCB):
        def __init__(self, R, K, T, gamma, **settings):
            super().__init__(R, K, T, **settings)
            self.gamma = gamma
            self.exposure = np.zeros((R, K))
        def score(self, t):
            # the exploration bonus uses the (faded) total exposure; an item that has been forgotten gets tried again
            total = self.shown.sum(1, keepdims=True)
            bonus = self.c * np.sqrt(np.log(total + 2) / np.maximum(self.shown, 1e-9))
            return np.where(self.shown < 1e-6, 1e9, self.rate() + bonus)
        def update(self, items, clicks, u):
            self.shown *= self.gamma
            self.clicked *= self.gamma
            super().update(items, clicks, u)
            self.exposure[self.rows, items] += 1

    class DiscountedThompson(Thompson):
        def __init__(self, R, K, T, gamma, **settings):
            super().__init__(R, K, T, **settings)
            self.gamma = gamma
            self.exposure = np.zeros((R, K))
        def update(self, items, clicks, u):
            self.shown *= self.gamma
            self.clicked *= self.gamma
            super().update(items, clicks, u)
            self.exposure[self.rows, items] += 1

    return {"ε-greedy": DiscountedEpsGreedy, "Optimistic init": DiscountedOptimistic,
            "UCB": DiscountedUCB, "Thompson sampling": DiscountedThompson}


# ---------------------------------------------------------------------------
# One experiment with changing click rates.
# `blocks` is a list of (mu, best_value) pairs. The T_run rounds are split into equal blocks, and during
# block b the shoppers click according to that block's mu and regret is measured against that block's best slate.
# ---------------------------------------------------------------------------
def run_drift(name, cls, blocks, T_run, *, R, K, n, CHECK, rng, **settings):
    n_blocks = len(blocks)
    method = cls(R, K, T_run, **settings)
    # which simulated shopper arrives in each round
    shopper = rng.integers(0, n, size=(R, T_run))
    regret = np.zeros((R, T_run))
    clicks_expected = np.zeros((R, T_run))
    # the method's favourite item at each checkpoint
    guess = np.zeros((R, T_run // CHECK), dtype=int)
    start = time.perf_counter()

    for t in range(T_run):
        mu, best_value = blocks[t * n_blocks // T_run]
        u = shopper[:, t]
        # the 3 items shown, one row per repetition
        items = method.choose(t, u)
        # true click probability of each shown item right now
        p = mu[u[:, None], items, np.arange(3)]
        # the simulator draws the clicks
        clicks = (rng.random((R, 3)) < p).astype(float)
        method.update(items, clicks, u)

        clicks_expected[:, t] = p.sum(1)
        # clicks lost compared with the best slate right now
        regret[:, t] = best_value[u] - clicks_expected[:, t]
        if (t + 1) % CHECK == 0:
            guess[:, t // CHECK] = method.best_guess()

    # exposure: share of impressions that went to the 3 most-shown items (discounted methods keep a separate full count)
    shown = getattr(method, "exposure", method.shown)
    share = np.sort(shown / shown.sum(1, keepdims=True), axis=1)[:, ::-1]
    # cumulative regret at each checkpoint
    return {"regret_curve": regret.cumsum(1)[:, CHECK - 1::CHECK],
            # total regret, one value per repetition
            "regret": regret.sum(1),
            # total expected clicks, one value per repetition
            "clicks": clicks_expected.sum(1),
            "guess": guess,
            "top3_share": share[:, :3].sum(1).mean(),
            "seconds": time.perf_counter() - start}


# ---------------------------------------------------------------------------
# Which methods to run
# ---------------------------------------------------------------------------
def make_method_list(grids, best_params, T_run, K, divisors):
    """A list of dicts: label, class, settings, method (for colours), keeps_all_data, line style."""
    classes = {name: grids[name][0] for name in grids}
    test_share = best_params["A/B test"]["explore_frac"]

    runs = [
        {"label": "A/B test (even split, whole run)", "cls": classes["A/B test"], "settings": {"explore_frac": 1.0},
         "method": "A/B test (even split)", "keeps_all_data": True, "style": "-"},
        {"label": f"A/B test ({test_share:.0%} test, then commit)", "cls": classes["A/B test"], "settings": best_params["A/B test"],
         "method": "A/B test", "keeps_all_data": True, "style": "-"},
    ]
    for name in ["ε-greedy", "Optimistic init", "Gradient bandit", "UCB", "Thompson sampling", "LinUCB"]:
        runs.append({"label": name, "cls": classes[name], "settings": best_params[name],
                     "method": name, "keeps_all_data": True, "style": "-"})

    # discounted versions: memory of T/2 rounds (solid line) and T/8 rounds (dashed line)
    discounted = discounted_methods(grids)
    short_name = {"ε-greedy": "ε-greedy", "Optimistic init": "optimistic init", "UCB": "UCB", "Thompson sampling": "TS"}
    for divisor, style in zip(divisors, ["-", "--"]):
        memory = T_run // divisor
        gamma = 1 - 1 / memory
        for name, cls in discounted.items():
            settings = {**best_params[name], "gamma": gamma}
            if name == "Thompson sampling":
                # a prior worth more than the data the method remembers would drown the data, so cap it
                settings["b0"] = min(best_params[name]["b0"], int(0.5 * memory * 3 / K))
            runs.append({"label": f"Discounted {short_name[name]} (memory T/{divisor})", "cls": cls, "settings": settings,
                         "method": name, "keeps_all_data": False, "style": style})
    return runs


# ---------------------------------------------------------------------------
# Summary table and figure
# ---------------------------------------------------------------------------
def summary_table(runs, results, a_avg, a_now, R):
    even_split_clicks = results["A/B test (even split, whole run)"]["clicks"].mean()
    rows = {}
    for run in runs:
        r = results[run["label"]]
        rows[run["label"]] = {
            "clicks vs even split (%)": 100 * (r["clicks"].mean() / even_split_clicks - 1),
            "final cumulative regret": r["regret"].mean(),
            "std error of regret": r["regret"].std() / np.sqrt(R),
            # final favourite = best item on average
            "P(name a*_avg)": (r["guess"][:, -1] == a_avg).mean(),
            # final favourite = best item at the end
            "P(name a*_now)": (r["guess"][:, -1] == a_now).mean(),
            "top-3 exposure share": r["top3_share"],
            "compute time (s)": r["seconds"]}
    return pd.DataFrame(rows).T


def plot_scenario(title, runs, results, leader, T_run, CHECK):
    n_blocks = len(leader)
    checkpoints = np.arange(CHECK, T_run + 1, CHECK)
    # best item at each checkpoint
    leader_now = leader[(checkpoints - 1) * n_blocks // T_run]
    names = ["A/B test (even split)", "A/B test", "ε-greedy", "Optimistic init", "Gradient bandit", "UCB", "Thompson sampling", "LinUCB"]
    color = {name: plt.cm.tab10(i) for i, name in enumerate(names)}

    fig, ax = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey="row")
    for run in runs:
        r = results[run["label"]]
        col = 0 if run["keeps_all_data"] else 1
        ax[0, col].plot(checkpoints, r["regret_curve"].mean(0), color=color[run["method"]], ls=run["style"], label=run["label"])
        ax[1, col].plot(checkpoints, (r["guess"] == leader_now).mean(0), color=color[run["method"]], ls=run["style"], label=run["label"])
    for a in ax.ravel():
        # dotted lines mark where the click rates change
        for edge in np.arange(1, n_blocks) * T_run / n_blocks:
            a.axvline(edge, color="gray", lw=0.8, ls=":")
    ax[0, 0].set_title("Methods that keep all their data")
    ax[0, 1].set_title("Methods that discount old data (solid: T/2, dashed: T/8)")
    ax[0, 0].set_ylabel("Cumulative regret (vs the best slate at each time)")
    ax[1, 0].set_ylabel("P(guess = current best item)")
    ax[1, 0].set_xlabel("Round"); ax[1, 1].set_xlabel("Round")
    ax[0, 0].legend(fontsize=7); ax[0, 1].legend(fontsize=7)
    fig.suptitle(title, x=0.01, ha="left")
    plt.tight_layout(); plt.show()


# ---------------------------------------------------------------------------
# One scenario from start to finish
# ---------------------------------------------------------------------------
def run_scenario(title, mu_blocks, *, grids, best_params, best_slate, R, K, n, CHECK, rng, T_run=200_000, divisors=(2, 8)):
    """mu_blocks: list of click-rate arrays, one per block of the experiment (days, or phases)."""
    blocks = [(mu, best_slate(mu)[0]) for mu in mu_blocks]
    # click rate of each item in each block
    item_rates = np.array([mu.mean(axis=(0, 2)) for mu in mu_blocks])
    # best item in each block
    leader = item_rates.argmax(1)
    # best item on average over the experiment
    a_avg = item_rates.mean(0).argmax()
    # best item at the end
    a_now = leader[-1]
    print(f"{title}\n  leader by block: {leader.tolist()} | a*_avg = item {a_avg} | a*_now = item {a_now}")

    runs = make_method_list(grids, best_params, T_run, K, divisors)
    results = {}
    for run in runs:
        results[run["label"]] = run_drift(run["label"], run["cls"], blocks, T_run,
                                          R=R, K=K, n=n, CHECK=CHECK, rng=rng, **run["settings"])
        print(f"  {run['label']}: done in {results[run['label']]['seconds']:.0f}s")

    table = summary_table(runs, results, a_avg, a_now, R)
    print(table.round(3).to_string())
    plot_scenario(title, runs, results, leader, T_run, CHECK)
    return results, table
