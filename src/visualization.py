from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc


METHODS = [
    "Baseline",
    "Hill Climbing",
    "Simulated Annealing",
    "L1 Regularization"
]

COLORS = ["#808080", "#4477AA", "#228833", "#AA3377"]

FIG_DIR = Path("results/figures")


def save_figure(fig, filename):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        FIG_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()


# Figure 1: Cross-validation Brier scores
def plot_cv_brier(cv_summary):

    df = cv_summary.set_index("method").loc[METHODS]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.errorbar(
        range(len(df)),
        df["mean_brier"],
        yerr=df["std_brier"],
        fmt="o",
        capsize=6,
        color="#4477AA"
    )

    ax.set_xticks(range(len(df)), METHODS, rotation=15)
    ax.set_ylabel("Brier Score")
    ax.set_title("Cross-Validation Brier Scores")
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "cv_brier.png")


# Figure 2: Cross-validation ROC-AUC
def plot_cv_auc(cv_summary):

    df = cv_summary.set_index("method").loc[METHODS]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.errorbar(
        range(len(df)),
        df["mean_auc"],
        yerr=df["std_auc"],
        fmt="o",
        capsize=6,
        color="#4477AA"
    )

    ax.set_xticks(range(len(df)), METHODS, rotation=15)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Cross-Validation ROC-AUC")
    ax.grid(axis="y", alpha=0.2)

    save_figure(fig, "cv_auc.png")


# Figure 3: Selected predictors
def plot_feature_comparison(test_results):

    df = test_results.set_index("method").loc[METHODS]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        METHODS,
        df["n_predictors"],
        color=COLORS
    )

    ax.bar_label(bars, padding=3)
    ax.set_ylabel("Number of Predictors")
    ax.set_title("Feature Reduction Across Models")
    ax.set_ylim(0, 34)
    ax.tick_params(axis="x", rotation=15)

    save_figure(fig, "feature_comparison.png")


# Figure 4: Predictive performance vs. feature count
def plot_performance_tradeoff(test_results):

    df = test_results.set_index("method").loc[METHODS]

    fig, ax = plt.subplots(figsize=(9, 5))

    for method, color in zip(METHODS, COLORS):

        row = df.loc[method]

        ax.scatter(
            row["n_predictors"],
            row["brier_score"],
            color=color,
            s=100,
            label=method
        )

    ax.set_xlabel("Number of Predictors")
    ax.set_ylabel("Test Brier Score")
    ax.set_title("Predictive Performance vs. Feature Count")
    ax.legend()
    ax.ticklabel_format(
        axis="y", style="plain", useOffset=False
    )
    ax.grid(alpha=0.2)

    save_figure(fig, "performance_tradeoff.png")


# Figure 5: ROC curves
def plot_roc_curves(y_test, test_predictions):

    fig, ax = plt.subplots(figsize=(7, 6))

    for method, color in zip(METHODS, COLORS):

        fpr, tpr, _ = roc_curve(
            y_test, test_predictions[method]
        )

        roc_auc = auc(fpr, tpr)

        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2,
            label=f"{method} (AUC = {roc_auc:.4f})"
        )

    ax.plot([0, 1], [0, 1], "--", color="gray")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Held-Out Test Data")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    save_figure(fig, "roc_curves.png")


# Figure 6: Fairness comparison
def plot_fairness(fairness_summary):

    df = fairness_summary.set_index("method").loc[METHODS]

    x = np.arange(len(df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    bars1 = ax.bar(
        x - width / 2,
        df["BLACK"] * 100,
        width,
        label="Black",
        color="#4477AA"
    )

    bars2 = ax.bar(
        x + width / 2,
        df["WHITE"] * 100,
        width,
        label="White",
        color="#CC9966"
    )

    ax.bar_label(bars1, fmt="%.1f%%", padding=3)
    ax.bar_label(bars2, fmt="%.1f%%", padding=3)

    ax.set_xticks(x, METHODS, rotation=15)
    ax.set_ylabel("False Positive Rate (%)")
    ax.set_title("False-Positive Rates Across Demographic Groups")
    ax.set_ylim(0, 65)
    ax.legend()

    save_figure(fig, "fairness_comparison.png")