import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate


# Perform stratified cross-validation
def run_cross_validation(model, X, y, n_splits=5, seed=42):

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed
    )

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            "brier_score": "neg_brier_score",
            "roc_auc": "roc_auc"
        },
        error_score="raise"
    )

    results = pd.DataFrame({
        "fold": range(1, n_splits + 1),
        "brier_score": -scores["test_brier_score"],
        "roc_auc": scores["test_roc_auc"],
        "fit_time": scores["fit_time"]
    })

    return results


# Summarize cross-validation results
def summarize_cv(results):

    return results[
        ["brier_score", "roc_auc", "fit_time"]
    ].agg(["mean", "std"]).T







import numpy as np
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from scipy.special import expit

from src.logistic_regression import fit_logistic_gd
from src.feature_selection import score_subset
from src.hill_climbing import hill_climb
from src.simulated_annealing import simulated_annealing
from src.l1_regularization import train_l1_model
from src.evaluation import evaluate_model


def build_feature_groups(preprocessor, num_cols, cat_cols):

    groups = {}
    pos = 0

    for col in num_cols:
        groups[col] = [pos]
        pos += 1

    onehot = preprocessor.named_transformers_[
        "cat"
    ].named_steps["onehot"]

    for col, categories in zip(cat_cols, onehot.categories_):
        groups[col] = list(range(pos, pos + len(categories)))
        pos += len(categories)

    return groups


def compare_models_cv(X, y, pre, num_cols, cat_cols,
                      n_splits=5, budget=100):

    y = np.asarray(y)

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        inner_train, inner_val = train_test_split(
            train_idx,
            test_size=0.25,
            stratify=y[train_idx],
            random_state=42
        )

        fold_pre = clone(pre)
        fold_pre.fit(X.iloc[inner_train])

        Xt = fold_pre.transform(X.iloc[inner_train])
        Xv = fold_pre.transform(X.iloc[inner_val])

        yt = y[inner_train]
        yv = y[inner_val]

        groups = build_feature_groups(
            fold_pre, num_cols, cat_cols
        )

        predictors = list(groups)

        def score(selected):
            return score_subset(
                selected, groups, Xt, yt, Xv, yv
            )

        hc_selected, _, _ = hill_climb(
            predictors, score, fold, 10, budget, 100
        )

        sa_selected, _, _ = simulated_annealing(
            predictors, score, fold, budget,
            3 * budget, 0.003, 0.0001
        )

        l1_model, _ = train_l1_model(Xt, yt, Xv, yv)

        # Refit preprocessing on the outer training fold
        final_pre = clone(pre)
        final_pre.fit(X.iloc[train_idx])

        Xtr = final_pre.transform(X.iloc[train_idx])
        Xva = final_pre.transform(X.iloc[val_idx])

        final_groups = build_feature_groups(
            final_pre, num_cols, cat_cols
        )

        subsets = {
            "Baseline": predictors,
            "Hill Climbing": hc_selected,
            "Simulated Annealing": sa_selected
        }

        for method, selected in subsets.items():

            columns = sorted(
                c for p in selected
                for c in final_groups[p]
            )

            w, b = fit_logistic_gd(
                Xtr[:, columns], y[train_idx]
            )

            probs = expit(Xva[:, columns] @ w + b)

            results.append({
                "fold": fold,
                "method": method,
                "n_predictors": len(selected),
                **evaluate_model(y[val_idx], probs)
            })

        l1_final = clone(l1_model)
        l1_final.fit(Xtr, y[train_idx])

        probs = l1_final.predict_proba(Xva)[:, 1]
        coefficients = l1_final.coef_.ravel()

        n_selected = sum(
            np.any(coefficients[cols] != 0)
            for cols in final_groups.values()
        )

        results.append({
            "fold": fold,
            "method": "L1 Regularization",
            "n_predictors": n_selected,
            **evaluate_model(y[val_idx], probs)
        })

        print(f"Completed fold {fold}/{n_splits}", flush=True)

    return pd.DataFrame(results)