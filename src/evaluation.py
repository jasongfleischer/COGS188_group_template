import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


# Model performance
def evaluate_model(y_true, y_prob):
    return {
        "brier_score": brier_score_loss(y_true, y_prob),
        "roc_auc": roc_auc_score(y_true, y_prob)
    }


# False-positive rate
def false_positive_rate(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    fp = np.sum((y_true == 0) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))

    return fp / (fp + tn) if (fp + tn) > 0 else np.nan


# Fairness analysis
def evaluate_fairness(y_true, y_prob, race, threshold=0.5):
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    race = np.asarray(race)

    results = []

    for group in pd.unique(race.dropna() if isinstance(race, pd.Series) 
                           else race[pd.notna(race)]):
        mask = race == group

        results.append({
            "group": group,
            "sample_size": int(mask.sum()),
            "false_positive_rate": false_positive_rate(
                y_true[mask], y_pred[mask]
            )
        })

    return pd.DataFrame(results)


# Absolute difference in false-positive rates
def fairness_gap(fairness_results):
    rates = fairness_results["false_positive_rate"].dropna()

    if len(rates) < 2:
        return np.nan

    return rates.max() - rates.min()