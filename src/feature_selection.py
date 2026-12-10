import numpy as np
from scipy.special import expit
from src.logistic_regression import fit_logistic_gd

def score_subset(selected, groups, X_train, y_train, X_val, y_val):
    columns = []
    for predictor in selected:
        columns.extend(groups[predictor])

    weights, intercept = fit_logistic_gd(X_train[:, columns], y_train)
    probabilities = expit(X_val[:, columns] @ weights + intercept)

    return np.mean((probabilities - y_val) ** 2)
