import numpy as np
from scipy.special import expit


def fit_logistic_gd(X, y, learning_rate=0.5, iterations=500):
    """Fit logistic regression using batch gradient descent."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    n_rows, n_predictors = X.shape
    weights = np.zeros(n_predictors)
    intercept = 0.0

    for _ in range(iterations):
        #predicting a probability for each training row
        probabilities = expit(X @ weights + intercept)
        errors = probabilities - y

        #gradient of the avg training log loss
        weight_gradient = X.T @ errors / n_rows
        intercept_gradient = errors.mean()

        weights -= learning_rate * weight_gradient
        intercept -= learning_rate * intercept_gradient

    return weights, intercept
