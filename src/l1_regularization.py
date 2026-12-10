import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.evaluation import evaluate_model


# Train and tune the L1 benchmark
def train_l1_model(X_train, y_train, X_val, y_val):

    C_values = [0.001, 0.01, 0.1, 1, 10, 100]

    results = []
    best_model = None
    best_score = np.inf

    for C in C_values:

        model = LogisticRegression(
            l1_ratio=1.0,
            solver="liblinear",
            C=C,
            max_iter=5000,
            random_state=42
        )

        model.fit(X_train, y_train)

        y_prob = model.predict_proba(X_val)[:, 1]
        metrics = evaluate_model(y_val, y_prob)

        n_features = np.count_nonzero(model.coef_)

        results.append({
            "C": C,
            "brier_score": metrics["brier_score"],
            "roc_auc": metrics["roc_auc"],
            "encoded_features": n_features
        })

        if metrics["brier_score"] < best_score:
            best_score = metrics["brier_score"]
            best_model = model

    return best_model, pd.DataFrame(results)


# Identify selected encoded features
def get_selected_features(model, feature_names):

    feature_names = np.asarray(feature_names)
    coefficients = model.coef_.ravel()

    return feature_names[coefficients != 0].tolist()