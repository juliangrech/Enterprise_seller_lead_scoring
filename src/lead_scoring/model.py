import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from .config import LR_C, MAX_ITER

def lr_design(X):
    D = pd.get_dummies(X[["origin"]].astype(str), dtype=float)
    for c in ["page_age_days", "page_leads_90d", "page_wins_90d"]:
        D[c] = np.log1p(X[c])
    D["page_win_rate_90d"] = np.log(X.page_win_rate_90d)
    return D


def train_model(X, y, fit_mask):
    """Fit the lecturer's Logistic Regression model."""
    D = lr_design(X)

    mu = D[fit_mask].mean()
    sd = D[fit_mask].std() + 1e-9

    model = LogisticRegression(C=LR_C, max_iter=MAX_ITER).fit(
        (D[fit_mask] - mu) / sd,
        y[fit_mask]
    )

    return {
        "model": model,
        "mu": mu,
        "sd": sd,
        "columns": D.columns.tolist(),
    }


def predict_model(artifact, X):
    """Score leads using the fitted model and preprocessing."""
    D = lr_design(X)

    D = D.reindex(
        columns=artifact["columns"],
        fill_value=0.0
    )

    D_scaled = (D - artifact["mu"]) / artifact["sd"]

    return artifact["model"].predict_proba(D_scaled)[:, 1]
