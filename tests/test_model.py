import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from lead_scoring.model import (
    lr_design,
    train_model,
    predict_model,
)


def test_model_matches_original_training_formula():
    X = pd.DataFrame({
        "origin": [
            "social", "organic_search", "social",
            "unknown", "paid_search", "social",
            "paid_search", "unknown"
        ],
        "page_age_days": [0, 1, 2, 3, 4, 5, 6, 7],
        "page_leads_90d": [0, 1, 2, 3, 4, 5, 6, 7],
        "page_wins_90d": [0, 0, 1, 1, 1, 2, 2, 2],
        "page_win_rate_90d": [
            0.1, 0.1, 0.2, 0.2, 0.2, 0.3, 0.3, 0.3
        ],
    })

    y = pd.Series([0, 1, 0, 1, 0, 0, 1, 0])
    fit_mask = pd.Series([True] * 6 + [False] * 2)
    score_mask = ~fit_mask

    # Original notebook's training calculations
    D = lr_design(X)
    mu = D[fit_mask].mean()
    sd = D[fit_mask].std() + 1e-9

    original = LogisticRegression(C=0.3, max_iter=3000).fit(
        (D[fit_mask] - mu) / sd,
        y[fit_mask]
    )

    expected = original.predict_proba(
        (D[score_mask] - mu) / sd
    )[:, 1]

    # Our packaged implementation
    artifact = train_model(X, y, fit_mask)
    actual = predict_model(artifact, X[score_mask])

    np.testing.assert_allclose(actual, expected, atol=1e-10)
