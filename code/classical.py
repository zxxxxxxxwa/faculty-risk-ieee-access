"""Six conventional probability estimators. Configurations set before development scoring."""

import numpy as np
from design import SEED
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from interpret.glassbox import ExplainableBoostingClassifier


def configs():
    return {
        "Logit": [dict(C=c) for c in [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1]],
        "CART": [
            dict(max_depth=a, min_samples_leaf=b)
            for a, b in [(1, 20), (2, 30), (2, 120), (3, 40), (3, 120), (4, 60), (5, 120), (None, 150)]
        ],
        "KNN": [
            dict(n_neighbors=k, weights=w)
            for k, w in [
                (25, "uniform"),
                (50, "uniform"),
                (100, "uniform"),
                (200, "uniform"),
                (400, "uniform"),
                (800, "uniform"),
                (200, "distance"),
                (400, "distance"),
                (800, "distance"),
            ]
        ],
        "RF": [
            dict(n_estimators=500, max_features=m, min_samples_leaf=h)
            for m, h in [
                ("sqrt", 2),
                ("sqrt", 10),
                ("sqrt", 30),
                ("sqrt", 80),
                (0.4, 10),
                (0.4, 30),
                (0.4, 80),
                (1.0, 40),
                (1.0, 100),
            ]
        ],
        "GBDT": [
            dict(learning_rate=eta, n_estimators=t, max_depth=h, min_samples_leaf=m)
            for h, m, t, eta in [
                (1, 20, 40, 0.05),
                (1, 40, 120, 0.04),
                (1, 80, 200, 0.03),
                (2, 40, 40, 0.04),
                (2, 80, 100, 0.03),
                (2, 120, 150, 0.025),
                (3, 20, 50, 0.03),
                (3, 80, 75, 0.03),
                (3, 120, 120, 0.025),
            ]
        ],
        "EBM": [
            dict(
                max_bins=b,
                interactions=i,
                min_samples_leaf=h,
                learning_rate=rate,
                max_rounds=t,
                reg_lambda=lam,
            )
            for b, i, h, rate, t, lam in [
                (8, 0, 40, 0.01, 160, 2.0),
                (16, 0, 20, 0.015, 300, 1.0),
                (32, 0, 20, 0.015, 300, 1.0),
                (64, 0, 10, 0.015, 400, 0.0),
                (256, 0, 6, 0.015, 500, 0.0),
                (16, 2, 35, 0.01, 240, 1.0),
                (32, 3, 25, 0.015, 300, 1.0),
                (64, 5, 10, 0.015, 400, 0.0),
            ]
        ],
    }


def estimator(family, params):
    if family == "Logit":
        return LogisticRegression(solver="lbfgs", max_iter=2000, tol=1e-8, **params)
    if family == "KNN":
        return KNeighborsClassifier(algorithm="brute", n_jobs=1, **params)
    if family == "CART":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if family == "RF":
        return RandomForestClassifier(random_state=SEED, n_jobs=1, **params)
    if family == "GBDT":
        return GradientBoostingClassifier(random_state=SEED, **params)
    if family == "EBM":
        return ExplainableBoostingClassifier(
            random_state=SEED,
            n_jobs=1,
            validation_size=0.15,
            outer_bags=8,
            early_stopping_rounds=40,
            smoothing_rounds=45,
            max_interaction_bins=16,
            **params,
        )
    raise ValueError(family)
