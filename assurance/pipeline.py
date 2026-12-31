"""Scores for calibration and test data under three calibration designs."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from wdbc.models import MODEL_NAMES, fixed_models

SOURCES = ("resubstitution", "split", "cross-fitted")


def factories(rf_trees: int = 200):
    f = dict(fixed_models())
    # Thresholds need only ranks, so the SVM decision value replaces internally cross-validated probabilities.
    f["SVM-RBF"] = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(C=10))
    if rf_trees != 200:
        f["RF"] = lambda: make_pipeline(SimpleImputer(strategy="median"),
                                        RandomForestClassifier(rf_trees, random_state=0))
    return f


def score(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def default_threshold(name: str) -> float:
    return 0.0 if name == "SVM-RBF" else 0.5


def fit(factory, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return factory().fit(X, y)


def holdout(y, groups, frac, seed):
    """Stratified hold-out; group-aware when groups are given. Returns (rest, held-out)."""
    if groups is None:
        return next(StratifiedShuffleSplit(1, test_size=frac, random_state=seed).split(y, y))
    k = max(2, int(round(1 / frac)))
    if abs(1 / k - frac) < 1e-9:
        return next(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(y, y, groups))
    folds = [te for _, te in StratifiedGroupKFold(20, shuffle=True, random_state=seed).split(y, y, groups)]
    held = np.sort(np.concatenate(folds[: int(round(20 * frac))]))
    return np.setdiff1d(np.arange(len(y)), held), held


def oof_scores(factory, X, y, groups=None, folds=5, seed=0):
    cv = (StratifiedKFold(folds, shuffle=True, random_state=seed) if groups is None
          else StratifiedGroupKFold(folds, shuffle=True, random_state=seed))
    out = np.empty(len(y))
    for tr, te in cv.split(X, y, groups):
        out[te] = score(fit(factory, X[tr], y[tr]), X[te])
    return out


def calibration_scores(factory, X, y, groups, X_test, seed, cal_frac=0.4):
    """source -> (calibration positive scores, test scores)."""
    full = fit(factory, X, y)
    test_full = score(full, X_test)
    tr, ca = holdout(y, groups, cal_frac, seed)
    part = fit(factory, X[tr], y[tr])
    return {
        "resubstitution": (score(full, X)[y == 1], test_full),
        "split": (score(part, X[ca])[y[ca] == 1], score(part, X_test)),
        "cross-fitted": (oof_scores(factory, X, y, groups, 5, seed)[y == 1], test_full),
    }
