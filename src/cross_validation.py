"""Stratified k-fold AUC, so that a hold-out figure comes with its split-and-fit variability.

The bootstrap in metrics.py resamples the test loans of one fitted model. Here the
model is refitted on each fold, so the spread also reflects which loans were used to
train it. Models passed to `cv_auc` share the folds, which makes their gap paired.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def cv_auc(models: dict, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """One row per fold, one column of test AUC per model.

    `models` maps a name to fit_predict(X_train, y_train, X_test) -> PDs, which must
    do all its fitting (imputation, binning, variable selection) on the training fold.
    """
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for tr, te in folds.split(X, y):
        rows.append({name: roc_auc_score(y.iloc[te], fit_predict(X.iloc[tr], y.iloc[tr], X.iloc[te]))
                     for name, fit_predict in models.items()})
    return pd.DataFrame(rows, index=pd.RangeIndex(1, n_splits + 1, name="fold"))


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean, standard deviation, minimum and maximum across folds, one row per column."""
    return pd.DataFrame({"mean": folds.mean(), "std": folds.std(), "min": folds.min(), "max": folds.max()})
