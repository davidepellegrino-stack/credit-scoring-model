"""Permutation importance of a fitted model on held-out loans, by variable or by group of variables.

A column (or a group of columns) is shuffled on the test set and the AUC is recomputed with
the model unchanged: the drop is what the model loses when that information is destroyed.
Unlike the model's own split counts it needs no access to the internals, and it is measured
on loans the model has not seen. Caveat: correlated variables share information, so one
shuffled alone can look unimportant because its neighbour still carries the signal; shuffling
the group together shows the joint contribution.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def permutation_auc_drop(model, X: pd.DataFrame, y, groups: dict, n_repeats: int = 5, seed: int = 0) -> pd.DataFrame:
    """AUC lost when each group of columns is shuffled (all columns of a group by the same row order).

    `model` needs predict_proba on a DataFrame with the columns of X; `groups` maps a label to a
    list of columns. Returns one row per label with the baseline AUC, the mean and standard
    deviation of the drop over `n_repeats` shuffles, largest drop first.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    rows = []
    for label, cols in groups.items():
        missing = [c for c in cols if c not in X.columns]
        if missing:
            raise KeyError(f"{label}: columns not in X: {missing}")
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            order = rng.permutation(len(X))
            Xp[cols] = X[cols].iloc[order].to_numpy()
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        rows.append({"variable": label, "n_columns": len(cols), "auc_drop": float(np.mean(drops)),
                     "auc_drop_std": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0,
                     "baseline_auc": base})
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False).reset_index(drop=True)
