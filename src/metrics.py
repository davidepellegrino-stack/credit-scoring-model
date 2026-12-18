"""Rank-ordering metrics used in credit scoring: Gini, KS and a decile gains/lift table.

All functions take the true 0/1 outcome and a predicted PD (higher = riskier).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def gini(y, p) -> float:
    """Gini coefficient (accuracy ratio) = 2 * AUC - 1."""
    return 2.0 * roc_auc_score(y, p) - 1.0


def ks_statistic(y, p) -> float:
    """Kolmogorov-Smirnov: max gap between the cumulative score distributions of
    defaulters and non-defaulters, i.e. max(TPR - FPR) along the ROC curve."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def decile_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Gains/lift table. Loans are ranked by predicted PD and cut into equal-size
    bins; bin 1 holds the riskiest loans.

    Columns: loans, defaults, default_rate, mean_pd, lift (bin rate / overall rate),
    cum_default_share (share of all defaults captured up to and including the bin;
    the 'gains' curve) and cum_lift.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) < n_bins:
        raise ValueError("fewer observations than bins")
    if y.sum() == 0:
        raise ValueError("no defaults in y")
    # stable sort on descending PD; ties are split by position, so bins stay equal-sized
    order = np.argsort(-p, kind="mergesort")
    bins = np.array_split(order, n_bins)
    overall = y.mean()
    rows, cum_def, cum_n = [], 0.0, 0
    for i, idx in enumerate(bins, start=1):
        d = y[idx].sum()
        cum_def += d
        cum_n += len(idx)
        rate = d / len(idx)
        rows.append({
            "decile": i, "loans": len(idx), "defaults": int(d),
            "default_rate": rate, "mean_pd": p[idx].mean(),
            "lift": rate / overall,
            "cum_default_share": cum_def / y.sum(),
            "cum_lift": (cum_def / cum_n) / overall,
        })
    return pd.DataFrame(rows)


def paired_bootstrap(y, p_a, p_b, metric, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Percentile 95% intervals for metric(y, p_a), metric(y, p_b) and a - b.

    Loans are resampled with replacement and both scores are evaluated on the same
    draw, so the interval of the difference accounts for their correlation. Only
    test-set sampling is covered, not the choice of split or the model fit.
    Returns a table indexed a / b / a - b with columns estimate, low, high.
    """
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    if y.min() == y.max():
        raise ValueError("y needs both defaults and non-defaults")
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < n_boot:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        a, b = metric(y[idx], p_a[idx]), metric(y[idx], p_b[idx])
        draws.append((a, b, a - b))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    a, b = metric(y, p_a), metric(y, p_b)
    return pd.DataFrame({"estimate": [a, b, a - b], "low": low, "high": high},
                        index=["a", "b", "a - b"])


def rank_ci_table(y, p_a, p_b, names, n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Gini and KS intervals for two score vectors and their difference, one long table.

    `names` is (name_a, name_b); the third row is labelled "name_a - name_b". Columns:
    metric, model, estimate, low, high (same layout as home_credit_rank_ci.csv).
    """
    a, b = names
    tables = []
    for metric_name, metric in (("Gini", gini), ("KS", ks_statistic)):
        t = paired_bootstrap(y, p_a, p_b, metric, n_boot=n_boot, seed=seed)
        t.index = [a, b, f"{a} - {b}"]
        tables.append(t.rename_axis("model").reset_index().assign(metric=metric_name))
    return pd.concat(tables, ignore_index=True)[["metric", "model", "estimate", "low", "high"]]
