"""Accept / reject cut-off chosen by expected cost.

A rejected good applicant costs c_fp (lost margin); an accepted defaulter costs c_fn (loss given
default). With calibrated PDs the cost-minimising rule rejects when PD > c_fp / (c_fp + c_fn);
`empirical_threshold` finds the cut-off from the data and `theoretical_threshold` gives that
closed form, so the two can be compared.
"""
import numpy as np
import pandas as pd


def theoretical_threshold(cost_ratio: float) -> float:
    """Reject when PD exceeds 1 / (1 + r), r = c_fn / c_fp (cost of a missed default per lost good)."""
    if cost_ratio <= 0:
        raise ValueError("cost_ratio must be positive")
    return 1.0 / (1.0 + cost_ratio)


def expected_cost(y, p, threshold: float, cost_ratio: float) -> float:
    """Average cost per applicant in units of c_fp: accepted defaulters cost `cost_ratio`, rejected goods 1."""
    y, p = np.asarray(y), np.asarray(p)
    reject = p > threshold
    fn = np.sum((~reject) & (y == 1))
    fp = np.sum(reject & (y == 0))
    return float((cost_ratio * fn + fp) / len(y))


def empirical_threshold(y, p, cost_ratio: float, grid=None) -> float:
    """Cut-off on `p` with the lowest expected cost (first minimum on an ascending grid)."""
    grid = np.quantile(p, np.linspace(0.01, 0.99, 197)) if grid is None else np.asarray(grid)
    costs = [expected_cost(y, p, t, cost_ratio) for t in grid]
    return float(grid[int(np.argmin(costs))])


def cost_table(y_fit, p_fit, y_eval, p_eval, ratios) -> pd.DataFrame:
    """For each cost ratio: thresholds chosen on the fit sample, then cost and rates on the eval sample.

    Baselines are accept-all (cost = ratio * default rate) and reject-all (cost = 1 - default rate).
    """
    y_eval, p_eval = np.asarray(y_eval), np.asarray(p_eval)
    rows = []
    for r in ratios:
        t_emp, t_th = empirical_threshold(y_fit, p_fit, r), theoretical_threshold(r)
        reject = p_eval > t_emp
        rows.append({
            "cost_ratio": r, "threshold_theory": t_th, "threshold_empirical": t_emp,
            "cost_at_empirical": expected_cost(y_eval, p_eval, t_emp, r),
            "cost_at_theory": expected_cost(y_eval, p_eval, t_th, r),
            "cost_accept_all": r * float(y_eval.mean()),
            "cost_reject_all": 1.0 - float(y_eval.mean()),
            "reject_rate": float(reject.mean()),
            "defaults_caught": float(reject[y_eval == 1].mean()),
        })
    return pd.DataFrame(rows)
