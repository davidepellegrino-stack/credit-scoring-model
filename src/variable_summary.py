"""One line per scorecard variable: IV, bins, missing share, points spread, default-rate direction.

The README figure shows only the four variables with the widest spread of points. This table
covers all of them and puts the two rankings side by side: information value (how well the
variable separates good from bad on its own) and spread of points (how much the fitted card
actually moves a loan's score with it). They differ when variables are correlated, because the
logistic regression shares the weight among them.
"""
import pandas as pd

NUMERIC_BIN = "("  # numeric bins look like "(0.2, 0.4]"; categories and "missing" do not


def _direction(bad_rates):
    """'falls' / 'rises' if monotone over the ordered bins, 'flat' if constant, else 'mixed'."""
    pairs = list(zip(bad_rates, bad_rates[1:]))
    if not pairs:
        return "n/a"
    if all(a == b for a, b in pairs):
        return "flat"
    if all(a >= b for a, b in pairs):
        return "falls"
    if all(a <= b for a, b in pairs):
        return "rises"
    return "mixed"


def variable_summary(points: pd.DataFrame, iv: pd.Series) -> pd.DataFrame:
    """points: scorecard points table (variable, bin, loans, bad_rate, woe, points); iv: IV by variable.

    Columns: iv, iv_rank, bins, missing_share_%, points_spread, points_rank, direction.
    `direction` is the default-rate direction over the numeric bins (missing and category bins
    are left out); categorical variables get 'categorical'. Sorted by points spread, widest first.
    """
    rows = {}
    for var, g in points.groupby("variable", sort=False):
        numeric = g[g["bin"].str.startswith(NUMERIC_BIN)]
        miss = g.loc[g["bin"] == "missing", "loans"].sum()
        rows[var] = {
            "iv": float(iv[var]),
            "bins": len(g),
            "missing_share_%": 100 * miss / g["loans"].sum(),
            "points_spread": g["points"].max() - g["points"].min(),
            "direction": _direction(numeric["bad_rate"].tolist()) if len(numeric) else "categorical",
        }
    out = pd.DataFrame(rows).T
    for c in ("iv", "missing_share_%", "points_spread"):
        out[c] = out[c].astype(float)
    out["bins"] = out["bins"].astype(int)
    out["iv_rank"] = out["iv"].rank(ascending=False, method="min").astype(int)
    out["points_rank"] = out["points_spread"].rank(ascending=False, method="min").astype(int)
    out = out.sort_values("points_spread", ascending=False)
    return out[["iv", "iv_rank", "bins", "missing_share_%", "points_spread", "points_rank", "direction"]]
