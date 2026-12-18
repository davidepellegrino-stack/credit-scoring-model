"""Does a correlation filter on the WoE variables change the scorecard?

    python src/run_scorecard_filter.py

The plain scorecard (run_scorecard.py) keeps the 15 variables with the highest IV, so
near-duplicates such as ext_source_mean, ext_source_min and EXT_SOURCE_3 can all enter.
Here the candidates (IV >= MIN_IV) are filtered greedily by the absolute correlation of their
WoE values (highest IV first, drop a variable correlated above MAX_CORR with one already
kept), up to MAX_VARS variables, and the result is compared with the plain scorecard on
the same split. Outputs: outputs/tables/home_credit_scorecard_filter.csv (the comparison)
and home_credit_scorecard_dropped.csv (what was removed and by which variable).
Paired bootstrap intervals (500 resamples of the test loans) for the Gini and KS gap
between the filtered and the plain scorecard go to home_credit_scorecard_filter_ci.csv.
The same comparison is then repeated at every value in THRESHOLDS
(home_credit_scorecard_thresholds.csv), to see whether 0.7 matters.
"""
import os
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from config import OUTPUT_TABLES, RANDOM_STATE, TEST_SIZE  # noqa: E402
from data_home_credit import ID_COL, TARGET_COL, load_application, load_table  # noqa: E402
from features_history import (BUREAU_COLS, HISTORY_FEATURES, PREV_COLS,  # noqa: E402
                              add_history_features, bureau_aggregates, previous_aggregates)
from features_home_credit import CATEGORICAL, NUMERIC, build_features  # noqa: E402
from metrics import gini, ks_statistic, rank_ci_table  # noqa: E402
from run_scorecard import MAX_VARS, MIN_IV  # noqa: E402
from scorecard import (Scorecard, WoEBinner, correlation_filter,  # noqa: E402
                       filter_sweep, vif)

MAX_CORR = 0.7
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)


def evaluate(name, cols, num, Xtr, Xte, ytr, yte):
    binner = WoEBinner([c for c in cols if c in num], [c for c in cols if c in CATEGORICAL])
    sc = Scorecard(binner, pdo=20, base_score=600, base_odds=50).fit(Xtr, ytr)
    p = sc.predict_proba(Xte)
    v = vif(binner.transform(Xtr)[cols])
    return {"scorecard": name, "variables": len(cols), "test_auc": roc_auc_score(yte, p),
            "gini": gini(yte, p), "ks": ks_statistic(yte, p),
            "max_vif": v.max(), "vars_vif_above_5": int((v > 5).sum())}


def fit_predict(cols, num, Xtr, Xte, ytr):
    binner = WoEBinner([c for c in cols if c in num], [c for c in cols if c in CATEGORICAL])
    return Scorecard(binner, pdo=20, base_score=600, base_odds=50).fit(Xtr, ytr).predict_proba(Xte)


def main():
    df = load_application("application_train")
    X_app, y = build_features(df), df[TARGET_COL]
    X = add_history_features(
        X_app, df[ID_COL],
        bureau_aggregates(load_table("bureau", BUREAU_COLS)),
        previous_aggregates(load_table("previous_application", PREV_COLS)))
    idx_tr, idx_te = train_test_split(
        X.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    Xtr, Xte, ytr, yte = X.loc[idx_tr], X.loc[idx_te], y.loc[idx_tr], y.loc[idx_te]

    num = [c for c in NUMERIC + HISTORY_FEATURES if c in X.columns]
    binner = WoEBinner(num, CATEGORICAL).fit(Xtr, ytr)
    iv = binner.iv_
    cand = iv[iv >= MIN_IV].index.tolist()
    W = binner.transform(Xtr)[cand]
    kept, dropped = correlation_filter(W, iv, MAX_CORR)
    plain = iv.head(MAX_VARS).index.tolist()
    filt = kept[:MAX_VARS]
    print(f"{len(cand)} candidates with IV >= {MIN_IV}; {len(dropped)} dropped at |corr| > {MAX_CORR}")

    d = pd.DataFrame([{"dropped": c, "iv": iv[c], "kept_instead": k, "abs_corr": r}
                      for c, (k, r) in dropped.items()]).sort_values("iv", ascending=False)
    print(d.round(3).to_string(index=False))
    d.round(4).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_scorecard_dropped.csv"), index=False)

    res = pd.DataFrame([evaluate("top 15 by IV", plain, num, Xtr, Xte, ytr, yte),
                        evaluate(f"filtered (|corr| <= {MAX_CORR})", filt, num, Xtr, Xte, ytr, yte)])
    print(res.round(4).to_string(index=False))
    res.round(4).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_scorecard_filter.csv"), index=False)
    ci = rank_ci_table(yte, fit_predict(filt, num, Xtr, Xte, ytr),
                       fit_predict(plain, num, Xtr, Xte, ytr), ("filtered", "plain"))
    print(ci.round(4).to_string(index=False))
    ci.round(4).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_scorecard_filter_ci.csv"), index=False)
    sweep = pd.DataFrame([
        {"max_corr": t, **evaluate(f"|corr| <= {t}", cols, num, Xtr, Xte, ytr, yte)}
        for t, cols in filter_sweep(W, iv, THRESHOLDS, MAX_VARS).items()]).drop(columns="scorecard")
    print(sweep.round(4).to_string(index=False))
    sweep.round(4).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_scorecard_thresholds.csv"), index=False)
    print("in the filtered scorecard, not in the plain one:", sorted(set(filt) - set(plain)))
    print("in the plain scorecard, not in the filtered one:", sorted(set(plain) - set(filt)))


if __name__ == "__main__":
    main()
