"""Five-fold CV of the plain and the correlation-filtered scorecard on Home Credit.

    python src/run_cv_scorecard_filter.py

run_scorecard_filter.py compares the two cards on one train/test split. Here both are
refitted on the same five stratified folds, and the IV ranking, the correlation filter
and the bins are all redone inside each training fold, so the gap also reflects which
loans chose the variables. Outputs: outputs/tables/home_credit_cv_filter_folds.csv
(AUC per fold, number of variables the two cards share) and home_credit_cv_filter_summary.csv.
"""
import os
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(__file__))
from config import CV_FOLDS, OUTPUT_TABLES, RANDOM_STATE  # noqa: E402
from cross_validation import summarise  # noqa: E402
from data_home_credit import ID_COL, TARGET_COL, load_application, load_table  # noqa: E402
from features_history import (BUREAU_COLS, HISTORY_FEATURES, PREV_COLS,  # noqa: E402
                              add_history_features, bureau_aggregates, previous_aggregates)
from features_home_credit import CATEGORICAL, NUMERIC, build_features  # noqa: E402
from metrics import gini  # noqa: E402
from run_scorecard import MAX_VARS, MIN_IV  # noqa: E402
from run_scorecard_filter import MAX_CORR  # noqa: E402
from scorecard import Scorecard, WoEBinner, select_variables  # noqa: E402


def fold_row(Xtr, ytr, Xte, yte, num):
    """AUC and Gini of both cards on one fold, plus how many variables they share."""
    plain, filt = select_variables(Xtr, ytr, num, CATEGORICAL, MIN_IV, MAX_VARS, MAX_CORR)
    out = {"shared_variables": len(set(plain) & set(filt))}
    for name, cols in (("plain", plain), ("filtered", filt)):
        binner = WoEBinner([c for c in cols if c in num], [c for c in cols if c in CATEGORICAL])
        p = Scorecard(binner, pdo=20, base_score=600, base_odds=50).fit(Xtr, ytr).predict_proba(Xte)
        out[f"auc_{name}"], out[f"gini_{name}"] = roc_auc_score(yte, p), gini(yte, p)
    out["auc_filtered - plain"] = out["auc_filtered"] - out["auc_plain"]
    out["gini_filtered - plain"] = out["gini_filtered"] - out["gini_plain"]
    return out


def main():
    df = load_application("application_train")
    y = df[TARGET_COL]
    X = add_history_features(
        build_features(df), df[ID_COL],
        bureau_aggregates(load_table("bureau", BUREAU_COLS)),
        previous_aggregates(load_table("previous_application", PREV_COLS)))
    num = [c for c in NUMERIC + HISTORY_FEATURES if c in X.columns]
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = [fold_row(X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], num) for tr, te in folds.split(X, y)]
    res = pd.DataFrame(rows, index=pd.RangeIndex(1, CV_FOLDS + 1, name="fold"))
    summary = summarise(res).rename_axis("measure")
    print(res.round(4).to_string())
    print(summary.round(4).to_string())
    os.makedirs(OUTPUT_TABLES, exist_ok=True)
    res.round(4).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_cv_filter_folds.csv"))
    summary.round(4).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_cv_filter_summary.csv"))


if __name__ == "__main__":
    main()
