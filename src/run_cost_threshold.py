"""Cut-off by expected cost for the WoE scorecard on Home Credit.

    python src/run_cost_threshold.py

Scorecard fitted on the training loans (same split and variables as run_scorecard.py); the cut-off is
chosen on the training PDs and its cost is measured on the held-out test loans.
Output: outputs/tables/home_credit_cost_threshold.csv.
"""
import os
import sys

from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from config import OUTPUT_TABLES, RANDOM_STATE, TEST_SIZE  # noqa: E402
from cost_threshold import cost_table  # noqa: E402
from data_home_credit import ID_COL, TARGET_COL, load_application, load_table  # noqa: E402
from features_history import (BUREAU_COLS, HISTORY_FEATURES, PREV_COLS,  # noqa: E402
                              add_history_features, bureau_aggregates, previous_aggregates)
from features_home_credit import CATEGORICAL, NUMERIC, build_features  # noqa: E402
from run_scorecard import MAX_VARS, MIN_IV  # noqa: E402
from scorecard import Scorecard, WoEBinner  # noqa: E402

RATIOS = [1, 2, 3, 4, 5, 8]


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
    iv = WoEBinner(num, CATEGORICAL).fit(Xtr, ytr).iv_
    keep = iv[iv >= MIN_IV].head(MAX_VARS).index.tolist()
    binner = WoEBinner([c for c in keep if c in num], [c for c in keep if c in CATEGORICAL])
    sc = Scorecard(binner, pdo=20, base_score=600, base_odds=50).fit(Xtr, ytr)

    tab = cost_table(ytr, sc.predict_proba(Xtr), yte, sc.predict_proba(Xte), RATIOS)
    print(f"Test default rate {yte.mean():.4f}; costs in units of one lost good applicant per applicant\n")
    print(tab.round(4).to_string(index=False))
    tab.round(5).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_cost_threshold.csv"), index=False)


if __name__ == "__main__":
    main()
