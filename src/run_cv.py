"""Five-fold cross-validated AUC of the champion and the scorecard on Home Credit.

    python src/run_cv.py

Both models see the same folds. Everything that is learned from data (bins, variable
selection, the boosting rounds) is refitted inside each training fold.
Outputs: outputs/tables/home_credit_cv_folds.csv and home_credit_cv_summary.csv.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import CV_FOLDS, OUTPUT_TABLES, RANDOM_STATE  # noqa: E402
from cross_validation import cv_auc, summarise  # noqa: E402
from data_home_credit import ID_COL, TARGET_COL, load_application, load_table  # noqa: E402
from features_history import (BUREAU_COLS, HISTORY_FEATURES, PREV_COLS,  # noqa: E402
                              add_history_features, bureau_aggregates, previous_aggregates)
from features_home_credit import CATEGORICAL, NUMERIC, build_features  # noqa: E402
from run_home_credit import build_home_credit_pipelines  # noqa: E402
from run_scorecard import MAX_VARS, MIN_IV  # noqa: E402
from scorecard import Scorecard, WoEBinner  # noqa: E402


def main():
    df = load_application("application_train")
    y = df[TARGET_COL]
    X = add_history_features(
        build_features(df), df[ID_COL],
        bureau_aggregates(load_table("bureau", BUREAU_COLS)),
        previous_aggregates(load_table("previous_application", PREV_COLS)))
    num = [c for c in NUMERIC + HISTORY_FEATURES if c in X.columns]

    def champion(Xtr, ytr, Xte):
        model = build_home_credit_pipelines(num)["Gradient Boosting"].fit(Xtr, ytr)
        return model.predict_proba(Xte)[:, 1]

    def scorecard(Xtr, ytr, Xte):
        iv = WoEBinner(num, CATEGORICAL).fit(Xtr, ytr).iv_
        keep = iv[iv >= MIN_IV].head(MAX_VARS).index.tolist()
        binner = WoEBinner([c for c in keep if c in num], [c for c in keep if c in CATEGORICAL])
        return Scorecard(binner, pdo=20, base_score=600, base_odds=50).fit(Xtr, ytr).predict_proba(Xte)

    folds = cv_auc({"champion": champion, "scorecard": scorecard}, X, y, CV_FOLDS, RANDOM_STATE)
    folds["champion - scorecard"] = folds["champion"] - folds["scorecard"]
    summary = summarise(folds).rename_axis("model")
    print(folds.round(4).to_string())
    print(summary.round(4).to_string())
    os.makedirs(OUTPUT_TABLES, exist_ok=True)
    folds.round(4).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_cv_folds.csv"))
    summary.round(4).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_cv_summary.csv"))


if __name__ == "__main__":
    main()
