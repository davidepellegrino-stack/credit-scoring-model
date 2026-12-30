"""Permutation importance of the champion (gradient boosting with history) on the Home Credit test set.

    python src/run_importance.py

Same split and model as run_home_credit.py. Every feature is shuffled alone (5 repeats), then
three groups are shuffled jointly: the external scores (raw and derived), the bureau features and the previous-
application features. Output: outputs/tables/home_credit_importance.csv (single features and
groups, largest AUC drop first).
"""
import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from config import OUTPUT_TABLES, RANDOM_STATE, TEST_SIZE  # noqa: E402
from data_home_credit import ID_COL, TARGET_COL, load_application, load_table  # noqa: E402
from features_history import (BUREAU_COLS, BUREAU_FEATURES, HISTORY_FEATURES, PREV_COLS,  # noqa: E402
                              PREV_FEATURES, add_history_features, bureau_aggregates,
                              previous_aggregates)
from features_home_credit import CATEGORICAL, NUMERIC, build_features  # noqa: E402
from importance import permutation_auc_drop  # noqa: E402
from run_home_credit import build_home_credit_pipelines  # noqa: E402

# the three raw scores and the four features built from them: shuffling only the raw three would
# leave ext_source_mean (the single most important column) intact and understate the group
EXTERNAL = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "ext_source_mean", "ext_source_min",
            "ext_source_prod", "ext_source_n_missing"]


def main():
    df = load_application("application_train")
    y = df[TARGET_COL]
    X = add_history_features(
        build_features(df), df[ID_COL],
        bureau_aggregates(load_table("bureau", BUREAU_COLS)),
        previous_aggregates(load_table("previous_application", PREV_COLS)))
    num = NUMERIC + HISTORY_FEATURES
    idx_tr, idx_te = train_test_split(X.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    model = build_home_credit_pipelines(num)["Gradient Boosting"].fit(X.loc[idx_tr], y.loc[idx_tr])

    cols = [c for c in num + CATEGORICAL if c in X.columns]
    groups = {c: [c] for c in cols}
    groups["[group] external scores"] = EXTERNAL
    groups["[group] bureau features"] = [c for c in BUREAU_FEATURES if c in X.columns]
    groups["[group] previous-application features"] = [c for c in PREV_FEATURES if c in X.columns]
    res = permutation_auc_drop(model, X.loc[idx_te], y.loc[idx_te], groups, n_repeats=5, seed=RANDOM_STATE)
    os.makedirs(OUTPUT_TABLES, exist_ok=True)
    res.round(5).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_importance.csv"), index=False)
    pd.set_option("display.width", 140)
    print(f"baseline test AUC {res['baseline_auc'].iloc[0]:.4f}")
    print(res.head(20).round(4).to_string(index=False))
    print(res[res["variable"].str.startswith("[group]")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
