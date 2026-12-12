"""Bootstrap intervals for the Gini and KS of the champion and the scorecard.

    python src/run_rank_ci.py

Both models are fitted on the same training split as in run_home_credit.py and
run_scorecard.py and compared on the same resampled test loans.
"""
import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from config import OUTPUT_TABLES, RANDOM_STATE, TEST_SIZE  # noqa: E402
from data_home_credit import ID_COL, TARGET_COL, load_application, load_table  # noqa: E402
from features_history import (BUREAU_COLS, HISTORY_FEATURES, PREV_COLS,  # noqa: E402
                              add_history_features, bureau_aggregates, previous_aggregates)
from features_home_credit import CATEGORICAL, NUMERIC, build_features  # noqa: E402
from metrics import gini, ks_statistic, paired_bootstrap  # noqa: E402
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
    idx_tr, idx_te = train_test_split(
        X.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    Xtr, Xte, ytr, yte = X.loc[idx_tr], X.loc[idx_te], y.loc[idx_tr], y.loc[idx_te]

    num = [c for c in NUMERIC + HISTORY_FEATURES if c in X.columns]
    champion = build_home_credit_pipelines(num)["Gradient Boosting"].fit(Xtr, ytr)
    p_champion = champion.predict_proba(Xte)[:, 1]

    iv = WoEBinner(num, CATEGORICAL).fit(Xtr, ytr).iv_
    keep = iv[iv >= MIN_IV].head(MAX_VARS).index.tolist()
    binner = WoEBinner([c for c in keep if c in num], [c for c in keep if c in CATEGORICAL])
    scorecard = Scorecard(binner, pdo=20, base_score=600, base_odds=50).fit(Xtr, ytr)
    p_scorecard = scorecard.predict_proba(Xte)

    tables = []
    for name, metric in (("Gini", gini), ("KS", ks_statistic)):
        t = paired_bootstrap(yte, p_champion, p_scorecard, metric)
        t.index = ["champion", "scorecard", "champion - scorecard"]
        tables.append(t.rename_axis("model").reset_index().assign(metric=name))
    out = pd.concat(tables, ignore_index=True)[["metric", "model", "estimate", "low", "high"]]
    print(out.round(4).to_string(index=False))
    os.makedirs(OUTPUT_TABLES, exist_ok=True)
    out.round(4).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_rank_ci.csv"), index=False)


if __name__ == "__main__":
    main()
