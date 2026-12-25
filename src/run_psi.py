"""Population stability index of the scorecard's points on Home Credit.

    python src/run_psi.py

Scorecard fitted on the 2018-2019 training loans (same variables rule as run_scorecard.py). PSI of the
points is then measured for (a) the 2020 loans, (b) a random hold-out, and (c) the 2020 loans after a
deliberate drop of EXT_SOURCE_2 by SHIFTS standard deviations, to show what a real shift looks like.
The mirror's dates are synthetic (see README), so (a) and (b) are expected to be near zero.
It also computes the PSI of each scorecard input variable for the 2020 loans and for the shifted loans, to
show that the variable-level index localises the shift the score-level index only hints at.
Output: outputs/tables/home_credit_psi.csv, outputs/tables/home_credit_psi_variables.csv.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from config import OUTPUT_TABLES  # noqa: E402
from data_home_credit import DATE_COL, ID_COL, TARGET_COL, load_application, load_table  # noqa: E402
from features_history import (BUREAU_COLS, HISTORY_FEATURES, PREV_COLS,  # noqa: E402
                              add_history_features, bureau_aggregates, previous_aggregates)
from features_home_credit import CATEGORICAL, NUMERIC, build_features  # noqa: E402
from out_of_time import time_split  # noqa: E402
from psi import psi, psi_by_variable, psi_table, verdict  # noqa: E402
from run_scorecard import MAX_VARS, MIN_IV  # noqa: E402
from scorecard import Scorecard, WoEBinner  # noqa: E402

SHIFTS = (0.25, 0.5, 1.0)
VAR = "EXT_SOURCE_2"


def main():
    df = load_application("application_train")
    X_app, y = build_features(df), df[TARGET_COL]
    X = add_history_features(
        X_app, df[ID_COL],
        bureau_aggregates(load_table("bureau", BUREAU_COLS)),
        previous_aggregates(load_table("previous_application", PREV_COLS)))
    tr, te = time_split(pd.to_datetime(df[DATE_COL]), "2020-01-01")
    Xtr, Xte, ytr = X.loc[tr], X.loc[te], y.loc[tr]

    num = [c for c in NUMERIC + HISTORY_FEATURES if c in X.columns]
    iv = WoEBinner(num, CATEGORICAL).fit(Xtr, ytr).iv_
    keep = iv[iv >= MIN_IV].head(MAX_VARS).index.tolist()
    binner = WoEBinner([c for c in keep if c in num], [c for c in keep if c in CATEGORICAL])
    sc = Scorecard(binner, pdo=20, base_score=600, base_odds=50).fit(Xtr, ytr)

    ref = sc.score(Xtr)
    rows = [{"comparison": "2020 loans vs 2018-2019", "psi": psi(ref, sc.score(Xte))}]
    half = Xtr.sample(frac=0.5, random_state=0)
    rows.append({"comparison": "random half of the training loans vs the rest",
                 "psi": psi(sc.score(Xtr.drop(half.index)), sc.score(half))})
    sd = Xtr[VAR].std()
    for k in SHIFTS:
        Xs = Xte.copy()
        Xs[VAR] = Xs[VAR] - k * sd
        rows.append({"comparison": f"2020 loans with {VAR} lowered by {k} sd", "psi": psi(ref, sc.score(Xs))})
    out = pd.DataFrame(rows)
    out["verdict"] = out["psi"].map(verdict)
    print(out.round(4).to_string(index=False))
    print("\nBands for the 2020 loans:\n", psi_table(ref, sc.score(Xte)).round(4).to_string(index=False))
    out.round(5).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_psi.csv"), index=False)

    Xs = Xte.copy()
    Xs[VAR] = Xs[VAR] - 1.0 * sd
    v = psi_by_variable(Xtr, Xte, keep).rename(columns={"psi": "psi_2020", "verdict": "verdict_2020"})
    vs = psi_by_variable(Xtr, Xs, keep).rename(columns={"psi": "psi_shifted", "verdict": "verdict_shifted"})
    var_out = v.merge(vs, on="variable").sort_values("psi_shifted", ascending=False, ignore_index=True)
    print(f"\nPSI per scorecard variable, 2020 loans and 2020 loans with {VAR} lowered by 1 sd:\n",
          var_out.round(4).head(8).to_string(index=False))
    var_out.round(5).to_csv(os.path.join(OUTPUT_TABLES, "home_credit_psi_variables.csv"), index=False)


if __name__ == "__main__":
    main()
