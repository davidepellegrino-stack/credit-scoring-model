import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from importance import permutation_auc_drop


@pytest.fixture
def fitted():
    rng = np.random.default_rng(1)
    n = 4000
    X = pd.DataFrame({"signal": rng.normal(size=n), "twin": 0.0, "noise": rng.normal(size=n)})
    X["twin"] = X["signal"] + rng.normal(scale=0.05, size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * X["signal"]))).astype(int)
    return LogisticRegression().fit(X, y), X, y


def test_noise_column_costs_nothing_and_signal_costs_most(fitted):
    m, X, y = fitted
    out = permutation_auc_drop(m, X, y, {c: [c] for c in X}, n_repeats=3).set_index("variable")
    assert abs(out.loc["noise", "auc_drop"]) < 0.01
    assert out["auc_drop"].idxmax() in ("signal", "twin")


def test_joint_shuffle_loses_more_than_either_correlated_column_alone(fitted):
    m, X, y = fitted
    out = permutation_auc_drop(m, X, y, {"signal": ["signal"], "twin": ["twin"], "both": ["signal", "twin"]},
                               n_repeats=3).set_index("variable")
    assert out.loc["both", "auc_drop"] > max(out.loc["signal", "auc_drop"], out.loc["twin", "auc_drop"])
    assert out.loc["both", "n_columns"] == 2


def test_sorted_largest_drop_first_and_input_untouched(fitted):
    m, X, y = fitted
    before = X.copy()
    out = permutation_auc_drop(m, X, y, {c: [c] for c in X}, n_repeats=2)
    assert out["auc_drop"].is_monotonic_decreasing
    pd.testing.assert_frame_equal(X, before)


def test_unknown_column_is_named(fitted):
    m, X, y = fitted
    with pytest.raises(KeyError, match="ghost"):
        permutation_auc_drop(m, X, y, {"g": ["ghost"]})


def test_same_seed_same_result(fitted):
    m, X, y = fitted
    g = {"signal": ["signal"]}
    a = permutation_auc_drop(m, X, y, g, seed=3)
    b = permutation_auc_drop(m, X, y, g, seed=3)
    pd.testing.assert_frame_equal(a, b)
