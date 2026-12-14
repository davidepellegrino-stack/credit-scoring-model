import numpy as np
import pandas as pd
import pytest

from cross_validation import cv_auc, summarise


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=3000)})
    y = pd.Series((rng.random(3000) < 1 / (1 + np.exp(2 - X["x"]))).astype(int))
    return X, y


def test_every_loan_is_tested_once_and_never_trained_on_in_that_fold(data):
    X, y = data
    seen = []

    def spy(Xtr, ytr, Xte):
        assert not set(Xtr.index) & set(Xte.index)
        assert (Xtr.index == ytr.index).all()
        seen.extend(Xte.index)
        return Xte["x"].to_numpy()

    cv_auc({"spy": spy}, X, y, n_splits=4)
    assert sorted(seen) == list(X.index)


def test_models_share_folds_and_known_scores(data):
    X, y = data
    signal = lambda Xtr, ytr, Xte: Xte["x"].to_numpy()  # noqa: E731
    folds = cv_auc({"signal": signal, "reversed": lambda *a: -signal(*a), "flat": lambda *a: np.zeros(len(a[2]))},
                   X, y)
    assert list(folds.index) == [1, 2, 3, 4, 5]
    assert np.allclose(folds["signal"] + folds["reversed"], 1.0)
    assert np.allclose(folds["flat"], 0.5)
    assert (folds["signal"] > 0.65).all()


def test_summarise_hand_values():
    s = summarise(pd.DataFrame({"a": [0.70, 0.72, 0.74]}))
    assert s.loc["a"].tolist() == pytest.approx([0.72, 0.02, 0.70, 0.74])
