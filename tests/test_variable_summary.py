import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from variable_summary import variable_summary  # noqa: E402


@pytest.fixture
def points():
    rows = [
        ("A", "(-inf, 1]", 50, 0.20, 20.0), ("A", "(1, 2]", 30, 0.10, 30.0),
        ("A", "(2, inf]", 10, 0.05, 40.0), ("A", "missing", 10, 0.30, 15.0),
        ("B", "x", 60, 0.08, 33.0), ("B", "y", 40, 0.09, 31.0),
        ("C", "(-inf, 1]", 70, 0.04, 36.0), ("C", "(1, inf]", 30, 0.10, 30.0),
        ("D", "(-inf, 1]", 50, 0.07, 33.0), ("D", "(1, 2]", 30, 0.12, 31.0), ("D", "(2, inf]", 20, 0.08, 32.0),
    ]
    return pd.DataFrame(rows, columns=["variable", "bin", "loans", "bad_rate", "points"])


@pytest.fixture
def iv():
    return pd.Series({"A": 0.30, "B": 0.05, "C": 0.10, "D": 0.02})


def test_spread_missing_share_and_bins(points, iv):
    s = variable_summary(points, iv)
    assert s.loc["A", "points_spread"] == pytest.approx(25.0)
    assert s.loc["A", "missing_share_%"] == pytest.approx(10.0)
    assert s.loc["A", "bins"] == 4
    assert s.loc["B", "missing_share_%"] == 0.0


def test_sorted_by_spread_and_ranks_can_disagree(points, iv):
    s = variable_summary(points, iv)
    assert list(s.index[:2]) == ["A", "C"]                 # spreads 25 and 6; D and B tie at 2
    assert s.loc["C", "iv_rank"] == 2 and s.loc["C", "points_rank"] == 2
    assert s.loc["D", "iv_rank"] == 4 and s.loc["B", "iv_rank"] == 3
    assert s.loc["D", "points_rank"] == s.loc["B", "points_rank"] == 3   # ties share the best rank


def test_direction_uses_numeric_bins_only(points, iv):
    s = variable_summary(points, iv)
    assert s.loc["A", "direction"] == "falls"      # the missing bin (0.30) is ignored
    assert s.loc["C", "direction"] == "rises"
    assert s.loc["D", "direction"] == "mixed"
    assert s.loc["B", "direction"] == "categorical"
