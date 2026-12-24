import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cost_threshold import (cost_table, empirical_threshold,  # noqa: E402
                            expected_cost, theoretical_threshold)


def test_theoretical_threshold_closed_form():
    assert theoretical_threshold(1) == 0.5
    assert theoretical_threshold(4) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        theoretical_threshold(0)


def test_expected_cost_hand_computed():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.1, 0.05])
    # threshold 0.5 rejects applicants 0 and 1: one false positive (cost 1), one missed default (cost 3)
    assert expected_cost(y, p, 0.5, 3) == pytest.approx((3 * 1 + 1) / 4)
    assert expected_cost(y, p, 1.0, 3) == pytest.approx(3 * 2 / 4)     # reject nobody: both defaults cost
    assert expected_cost(y, p, 0.0, 3) == pytest.approx(2 / 4)         # reject everybody: both goods cost


def test_empirical_threshold_matches_theory_for_calibrated_pds():
    rng = np.random.default_rng(0)
    p = rng.beta(1, 9, size=200_000)                  # mean PD 10%
    y = (rng.random(p.size) < p).astype(int)           # outcomes drawn from the PDs: calibrated
    for r in (2, 4):
        assert empirical_threshold(y, p, r) == pytest.approx(theoretical_threshold(r), abs=0.02)


def test_cost_table_beats_both_trivial_policies_when_pds_separate_classes():
    rng = np.random.default_rng(1)
    p = rng.beta(1, 9, size=50_000)
    y = (rng.random(p.size) < p).astype(int)
    tab = cost_table(y, p, y, p, [4])
    row = tab.iloc[0]
    assert row["cost_at_empirical"] < min(row["cost_accept_all"], row["cost_reject_all"])
    assert row["cost_at_empirical"] <= row["cost_at_theory"] + 1e-3
    assert 0 < row["reject_rate"] < 0.5 and 0 < row["defaults_caught"] <= 1
