import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from psi import band_edges, psi, psi_table, verdict  # noqa: E402


def test_identical_samples_have_zero_psi():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-12)


def test_psi_matches_hand_computation_on_two_bands():
    ref = np.array([0.0] * 50 + [1.0] * 50)
    new = np.array([0.0] * 30 + [1.0] * 70)
    expected = (0.3 - 0.5) * np.log(0.3 / 0.5) + (0.7 - 0.5) * np.log(0.7 / 0.5)
    assert psi(ref, new, n_bands=2) == pytest.approx(expected)


def test_psi_is_symmetric_in_form_and_grows_with_the_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=20000)
    small, large = psi(ref, rng.normal(0.1, 1, 20000)), psi(ref, rng.normal(0.5, 1, 20000))
    assert 0 <= small < 0.05 < 0.10 < large
    assert verdict(small) == "stable" and verdict(0.15) == "some shift" and verdict(0.4) == "significant shift"


def test_bands_hold_equal_reference_shares_and_empty_band_stays_finite():
    ref = np.random.default_rng(2).uniform(size=10000)
    t = psi_table(ref, np.full(500, 5.0))              # every new loan above the top edge
    assert np.allclose(t["reference_share"], 0.1, atol=0.01)
    assert np.isfinite(t["psi"]).all() and t["psi"].sum() > 1
    assert len(band_edges(np.zeros(100))) == 1         # constant score collapses to one edge
