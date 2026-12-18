import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from metrics import decile_table, gini, ks_statistic, paired_bootstrap, rank_ci_table


def test_perfect_and_random_scores():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    assert gini(y, y.astype(float)) == pytest.approx(1.0)
    assert ks_statistic(y, y.astype(float)) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    yr = rng.integers(0, 2, 20_000)
    pr = rng.random(20_000)
    assert abs(gini(yr, pr)) < 0.03
    assert ks_statistic(yr, pr) < 0.03


def test_gini_is_two_auc_minus_one():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = rng.random(500) + 0.3 * y
    assert gini(y, p) == pytest.approx(2 * roc_auc_score(y, p) - 1)


def test_ks_matches_direct_cdf_gap():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    p = rng.random(400) + 0.4 * y
    grid = np.unique(p)
    gap = max(abs((p[y == 1] <= t).mean() - (p[y == 0] <= t).mean()) for t in grid)
    assert ks_statistic(y, p) == pytest.approx(gap)


def test_decile_table_structure():
    rng = np.random.default_rng(3)
    y = (rng.random(1_003) < 0.1).astype(int)
    p = rng.random(1_003) * 0.5 + 0.5 * y
    t = decile_table(y, p)
    assert len(t) == 10 and t["loans"].sum() == 1_003
    assert t["defaults"].sum() == y.sum()
    assert t["cum_default_share"].iloc[-1] == pytest.approx(1.0)
    assert t["cum_lift"].iloc[-1] == pytest.approx(1.0)
    assert t["lift"].iloc[0] > t["lift"].iloc[-1]
    # weighted mean of bin lifts is 1
    assert np.average(t["lift"], weights=t["loans"]) == pytest.approx(1.0)


def test_decile_table_riskiest_first_and_errors():
    y = np.array([1] * 5 + [0] * 95)
    p = np.linspace(1, 0, 100)
    t = decile_table(y, p)
    assert t["defaults"].iloc[0] == 5 and t["cum_default_share"].iloc[0] == 1.0
    with pytest.raises(ValueError):
        decile_table(np.zeros(100), p)
    with pytest.raises(ValueError):
        decile_table(y[:5], p[:5])


def _two_scores(n=3000):
    rng = np.random.default_rng(3)
    y = (rng.random(n) < 0.1).astype(int)
    strong = y * 1.5 + rng.normal(size=n)
    weak = y * 0.5 + rng.normal(size=n)
    return y, strong, weak


@pytest.mark.parametrize("metric", [gini, ks_statistic])
def test_paired_bootstrap_brackets_the_estimates_and_detects_a_real_gap(metric):
    y, strong, weak = _two_scores()
    out = paired_bootstrap(y, strong, weak, metric, n_boot=200)
    assert out.loc["a", "estimate"] == pytest.approx(metric(y, strong))
    assert out.loc["a - b", "estimate"] == pytest.approx(metric(y, strong) - metric(y, weak))
    assert (out["low"] <= out["estimate"]).all() and (out["estimate"] <= out["high"]).all()
    assert out.loc["a - b", "low"] > 0


def test_paired_bootstrap_of_identical_scores_has_a_zero_width_gap():
    y, strong, _ = _two_scores(500)
    gap = paired_bootstrap(y, strong, strong, gini, n_boot=50).loc["a - b"]
    assert (gap == 0).all()


def test_paired_bootstrap_needs_both_classes():
    with pytest.raises(ValueError):
        paired_bootstrap(np.zeros(10), np.arange(10), np.arange(10), gini)


def test_rank_ci_table_layout_and_gap_labels():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 600)
    strong, weak = rng.random(600) + 0.8 * y, rng.random(600) + 0.2 * y
    t = rank_ci_table(y, strong, weak, ("strong", "weak"), n_boot=50)
    assert list(t.columns) == ["metric", "model", "estimate", "low", "high"]
    assert list(t["model"]) == ["strong", "weak", "strong - weak"] * 2
    assert list(t["metric"]) == ["Gini"] * 3 + ["KS"] * 3
    gap = t[(t["metric"] == "Gini") & (t["model"] == "strong - weak")].iloc[0]
    assert gap["estimate"] == pytest.approx(gini(y, strong) - gini(y, weak))
    assert gap["low"] > 0
