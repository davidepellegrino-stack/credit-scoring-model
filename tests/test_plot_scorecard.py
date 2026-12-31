import os
import sys
import xml.etree.ElementTree as ET

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from plot_scorecard import bad_rate_trend, other_variables, read_rows, render_svg, top_variables  # noqa: E402

CSV = """variable,bin,loans,bad_rate,woe,points
A,"(-inf, 1]",50,0.20,-0.5,20.0
A,"(1, 2]",30,0.10,0.2,30.0
A,"(2, inf]",20,0.05,0.9,40.0
A,missing,10,0.30,-0.9,15.0
B,x,60,0.08,0.1,33.0
B,y,40,0.09,0.0,31.0
C,"(-inf, 1]",70,0.04,0.5,36.0
C,"(1, inf]",30,0.10,-0.2,30.0
"""
NS = "{http://www.w3.org/2000/svg}"


@pytest.fixture
def rows(tmp_path):
    p = tmp_path / "pts.csv"
    p.write_text(CSV)
    return read_rows(p)


def test_read_rows_keeps_bin_order(rows):
    assert [b[0] for b in rows["A"]] == ["(-inf, 1]", "(1, 2]", "(2, inf]", "missing"]
    assert rows["B"][0] == ("x", 60.0, 0.08, 33.0)


def test_top_variables_ranks_by_spread_of_points(rows):
    assert top_variables(rows, 3) == ["A", "C", "B"]    # spreads 25, 6 and 2 points
    assert top_variables(rows, 1) == ["A"]


def test_trend_ignores_missing_and_categories(rows):
    assert bad_rate_trend(rows["A"]) == "falls"      # the 30% missing bin does not count
    assert bad_rate_trend(rows["C"]) == "rises"
    assert bad_rate_trend(rows["B"]) is None         # categories have no direction


def test_trend_is_none_when_not_monotone():
    bins = [("(0, 1]", 1, 0.1, 1), ("(1, 2]", 1, 0.3, 1), ("(2, 3]", 1, 0.2, 1)]
    assert bad_rate_trend(bins) is None


def test_bar_lengths_are_proportional_to_points(rows):
    root = ET.fromstring(render_svg(rows, ["A"]))
    w = [float(r.get("width")) for r in root.iter(f"{NS}rect") if r.get("height") == "16"]
    assert w == pytest.approx([170 * x / 40 for x in (20, 30, 40, 15)], abs=0.1)   # drawn to 0.1 px


def test_labels_are_written(rows):
    text = render_svg(rows, ["A", "C"])
    assert "30.0 pts" in text and "default rate falls" in text


def test_rejects_non_positive_points():
    with pytest.raises(ValueError):
        render_svg({"A": [("x", 1, 0.1, -1.0)]}, ["A"])


def test_other_variables_are_the_complement_in_spread_order(rows):
    assert other_variables(rows, 1) == ["C", "B"]
    assert other_variables(rows, 3) == []


def test_scale_top_shares_one_scale_between_figures(rows):
    root = ET.fromstring(render_svg(rows, ["C"], scale_top=40, title="rest"))
    w = [float(r.get("width")) for r in root.iter(f"{NS}rect") if r.get("height") == "16"]
    assert w == pytest.approx([170 * 36 / 40, 170 * 30 / 40], abs=0.1)
    assert "rest" in ET.tostring(root, encoding="unicode")
