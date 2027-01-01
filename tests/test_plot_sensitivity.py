import os
import sys
import xml.etree.ElementTree as ET

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ifrs9"))
from plot_sensitivity import read_changes, render_svg, spans  # noqa: E402

CH = {"LGD": [-15.0, 15.0], "macro": [5.0, 10.0], "SICR": [0.0]}
NS = "{http://www.w3.org/2000/svg}"


def test_rows_sorted_widest_first_and_include_zero():
    assert spans(CH) == [("LGD", -15.0, 15.0), ("macro", 0.0, 10.0), ("SICR", 0.0, 0.0)]


def test_bar_widths_are_proportional_to_the_change():
    root = ET.fromstring(render_svg(CH))
    w = [float(r.get("width")) for r in root.iter(f"{NS}rect") if r.get("height") == "24"]
    # reach 15 -> 220 px half width: LGD down 220, LGD up 220, macro up 146.67; SICR draws nothing
    assert w == pytest.approx([220.0, 220.0, 220.0 * 10 / 15], abs=0.06)


def test_labels_are_written():
    text = render_svg(CH)
    assert "-15.0%" in text and "+10.0%" in text and "LGD 55% / 75%" in text


def test_csv_round_trip_skips_base(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("case,group,change_vs_base_%\nbase case,base,0.0\nLGD 55%,LGD,-15.0\nLGD 75%,LGD,15.0\n")
    assert read_changes(p) == {"LGD": [-15.0, 15.0]}


def test_rejects_all_zero_changes():
    with pytest.raises(ValueError):
        render_svg({"SICR": [0.0]})
