import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ifrs9"))
from plot_satellite import fitted_vs_actual, render_svg, rmse_by_regime  # noqa: E402
from satellite import COVID_WINDOW  # noqa: E402
from test_satellite import synthetic_panel  # noqa: E402

NS = "{http://www.w3.org/2000/svg}"


def test_fitted_tracks_actual_on_simulated_data():
    df = fitted_vs_actual(synthetic_panel())
    assert list(df.columns) == ["actual", "fitted"]
    assert np.isfinite(df.to_numpy()).all()
    assert rmse_by_regime(df)["outside"] < 0.25  # noise sd 0.03 on the logit, rate about 6%


def test_rmse_splits_by_covid_window():
    idx = pd.period_range("2019Q1", "2022Q4", freq="Q")
    df = pd.DataFrame({"actual": 2.0, "fitted": 2.0}, index=idx)
    df.loc[(df.index >= COVID_WINDOW[0]) & (df.index <= COVID_WINDOW[1]), "fitted"] = 3.0
    r = rmse_by_regime(df)
    assert r["outside"] == pytest.approx(0.0) and r["covid"] == pytest.approx(1.0)


def test_svg_is_valid_and_has_two_lines_and_shading():
    root = ET.fromstring(render_svg(fitted_vs_actual(synthetic_panel(n=160))))
    assert len(list(root.iter(f"{NS}path"))) == 2
    assert any(r.get("fill") == "#eee" for r in root.iter(f"{NS}rect"))
