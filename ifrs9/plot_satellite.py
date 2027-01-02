"""README figure: fitted vs actual card charge-off rate of the macro satellite model (standard library SVG).

The fitted line is the in-sample one-step prediction (actual lagged rate plus this quarter's macro
drivers) from the model estimated without the COVID window. COVID quarters are shaded and are
predicted with the same coefficients, so the chart shows where the model does not explain losses.

Usage: python ifrs9/plot_satellite.py [out.svg]   (downloads / reads the FRED cache like run_satellite.py)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from satellite import COVID_WINDOW, build_dataset, fit, inv_logit, predict_one_step  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fitted_vs_actual(panel):
    """DataFrame (index = quarter) with actual and fitted charge-off rates in percent.

    The model is fitted on the estimation sample (COVID window excluded) and applied to every
    quarter with a complete row, COVID quarters included.
    """
    res = fit(build_dataset(panel))
    full = build_dataset(panel, exclude=None)
    fitted = [float(inv_logit(predict_one_step(res, full.loc[q]))) for q in full.index]
    return pd.DataFrame({"actual": inv_logit(full["y"].to_numpy()), "fitted": fitted}, index=full.index)


def rmse_by_regime(df, window=COVID_WINDOW):
    """RMSE in percentage points outside and inside the COVID window."""
    inside = (df.index >= window[0]) & (df.index <= window[1])
    err = df["actual"] - df["fitted"]
    return {"outside": float(np.sqrt((err[~inside] ** 2).mean())),
            "covid": float(np.sqrt((err[inside] ** 2).mean())) if inside.any() else float("nan")}


def _path(xs, ys):
    return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def render_svg(df, window=COVID_WINDOW, width=800, height=380):
    """Actual (dark) and fitted (light, dashed) rate against the quarter, COVID window shaded."""
    left, right, top, bottom = 60, 24, 64, 48
    n = len(df)
    ymax = float(np.ceil(max(df["actual"].max(), df["fitted"].max())))
    px = lambda i: left + (width - left - right) * i / max(n - 1, 1)  # noqa: E731
    py = lambda v: top + (height - top - bottom) * (1 - v / ymax)  # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           'font-family="Helvetica,Arial,sans-serif" font-size="12">',
           f'<rect width="{width}" height="{height}" fill="#fff"/>',
           f'<text x="{width / 2:.0f}" y="26" font-size="17" font-weight="bold" text-anchor="middle">'
           'Satellite model: card charge-off rate, actual vs fitted (%)</text>',
           f'<text x="{width / 2:.0f}" y="46" text-anchor="middle" fill="#555" font-size="11">'
           'US banks, quarterly; fitted = one-step prediction from the model estimated without the shaded COVID window</text>']
    idx = list(df.index)
    inside = [i for i, q in enumerate(idx) if window[0] <= q <= window[1]]
    if inside:
        x0, x1 = px(inside[0]) - 2, px(inside[-1]) + 2
        out.append(f'<rect x="{x0:.1f}" y="{top}" width="{x1 - x0:.1f}" height="{height - top - bottom}" fill="#eee"/>')
    for v in range(0, int(ymax) + 1):
        y = py(v)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#ddd"/>'
                   f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{v}</text>')
    for i, q in enumerate(idx):
        if q.quarter == 1 and q.year % 5 == 0:
            out.append(f'<text x="{px(i):.1f}" y="{height - bottom + 18}" text-anchor="middle">{q.year}</text>')
    xs = [px(i) for i in range(n)]
    out.append(f'<path d="{_path(xs, [py(v) for v in df["actual"]])}" fill="none" stroke="#1f4e79" stroke-width="2"/>')
    out.append(f'<path d="{_path(xs, [py(v) for v in df["fitted"]])}" fill="none" stroke="#d9822b" '
               'stroke-width="1.6" stroke-dasharray="5,3"/>')
    r = rmse_by_regime(df, window)
    ly = height - 12
    out.append(f'<line x1="{left}" y1="{ly - 4}" x2="{left + 24}" y2="{ly - 4}" stroke="#1f4e79" stroke-width="2"/>'
               f'<text x="{left + 30}" y="{ly}">actual</text>'
               f'<line x1="{left + 90}" y1="{ly - 4}" x2="{left + 114}" y2="{ly - 4}" stroke="#d9822b" '
               'stroke-width="1.6" stroke-dasharray="5,3"/>'
               f'<text x="{left + 120}" y="{ly}">fitted</text>'
               f'<text x="{width - right}" y="{ly}" text-anchor="end" fill="#555">'
               f'RMSE outside COVID {r["outside"]:.2f} pp; inside {r["covid"]:.2f} pp</text>')
    return "\n".join(out + ["</svg>"]) + "\n"


if __name__ == "__main__":
    from fred import load_macro_panel
    dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "assets", "satellite_fit.svg")
    df = fitted_vs_actual(load_macro_panel())
    with open(dst, "w") as f:
        f.write(render_svg(df))
    print(f"wrote {dst}: {len(df)} quarters, {df.index.min()} to {df.index.max()}, RMSE {rmse_by_regime(df)}")
