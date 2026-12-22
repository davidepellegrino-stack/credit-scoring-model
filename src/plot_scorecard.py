"""README figure: points per bin for the scorecard variables that move the score most (stdlib only).

Usage: python src/plot_scorecard.py [home_credit_scorecard_points.csv] [out.svg]
The CSV is written by run_scorecard.py. One panel per variable; a bar is the points of one bin,
the label gives its points, its share of loans and its default rate in the training data.
"""
import csv
import os
import sys
from xml.sax.saxutils import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUMERIC_BIN = "("  # numeric bins look like "(0.2, 0.4]"; categories and "missing" do not


def read_rows(path):
    """{variable: [(bin, loans, bad_rate, points), ...]} in file order."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["variable"], []).append(
                (r["bin"], float(r["loans"]), float(r["bad_rate"]), float(r["points"])))
    return out


def points_range(bins):
    pts = [b[3] for b in bins]
    return max(pts) - min(pts)


def top_variables(rows, n=4):
    """The n variables with the widest spread of points, widest first."""
    return sorted(rows, key=lambda v: -points_range(rows[v]))[:n]


def bad_rate_trend(bins):
    """'falls' / 'rises' if the default rate is monotone over the numeric bins, else None.

    Missing and category bins are left out: only an ordered variable has a direction.
    """
    rates = [b[2] for b in bins if b[0].startswith(NUMERIC_BIN)]
    if len(rates) < 2:
        return None
    if all(a >= b for a, b in zip(rates, rates[1:])):
        return "falls"
    if all(a <= b for a, b in zip(rates, rates[1:])):
        return "rises"
    return None


def render_svg(rows, variables=None, width=900, row_h=22, bar_max=170):
    """Two columns of panels; bar length is proportional to the points (zero-based)."""
    variables = variables or top_variables(rows)
    top = max(b[3] for v in variables for b in rows[v])
    if top <= 0:
        raise ValueError("points must be positive")
    col_w = width / 2
    panels, y_end = [], 0
    for k, v in enumerate(variables):
        col = k % 2
        row_start = y_end if col == 0 else panels[-1][1]
        panels.append((v, row_start, col))
        if col == 1 or k == len(variables) - 1:
            y_end = row_start + 56 + row_h * max(len(rows[p[0]]) for p in panels[-(col + 1):])
    height = int(y_end + 40)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           'font-family="Helvetica,Arial,sans-serif" font-size="12">',
           f'<rect width="{width}" height="{height}" fill="#fff"/>',
           f'<text x="{width / 2:.0f}" y="26" font-size="17" font-weight="bold" text-anchor="middle">'
           'Scorecard points per bin, four variables with the widest spread</text>']
    total = {v: sum(b[1] for b in rows[v]) for v in variables}
    for v, y0, col in panels:
        x0 = col * col_w + 20
        trend = bad_rate_trend(rows[v])
        note = {"falls": " (default rate falls with the value)", "rises": " (default rate rises with the value)",
                None: ""}[trend]
        out.append(f'<text x="{x0:.0f}" y="{y0 + 54:.0f}" font-weight="bold">{escape(v)}'
                   f'<tspan font-weight="normal" fill="#555">{escape(note)}</tspan></text>')
        for i, (label, loans, bad, pts) in enumerate(rows[v]):
            y = y0 + 62 + row_h * i
            length = bar_max * pts / top
            out.append(f'<text x="{x0 + 100:.0f}" y="{y + 13}" text-anchor="end">{escape(label[:16])}</text>'
                       f'<rect x="{x0 + 106:.0f}" y="{y}" width="{length:.1f}" height="16" fill="#1f4e79"/>'
                       f'<text x="{x0 + 112 + length:.0f}" y="{y + 13}" fill="#333">{pts:.1f} pts · '
                       f'{100 * loans / total[v]:.0f}% · {100 * bad:.1f}%</text>')
    out.append(f'<text x="{width / 2:.0f}" y="{height - 12}" font-size="11" fill="#555" text-anchor="middle">'
               'Labels: points, share of loans, default rate (training loans). 600 points = 50:1 odds of good; 20 points double the odds</text>')
    return "\n".join(out + ["</svg>"]) + "\n"


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        ROOT, "outputs", "tables", "home_credit_scorecard_points.csv")
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "assets", "scorecard_points.svg")
    with open(dst, "w") as f:
        f.write(render_svg(read_rows(src)))
    print(f"wrote {dst}")
