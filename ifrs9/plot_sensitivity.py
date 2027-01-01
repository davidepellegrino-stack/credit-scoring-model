"""README figure: tornado chart of the ECL sensitivity table as a small SVG (standard library only).

Each driver is one row: the bar runs from its lowest to its highest change in ECL versus the base case,
so the longest bar is the assumption that matters most. Drivers whose cases all leave ECL unchanged
(e.g. SICR 1.5x alone) still get a row, with a zero-length bar.

Usage: python ifrs9/plot_sensitivity.py [ecl_sensitivity.csv] [out.svg]   (the CSV is written by run_sensitivity.py)
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = {"macro": "Unemployment +1 / +2 pp", "SICR": "SICR ratio 1.5x / 1.25x", "LGD": "LGD 55% / 75%",
          "discount": "Discount rate 20% / 10%", "weights": "Scenario weights (100/0/0 to 30/40/30)"}
COLOUR = {"down": "#9dbbd9", "up": "#1f4e79"}


def read_changes(path):
    """{driver: [change in % vs base, ...]} from the sensitivity CSV, base case excluded."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["group"] != "base":
                out.setdefault(r["group"], []).append(float(r["change_vs_base_%"]))
    return out


def spans(changes):
    """[(driver, low, high)] sorted by width, widest first; low <= 0 <= high because the base case is zero."""
    rows = [(k, min(v + [0.0]), max(v + [0.0])) for k, v in changes.items()]
    return sorted(rows, key=lambda r: r[2] - r[1], reverse=True)


def render_svg(changes, width=800, row_h=46, x0=290, plot_w=440):
    """Horizontal bars around a zero line; bar lengths are proportional to the % change in ECL."""
    rows = spans(changes)
    reach = max(max(-lo, hi) for _, lo, hi in rows)
    if reach <= 0:
        raise ValueError("at least one case must move ECL")
    scale = (plot_w / 2) / reach
    mid = x0 + plot_w / 2
    top = 70
    height = top + row_h * len(rows) + 50
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
           'font-family="Helvetica,Arial,sans-serif" font-size="13">',
           f'<rect width="{width}" height="{height}" fill="#fff"/>',
           f'<text x="{width / 2:.0f}" y="28" font-size="17" font-weight="bold" text-anchor="middle">'
           'What moves the IFRS 9 ECL: change vs base case (%)</text>',
           f'<text x="{mid:.1f}" y="52" text-anchor="middle" fill="#555" font-size="11">'
           'base case = 0; each bar spans the lowest to the highest case of one assumption</text>']
    for i, (key, lo, hi) in enumerate(rows):
        y = top + row_h * i
        out.append(f'<text x="{x0 - 12}" y="{y + 24}" text-anchor="end">{LABELS.get(key, key)}</text>')
        if lo < 0:
            out.append(f'<rect x="{mid + lo * scale:.1f}" y="{y + 8}" width="{-lo * scale:.1f}" height="24" '
                       f'fill="{COLOUR["down"]}"/>'
                       f'<text x="{mid + lo * scale - 6:.1f}" y="{y + 25}" text-anchor="end">{lo:+.1f}%</text>')
        if hi > 0:
            out.append(f'<rect x="{mid:.1f}" y="{y + 8}" width="{hi * scale:.1f}" height="24" '
                       f'fill="{COLOUR["up"]}"/>'
                       f'<text x="{mid + hi * scale + 6:.1f}" y="{y + 25}">{hi:+.1f}%</text>')
    bottom = top + row_h * len(rows)
    out.append(f'<line x1="{mid:.1f}" y1="{top - 4}" x2="{mid:.1f}" y2="{bottom}" stroke="#333"/>')
    out.append(f'<text x="{width / 2:.0f}" y="{height - 14}" font-size="11" fill="#555" text-anchor="middle">'
               'One assumption changed at a time; Home Credit test loans (see the table below for levels)</text>')
    return "\n".join(out + ["</svg>"]) + "\n"


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "outputs", "tables", "ecl_sensitivity.csv")
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "assets", "ecl_sensitivity_tornado.svg")
    with open(dst, "w") as f:
        f.write(render_svg(read_changes(src)))
    print(f"wrote {dst}")
