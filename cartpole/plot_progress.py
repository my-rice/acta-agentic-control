#!/usr/bin/env python3
"""Plot tuning progress from results.tsv — improvement vs. iteration.

Stdlib only (no matplotlib / no new deps). Reads the tab-separated results log,
reconstructs the "best kept so far" frontier using the benchmark's own
lexicographic rule (feasible AND higher success_rate, ties broken by lower
mean_cost then lower time_to_upright) and renders a two-panel SVG:

  Panel A: per-iteration success_rate (keep / discarded-but-feasible /
           infeasible) with the best-so-far step line on top.
  Panel B: the best-so-far mean_cost trajectory (tie-break 1), which is where
           progress shows up once success_rate saturates at 1.0.

Usage:
    .venv/bin/python plot_progress.py [results.tsv] [progress.svg]
"""
import sys
import csv


def load_rows(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            try:
                rows.append({
                    "commit": r["commit"],
                    "success_rate": float(r["success_rate"]),
                    "feasible": r["feasible"].strip().lower() == "true",
                    "mean_cost": float(r["mean_cost"]),
                    "time_to_upright": float(r["time_to_upright"]),
                    "plan_time_ms": float(r["plan_time_ms"]),
                    "status": r["status"].strip(),
                    "description": r["description"].strip(),
                })
            except (ValueError, KeyError):
                # skip malformed / crash rows we can't plot
                continue
    return rows


def better(candidate, best):
    """Lexicographic selection rule from the benchmark spec."""
    if not candidate["feasible"]:
        return False
    if best is None:
        return True
    if candidate["success_rate"] != best["success_rate"]:
        return candidate["success_rate"] > best["success_rate"]
    if candidate["mean_cost"] != best["mean_cost"]:
        return candidate["mean_cost"] < best["mean_cost"]
    return candidate["time_to_upright"] < best["time_to_upright"]


def best_so_far(rows):
    """Return per-iteration snapshot of the best-kept row up to and incl. i."""
    out, best = [], None
    for r in rows:
        if better(r, best):
            best = r
        out.append(best)
    return out


# ----------------------------- tiny SVG helpers -----------------------------

def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


class Plot:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h

    def set_scales(self, xmin, xmax, ymin, ymax):
        self.xmin, self.xmax, self.ymin, self.ymax = xmin, xmax, ymin, ymax

    def px(self, xv):
        if self.xmax == self.xmin:
            return self.x
        return self.x + (xv - self.xmin) / (self.xmax - self.xmin) * self.w

    def py(self, yv):
        if self.ymax == self.ymin:
            return self.y + self.h
        return self.y + self.h - (yv - self.ymin) / (self.ymax - self.ymin) * self.h


FG = "#1f2933"
GRID = "#e3e6ea"
AXIS = "#9aa5b1"
BLUE = "#2f6fed"   # best-so-far frontier
GREEN = "#2ca25f"  # kept
ORANGE = "#e8820c" # discarded but feasible
RED = "#d64550"    # infeasible


def render(rows, best, out_path):
    n = len(rows)
    W, H = 940, 660
    ml, mr, mt = 70, 200, 40
    panel_gap = 60
    ph = (H - mt - 60 - panel_gap) / 2
    pw = W - ml - mr

    xmax = max(n - 1, 1)
    A = Plot(ml, mt, pw, ph)
    A.set_scales(-0.5, xmax + 0.5, 0.0, 1.02)

    # cost frontier range (only over defined best snapshots)
    costs = [b["mean_cost"] for b in best if b is not None]
    cmin = min(costs) if costs else 0.0
    cmax = max(costs) if costs else 1.0
    pad = (cmax - cmin) * 0.15 or 1.0
    B = Plot(ml, mt + ph + panel_gap, pw, ph)
    B.set_scales(-0.5, xmax + 0.5, cmin - pad, cmax + pad)

    s = []
    s.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="-apple-system,Segoe UI,Roboto,sans-serif">')
    s.append(f'<rect width="{W}" height="{H}" fill="white"/>')
    s.append(f'<text x="{ml}" y="24" font-size="17" font-weight="700" fill="{FG}">'
             f'Cartpole tuning progress — {n} iterations</text>')

    # ---- Panel A: success rate ----
    s.append(f'<text x="{ml}" y="{A.y-8}" font-size="13" font-weight="600" '
             f'fill="{FG}">success_rate per iteration (best-so-far in blue)</text>')
    for yv in [0, 0.25, 0.5, 0.75, 1.0]:
        yy = A.py(yv)
        s.append(f'<line x1="{A.x}" y1="{yy:.1f}" x2="{A.x+A.w}" y2="{yy:.1f}" '
                 f'stroke="{GRID}"/>')
        s.append(f'<text x="{A.x-8}" y="{yy+4:.1f}" font-size="11" text-anchor="end" '
                 f'fill="{AXIS}">{yv:.2f}</text>')

    # best-so-far step line
    pts = []
    for i, b in enumerate(best):
        if b is None:
            continue
        pts.append((A.px(i), A.py(b["success_rate"])))
    if pts:
        d = f'M {pts[0][0]:.1f} {pts[0][1]:.1f}'
        for k in range(1, len(pts)):
            d += f' H {pts[k][0]:.1f} V {pts[k][1]:.1f}'
        s.append(f'<path d="{d}" fill="none" stroke="{BLUE}" stroke-width="2.5"/>')

    # per-iteration markers
    for i, r in enumerate(rows):
        cx, cy = A.px(i), A.py(r["success_rate"])
        if not r["feasible"]:
            s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="white" '
                     f'stroke="{RED}" stroke-width="2"/>')
        elif r["status"] == "keep":
            s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{GREEN}"/>')
        else:
            s.append(f'<path d="M {cx-4:.1f} {cy-4:.1f} l 8 8 M {cx+4:.1f} {cy-4:.1f} '
                     f'l -8 8" stroke="{ORANGE}" stroke-width="2"/>')

    # ---- Panel B: mean_cost frontier ----
    s.append(f'<text x="{ml}" y="{B.y-8}" font-size="13" font-weight="600" '
             f'fill="{FG}">best-so-far mean_cost (tie-break 1, lower is better)</text>')
    yticks = [cmin + (cmax - cmin) * f for f in (0, 0.5, 1.0)] if cmax > cmin else [cmin]
    for yv in yticks:
        yy = B.py(yv)
        s.append(f'<line x1="{B.x}" y1="{yy:.1f}" x2="{B.x+B.w}" y2="{yy:.1f}" '
                 f'stroke="{GRID}"/>')
        s.append(f'<text x="{B.x-8}" y="{yy+4:.1f}" font-size="11" text-anchor="end" '
                 f'fill="{AXIS}">{yv:.2f}</text>')
    cpts = [(B.px(i), B.py(b["mean_cost"])) for i, b in enumerate(best) if b is not None]
    if cpts:
        d = f'M {cpts[0][0]:.1f} {cpts[0][1]:.1f}'
        for k in range(1, len(cpts)):
            d += f' H {cpts[k][0]:.1f} V {cpts[k][1]:.1f}'
        s.append(f'<path d="{d}" fill="none" stroke="{BLUE}" stroke-width="2.5"/>')
        for cx, cy in cpts:
            s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="{BLUE}"/>')

    # ---- shared x-axis ticks ----
    for P in (A, B):
        s.append(f'<line x1="{P.x}" y1="{P.y+P.h}" x2="{P.x+P.w}" y2="{P.y+P.h}" '
                 f'stroke="{AXIS}"/>')
    step = max(1, n // 12)
    for i in range(0, n, step):
        xx = A.px(i)
        s.append(f'<text x="{xx:.1f}" y="{B.y+B.h+18:.1f}" font-size="10" '
                 f'text-anchor="middle" fill="{AXIS}">{i}</text>')
    s.append(f'<text x="{ml+pw/2:.1f}" y="{H-10}" font-size="12" text-anchor="middle" '
             f'fill="{FG}">iteration</text>')

    # ---- legend ----
    lx, ly = ml + pw + 24, mt + 6
    legend = [
        (GREEN, "circle", "kept (new best)"),
        (ORANGE, "cross", "discarded (feasible)"),
        (RED, "hollow", "infeasible → discard"),
        (BLUE, "line", "best-so-far"),
    ]
    for c, kind, label in legend:
        if kind == "circle":
            s.append(f'<circle cx="{lx+6}" cy="{ly}" r="5" fill="{c}"/>')
        elif kind == "cross":
            s.append(f'<path d="M {lx+2} {ly-4} l 8 8 M {lx+10} {ly-4} l -8 8" '
                     f'stroke="{c}" stroke-width="2"/>')
        elif kind == "hollow":
            s.append(f'<circle cx="{lx+6}" cy="{ly}" r="5" fill="white" '
                     f'stroke="{c}" stroke-width="2"/>')
        else:
            s.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+12}" y2="{ly}" '
                     f'stroke="{c}" stroke-width="2.5"/>')
        s.append(f'<text x="{lx+20}" y="{ly+4}" font-size="11" fill="{FG}">'
                 f'{esc(label)}</text>')
        ly += 24

    # final-best callout
    if best and best[-1] is not None:
        fb = best[-1]
        ly += 8
        for line in [
            "Final best:",
            f'  {fb["commit"]}',
            f'  success {fb["success_rate"]:.2f}',
            f'  cost {fb["mean_cost"]:.3f}',
            f'  ttu {fb["time_to_upright"]:.3f}s',
            f'  plan {fb["plan_time_ms"]:.1f}ms',
        ]:
            weight = "700" if line == "Final best:" else "400"
            s.append(f'<text x="{lx}" y="{ly}" font-size="11" font-weight="{weight}" '
                     f'fill="{FG}">{esc(line)}</text>')
            ly += 16

    s.append('</svg>')
    with open(out_path, "w") as f:
        f.write("\n".join(s))


def summary(rows, best):
    print(f"{'it':>3} {'commit':>8} {'succ':>5} {'feas':>5} {'cost':>8} "
          f"{'ttu':>6} {'status':>8}  best_succ  description")
    for i, (r, b) in enumerate(zip(rows, best_so_far(rows))):
        bs = f"{b['success_rate']:.2f}" if b else "  - "
        print(f"{i:>3} {r['commit']:>8} {r['success_rate']:>5.2f} "
              f"{str(r['feasible']):>5} {r['mean_cost']:>8.3f} "
              f"{r['time_to_upright']:>6.3f} {r['status']:>8}  {bs:>9}  "
              f"{r['description'][:60]}")
    if best[-1]:
        fb = best[-1]
        print(f"\nBest kept: {fb['commit']}  success={fb['success_rate']:.2f}  "
              f"cost={fb['mean_cost']:.3f}  ttu={fb['time_to_upright']:.3f}  "
              f"plan={fb['plan_time_ms']:.1f}ms")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "results.tsv"
    out = sys.argv[2] if len(sys.argv) > 2 else "progress.svg"
    rows = load_rows(src)
    if not rows:
        print(f"No plottable rows in {src}", file=sys.stderr)
        sys.exit(1)
    best = best_so_far(rows)
    render(rows, best, out)
    summary(rows, best)
    print(f"\nWrote {out} ({len(rows)} iterations)")


if __name__ == "__main__":
    main()
