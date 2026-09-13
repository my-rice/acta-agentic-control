#!/usr/bin/env python3
"""Plot cartpole tuning progress from results.tsv -- improvement vs. iteration.

The selection metric is `val_cartpole_score` (seconds spent outside the success
tolerance, MINIMIZE), gated on the real-time feasibility constraint.  It is the
y-axis here.  `success_rate` is report-only per PROGRAM.md and saturates at 1.00
by iteration 2, so plotting it -- as the exp01 figure did -- would draw a flat
line through a run that in fact improved 7.65 s -> 1.84 s.

Uses matplotlib, already present via `mediapy`; no new dependency.

Usage:
    .venv/bin/python plot_progress.py [results.tsv] [progress.png]
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Validated categorical slots 1/2/3 (dataviz references/palette.md): worst CVD
# dE 9.2, worst normal-vision dE 27.6 on this surface -- same slots the baseline
# figures use, so the repo's plots read as one system.  Slot 3 (aqua) is 2.74:1
# against the surface, so the frontier is also direct-labelled at its end and
# results.tsv stands beside it as the table view: colour never carries identity
# alone.  Red is only ever drawn if an infeasible row exists.
FRONTIER, DISCARD, KEPT, INFEASIBLE = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
SURFACE, INK, INK_2, MUTED, GRID, AXIS = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")

# A keep that survived the variance guard still counts as an incumbent, and the
# baseline is the incumbent everything else is measured against.
INCUMBENT = ("keep", "keep-confirmed", "baseline")


def num(v):
    """Parse a results.tsv cell; NA / blank / malformed -> None."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_rows(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            score = num(r.get("cartpole_score"))
            if score is None:
                continue  # crash / malformed row: nothing to place on the axis
            rows.append({
                "iter": int(float(r["iter"])),
                "commit": r["commit"].strip(),
                "score": score,
                "feasible": r.get("feasible", "").strip().lower() == "true",
                "success_rate": num(r.get("success_rate")),
                "plan_time_ms": num(r.get("plan_time_ms")),
                "test_score": num(r.get("test_cartpole_score")),
                "status": r.get("status", "").strip(),
                "description": r.get("description", "").strip(),
            })
    return rows


def better(cand, best):
    """Selection rule (PROGRAM.md): feasible, and a strictly lower score."""
    if not cand["feasible"]:
        return False
    return best is None or cand["score"] < best["score"]


def best_so_far(rows):
    out, best = [], None
    for r in rows:
        if better(r, best):
            best = r
        out.append(best)
    return out


def render(rows, best, out_path):
    xs = [r["iter"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.8, 3.9), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    # best-so-far frontier, drawn under the markers
    fx = [r["iter"] for r, b in zip(rows, best) if b is not None]
    fy = [b["score"] for b in best if b is not None]
    if fx:
        ax.step(fx, fy, where="post", color=FRONTIER, lw=2.0,
                solid_capstyle="butt", zorder=2, label="best-so-far")

    # per-iteration markers: shape carries the decision, so colour never alone
    groups = [
        ("baseline", [r for r in rows if r["status"] == "baseline"],
         dict(marker="s", s=46, color=FRONTIER,
              edgecolors=SURFACE, linewidths=0.8)),
        ("kept", [r for r in rows if r["status"] in INCUMBENT
                  and r["status"] != "baseline"],
         dict(marker="o", s=46, color=KEPT,
              edgecolors=SURFACE, linewidths=0.8)),
        ("discarded", [r for r in rows if r["status"] not in INCUMBENT
                       and r["feasible"]],
         dict(marker="X", s=52, color=DISCARD,
              edgecolors=SURFACE, linewidths=0.8)),
        ("infeasible", [r for r in rows if not r["feasible"]],
         dict(marker="o", s=52, facecolors="none", edgecolors=INFEASIBLE,
              linewidths=1.8)),
    ]
    for label, sel, kw in groups:
        if not sel:
            continue  # never legend a category the run never produced
        ax.scatter([r["iter"] for r in sel], [r["score"] for r in sel],
                   zorder=4, label=label, **kw)

    ax.set_xlabel("iteration", fontsize=9, color=INK_2)
    ax.set_ylabel("val_cartpole_score", fontsize=9,
                  color=INK_2)
    ax.set_title("Cartpole tuning progress",
                 fontsize=11, fontweight="bold", color=INK, loc="left", pad=10)
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=3, width=0.6)
    ax.set_xticks(xs[::max(1, len(xs) // 12)])
    ax.set_ylim(bottom=0)

    leg = ax.legend(fontsize=8, labelcolor=INK_2, loc="upper right",
                    handlelength=1.6, borderpad=0.4, frameon=True,
                    facecolor=SURFACE, edgecolor=GRID, framealpha=0.95)
    leg.get_frame().set_linewidth(0.6)

    fb = best[-1] if best else None
    if fb is not None:
        # visible-label relief for the aqua/surface contrast warning
        lines = [f"final best  iter {fb['iter']}",
                 f"val {fb['score']:.3f} s"]
        if fb["test_score"] is not None:
            lines.append(f"held-out {fb['test_score']:.3f} s")
        if fb["success_rate"] is not None:
            lines.append(f"success {fb['success_rate']:.2f}")
        if fb["plan_time_ms"] is not None:
            lines.append(f"plan {fb['plan_time_ms']:.1f} ms")
        ax.text(0.015, 0.04, "\n".join(lines), transform=ax.transAxes,
                fontsize=8, color=INK_2, va="bottom", ha="left", linespacing=1.5,
                bbox=dict(boxstyle="round,pad=0.45", facecolor=SURFACE,
                          edgecolor=GRID, linewidth=0.6))

    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)


def summary(rows, best):
    print(f"{'it':>3} {'commit':>8} {'score':>7} {'feas':>5} {'succ':>5} "
          f"{'status':>8}  {'best':>7}  description")
    for r, b in zip(rows, best):
        bs = f"{b['score']:.3f}" if b else "   -   "
        sr = f"{r['success_rate']:.2f}" if r["success_rate"] is not None else "  -  "
        print(f"{r['iter']:>3} {r['commit']:>8} {r['score']:>7.3f} "
              f"{str(r['feasible']):>5} {sr:>5} {r['status']:>8}  {bs:>7}  "
              f"{r['description'][:58]}")
    fb = best[-1] if best else None
    if fb is not None:
        held = f"{fb['test_score']:.3f}" if fb["test_score"] is not None else "NA"
        print(f"\nBest kept: iter {fb['iter']} {fb['commit']}  "
              f"val={fb['score']:.3f}s  held-out={held}s  "
              f"improvement {rows[0]['score'] - fb['score']:.3f}s "
              f"({100 * (1 - fb['score'] / rows[0]['score']):.1f}% vs baseline)")


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "results.tsv"
    out = sys.argv[2] if len(sys.argv) > 2 else "progress.png"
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
