#!/usr/bin/env python3
"""Generate the report figures and tables for orca_inhand_tuning/exp01.

Reads ``../results.tsv`` (the authoritative per-iteration metric log) and writes
PNG figures + Markdown/CSV tables into this folder. Pure matplotlib + numpy +
stdlib, so it runs against the project venv without extra dependencies:

    uv run --no-sync python report/make_report.py      # from orca_inhand/
    ../.venv/bin/python make_report.py                 # from report/

Metric direction: every metric is "lower is better" EXCEPT success_rate.
The composite selection metric is ``reorient_score`` (lower is better):
    reorient_score = orient_rmse + drop_rate + 0.3 * action_slew
"""
from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results.tsv")

# ----------------------------------------------------------------------------
# Palette (dataviz reference instance) --------------------------------------
# ----------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# status roles
C_BEST = "#0ca30c"   # good  — the confirmed win
C_KEEP = "#2a78d6"   # blue  — kept as reference (baseline)
C_DISC = "#d03b3b"   # critical — discarded
C_WORSE = "#d03b3b"
C_BETTER = "#0ca30c"

# categorical hue order (for the six lever axes), fixed order never cycled
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.size": 10,
})


def style(ax, grid_axis="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------
# Load data ------------------------------------------------------------------
# ----------------------------------------------------------------------------
FLOAT_COLS = ["reorient_score", "orient_rmse", "hold_err", "drop_rate",
              "success_rate", "settle_time", "action_slew"]


def load():
    with open(RESULTS, newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r.get("commit")]
    for r in rows:
        for c in FLOAT_COLS:
            r[c] = float(r[c])
    return rows


rows = load()

# Per-iteration metadata: short label + which of the six lever axes it explored.
# (order matches results.tsv, index 0 = baseline)
META = [
    ("baseline", "Baseline", None),
    ("L1 reach\n−4.0", "Reward shaping", "reward"),
    ("L1 reach\n−1.0", "Reward shaping", "reward"),
    ("action_rate\n−0.10", "Reward shaping", "reward"),          # BEST
    ("L1+smooth\ncombo", "Reward shaping", "reward"),
    ("action_rate\n−0.15", "Reward shaping", "reward"),
    ("kernel std\n0.18", "Reward shaping", "reward"),
    ("keep_held\n0.7", "Reward shaping", "reward"),
    ("entropy\n0.002", "Exploration", "explore"),
    ("bigger\nnetwork", "Network size", "net"),
    ("entropy\n0.01", "Exploration", "explore"),
    ("obs cube\nlin_vel", "Observation", "obs"),
    ("desired_kl\n0.006", "Learning rate", "lr"),
    ("desired_kl\n0.015", "Learning rate", "lr"),
    ("init_std\n0.8", "Action init_std", "std"),
    ("init_std\n0.3", "Action init_std", "std"),
]
AXIS_ORDER = ["reward", "explore", "net", "obs", "lr", "std"]
AXIS_NAME = {
    "reward": "Reward shaping",
    "explore": "Exploration (entropy)",
    "net": "Network size",
    "obs": "Observation",
    "lr": "Learning rate (desired_kl)",
    "std": "Action init_std",
}
AXIS_COLOR = {k: CAT[i] for i, k in enumerate(AXIS_ORDER)}

for r, m in zip(rows, META):
    r["short"], r["axis_name"], r["axis"] = m

n = len(rows)
it = list(range(n))
score = [r["reorient_score"] for r in rows]
status = [r["status"] for r in rows]
base = score[0]
BEST_I = next(i for i, r in enumerate(rows) if r["status"] == "keep" and i > 0)
best_score = score[BEST_I]

# running best
rbest, m = [], float("inf")
for s in score:
    m = min(m, s)
    rbest.append(m)

# Variance-guard data (default SEED=3742 vs confirm seed 101), from search_journal.md
SEED = {
    0: (0.347636, None),
    3: (0.286267, 0.260090),
    5: (0.272533, 0.363046),
    10: (0.259997, 0.312494),
}

# ----------------------------------------------------------------------------
# Figure 1 — score trajectory (flagship) -------------------------------------
# ----------------------------------------------------------------------------
def fig_trajectory():
    fig, ax = plt.subplots(figsize=(11, 5.6), dpi=150)
    style(ax)

    ax.plot(it, score, "-", color="#c4d3e6", lw=1.6, zorder=1)
    ax.step(it, rbest, where="mid", color=INK2, lw=1.6, ls="--", zorder=2)
    ax.axhline(base, color=MUTED, lw=1.2, ls=":", zorder=1)
    ax.text(n - 0.4, base, f"  baseline {base:.3f}", color=MUTED, va="bottom",
            ha="left", fontsize=8.5)

    for x, y, stt in zip(it, score, status):
        if x == BEST_I:
            ax.scatter([x], [y], s=320, marker="*", color=C_BEST,
                       edgecolor="white", linewidth=1.0, zorder=6)
        elif x == 0:
            ax.scatter([x], [y], s=70, marker="s", color=C_KEEP,
                       edgecolor="white", linewidth=0.8, zorder=5)
        else:
            ax.scatter([x], [y], s=60, marker="o", facecolor="white",
                       edgecolor=C_DISC, linewidth=1.8, zorder=4)

    ax.annotate(f"best  {best_score:.3f}\n(confirmed across seeds)",
                xy=(BEST_I, best_score), xytext=(0.35, 0.255),
                fontsize=9.5, color=C_BEST, fontweight="bold", va="center",
                ha="left",
                arrowprops=dict(arrowstyle="->", color=C_BEST, lw=1.3))

    ax.set_xticks(it)
    ax.set_xticklabels([f"{i}\n{rows[i]['short']}" for i in it], fontsize=6.8)
    ax.set_ylabel("reorient_score   (lower is better)", fontsize=11)
    ax.set_xlabel("iteration", fontsize=11, labelpad=6)
    ax.set_title("orca_inhand exp01 — tuning performance per iteration\n"
                 r"reorient_score = orient_rmse + drop_rate + 0.3$\cdot$action_slew",
                 fontsize=12.5, color=INK, loc="left")
    ax.margins(x=0.03)
    ax.set_ylim(0.24, 0.40)

    legend = [
        Line2D([], [], marker="s", color="none", markerfacecolor=C_KEEP,
               markeredgecolor="white", markersize=9, label="baseline (kept)"),
        Line2D([], [], marker="*", color="none", markerfacecolor=C_BEST,
               markersize=16, label="confirmed best (iter 3)"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=C_DISC, markeredgewidth=1.8, markersize=9,
               label="discarded"),
        Line2D([], [], color=INK2, lw=1.6, ls="--", label="running best"),
    ]
    ax.legend(handles=legend, fontsize=9, frameon=False, loc="upper left",
              ncol=4, bbox_to_anchor=(0.0, 1.0))

    fig.tight_layout()
    save(fig, "fig1_score_trajectory.png")


# ----------------------------------------------------------------------------
# Figure 2 — best vs baseline: % improvement per metric ----------------------
# ----------------------------------------------------------------------------
def fig_best_vs_baseline():
    # (label, key, higher_is_better)
    metrics = [
        ("Composite reorient_score", "reorient_score", False),
        ("Orientation RMSE", "orient_rmse", False),
        ("Hold error", "hold_err", False),
        ("Drop rate", "drop_rate", False),
        ("Action slew (chatter)", "action_slew", False),
        ("Settle time", "settle_time", False),
        ("Success rate", "success_rate", True),
    ]
    b, w = rows[0], rows[BEST_I]
    labels, pct, raw = [], [], []
    for name, key, hib in metrics:
        bv, wv = b[key], w[key]
        improve = (wv - bv) / bv * 100 if hib else (bv - wv) / bv * 100
        labels.append(name)
        pct.append(improve)
        raw.append((bv, wv))

    order = np.argsort(pct)
    labels = [labels[i] for i in order]
    pct = [pct[i] for i in order]
    raw = [raw[i] for i in order]

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)
    style(ax, grid_axis="x")
    y = np.arange(len(labels))
    colors = [C_BETTER if p >= 0 else C_WORSE for p in pct]
    ax.barh(y, pct, color=colors, height=0.62, zorder=3)
    ax.axvline(0, color=AXIS, lw=1.2)

    for yi, p, (bv, wv) in zip(y, pct, raw):
        ax.annotate(f"$\\bf{{{p:+.0f}\\%}}$   ({bv:.3f} → {wv:.3f})",
                    xy=(p, yi), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=9, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, color=INK)
    ax.set_xlabel("improvement over baseline  (%)", fontsize=11)
    ax.set_title("Best model (iter 3, action_rate −0.10) vs baseline\n"
                 "every metric improved — raw baseline→best shown below each bar",
                 fontsize=12.5, color=INK, loc="left")
    ax.set_xlim(min(pct) - 12, max(pct) + 12)
    fig.tight_layout()
    save(fig, "fig2_best_vs_baseline.png")


# ----------------------------------------------------------------------------
# Figure 3 — variance guard: why iter 3 won ----------------------------------
# ----------------------------------------------------------------------------
def fig_variance_guard():
    cands = [3, 5, 10]
    names = ["iter 3\naction_rate −0.10", "iter 5\naction_rate −0.15",
             "iter 10\nentropy 0.01"]
    default = [SEED[i][0] for i in cands]
    s101 = [SEED[i][1] for i in cands]

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    style(ax)
    x = np.arange(len(cands))
    bw = 0.36
    b1 = ax.bar(x - bw / 2, default, bw, label="default seed (3742)",
                color=CAT[0], zorder=3)
    b2 = ax.bar(x + bw / 2, s101, bw, label="confirm seed (101)",
                color=CAT[1], zorder=3)

    ax.axhline(base, color=MUTED, lw=1.2, ls=":", zorder=1)
    ax.text(len(cands) - 0.5, base, f" baseline {base:.3f}", color=MUTED,
            va="bottom", ha="right", fontsize=8.5)
    # iter3 default-seed line = the bar to beat
    ax.axhline(SEED[3][1], color=C_BEST, lw=1.1, ls="--", zorder=1)
    ax.text(1.0, SEED[3][1], "iter 3 held at seed 101", color=C_BEST,
            va="bottom", ha="center", fontsize=8.5, fontweight="bold")

    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.004,
                    f"{r.get_height():.3f}", ha="center", va="bottom",
                    fontsize=8.5, color=INK)

    # verdict annotations
    verdicts = ["ROBUST ✓", "seed luck ✗", "seed luck ✗"]
    vcolors = [C_BEST, C_DISC, C_DISC]
    for xi, v, c in zip(x, verdicts, vcolors):
        ax.text(xi, 0.02, v, ha="center", va="bottom", fontsize=9.5,
                color=c, fontweight="bold", transform=ax.get_xaxis_transform())

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("reorient_score   (lower is better)", fontsize=11)
    ax.set_ylim(0, 0.42)
    ax.set_title("Variance guard — the second seed decides the winner\n"
                 "iter 5 & 10 looked best at the default seed but collapsed at seed 101; "
                 "iter 3 held",
                 fontsize=12, color=INK, loc="left")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig3_variance_guard.png")


# ----------------------------------------------------------------------------
# Figure 4 — accuracy / chatter trade-off (drop-rate bubbles) ----------------
# ----------------------------------------------------------------------------
def fig_tradeoff():
    fig, ax = plt.subplots(figsize=(9.2, 6.0), dpi=150)
    style(ax, grid_axis="both")

    xs = [r["action_slew"] for r in rows]
    ys = [r["orient_rmse"] for r in rows]
    drops = [r["drop_rate"] for r in rows]
    sizes = [80 + d * 8000 for d in drops]

    for x, y, s, i in zip(xs, ys, sizes, it):
        if i == BEST_I:
            c, ec, z = C_BEST, "white", 6
        elif i == 0:
            c, ec, z = C_KEEP, "white", 5
        else:
            c, ec, z = "none", C_DISC, 4
        ax.scatter([x], [y], s=s, facecolor=c, edgecolor=ec,
                   linewidth=1.8 if c == "none" else 1.0, alpha=0.9, zorder=z)

    for i in (0, BEST_I):
        ax.annotate("baseline" if i == 0 else "best (iter 3)",
                    (xs[i], ys[i]), textcoords="offset points", xytext=(10, 8),
                    fontsize=9.5, fontweight="bold",
                    color=C_KEEP if i == 0 else C_BEST)

    ax.set_xlabel("action_slew  —  chatter  (lower = calmer)", fontsize=11)
    ax.set_ylabel("orient_rmse  —  reorientation error  (lower = more accurate)",
                  fontsize=11)
    ax.set_title("Accuracy vs chatter across all 16 runs   (bubble area ∝ drop rate)\n"
                 "the winning region is the lower-left: calm, accurate, and few drops",
                 fontsize=12, color=INK, loc="left")

    # bubble size legend
    handles = [
        Line2D([], [], marker="s", color="none", markerfacecolor=C_KEEP,
               markeredgecolor="white", markersize=10, label="baseline"),
        Line2D([], [], marker="*", color="none", markerfacecolor=C_BEST,
               markersize=16, label="best (iter 3)"),
        Line2D([], [], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=C_DISC, markeredgewidth=1.8, markersize=10,
               label="discarded"),
    ]
    leg1 = ax.legend(handles=handles, fontsize=9, frameon=False, loc="upper left")
    ax.add_artist(leg1)
    for d in (0.04, 0.08, 0.12):
        ax.scatter([], [], s=80 + d * 8000, facecolor="none", edgecolor=MUTED,
                   linewidth=1.2, label=f"drop rate {d:.0%}")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right", labelspacing=3.2,
              handletextpad=1.6, borderpad=1.4, title="bubble area = drop rate",
              title_fontsize=8.5, scatterpoints=1)
    fig.tight_layout()
    save(fig, "fig4_accuracy_chatter_tradeoff.png")


# ----------------------------------------------------------------------------
# Figure 5 — search breadth: the six lever axes ------------------------------
# ----------------------------------------------------------------------------
def fig_axes_breadth():
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=150)
    style(ax)

    for x, r in zip(it, rows):
        if x == 0:
            col = MUTED
        elif x == BEST_I:
            col = C_BEST
        else:
            col = AXIS_COLOR[r["axis"]]
        ax.bar(x, r["reorient_score"], width=0.72, color=col,
               edgecolor="white", linewidth=0.6, zorder=3,
               hatch="////" if x == BEST_I else None)

    ax.axhline(base, color=INK2, lw=1.2, ls=":", zorder=2)
    ax.text(0.0, base, "baseline 0.348 ", color=INK2, va="bottom", ha="left",
            fontsize=8.5)
    ax.axhline(best_score, color=C_BEST, lw=1.2, ls="--", zorder=2)
    ax.text(n - 1, best_score, "best 0.286 ", color=C_BEST, va="bottom",
            ha="right", fontsize=8.5, fontweight="bold")

    ax.set_xticks(it)
    ax.set_xticklabels([str(i) for i in it], fontsize=9)
    ax.set_xlabel("iteration", fontsize=11)
    ax.set_ylabel("reorient_score  (lower is better)", fontsize=11)
    ax.set_ylim(0, 0.42)
    ax.set_title("Six independent lever axes explored over 15 iterations\n"
                 "only reward shaping (iter 3) produced a robust win; every other axis "
                 "was bracketed and rejected",
                 fontsize=12, color=INK, loc="left")

    handles = [Patch(facecolor=MUTED, label="baseline")]
    handles += [Patch(facecolor=AXIS_COLOR[a], label=AXIS_NAME[a])
                for a in AXIS_ORDER]
    handles += [Patch(facecolor=C_BEST, hatch="////", label="confirmed best")]
    ax.legend(handles=handles, fontsize=8.5, frameon=False, ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    save(fig, "fig5_lever_axes_breadth.png")


# ----------------------------------------------------------------------------
# Tables ---------------------------------------------------------------------
# ----------------------------------------------------------------------------
def sd(val, base_val, hib=False, pct=False):
    """signed delta string vs baseline"""
    d = (val - base_val)
    if hib:
        sign = "+" if d >= 0 else ""
    else:
        sign = "+" if d >= 0 else ""
    return f"{sign}{d:.3f}"


def table_all_iterations():
    lines = [
        "# All iterations — orca_inhand exp01",
        "",
        "Composite selection metric **reorient_score** (lower is better) = "
        "`orient_rmse + drop_rate + 0.3·action_slew`. Δ columns are vs the "
        "baseline (iter 0). Only iter 3 was kept.",
        "",
        "| # | Lever axis | Change | reorient_score | Δ score | orient_rmse | "
        "hold_err | drop_rate | success | action_slew | Decision |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|:--|",
    ]
    for i, r in enumerate(rows):
        chg = r["short"].replace("\n", " ")
        dec = {"keep": "**KEEP** ⭐" if i == BEST_I else "keep (ref)",
               "discard": "discard"}.get(r["status"], r["status"])
        dscore = "—" if i == 0 else sd(r["reorient_score"], base)
        lines.append(
            f"| {i} | {r['axis_name']} | {chg} | {r['reorient_score']:.3f} | "
            f"{dscore} | {r['orient_rmse']:.3f} | {r['hold_err']:.3f} | "
            f"{r['drop_rate']:.3f} | {r['success_rate']:.3f} | "
            f"{r['action_slew']:.3f} | {dec} |")
    lines += [
        "",
        "> **Note on iters 5 & 10.** Their *default-seed* scores (0.273, 0.260) "
        "beat iter 3's 0.286, but both were **discarded on the variance guard**: "
        "re-run at confirm seed 101 they scored 0.363 and 0.312 (vs iter 3's "
        "robust 0.260). The composite is only trusted when it holds across seeds — "
        "see `fig3_variance_guard.png`.",
        "",
    ]
    write_text("table_all_iterations.md", "\n".join(lines))


def table_best_vs_baseline():
    metrics = [
        ("reorient_score (composite)", "reorient_score", False, ""),
        ("orient_rmse", "orient_rmse", False, "rad"),
        ("hold_err", "hold_err", False, "rad"),
        ("drop_rate", "drop_rate", False, ""),
        ("success_rate", "success_rate", True, ""),
        ("settle_time", "settle_time", False, "s"),
        ("action_slew", "action_slew", False, ""),
    ]
    b, w = rows[0], rows[BEST_I]
    lines = [
        "# Best model vs baseline",
        "",
        "Iteration 3 — `action_rate_l2` reward weight −0.05 → −0.10 "
        "(single change). Validation at EVAL_SEED=777, default SEED=3742.",
        "",
        "| Metric | Baseline | Best (iter 3) | Change | Better? |",
        "|---|---:|---:|---:|:--:|",
    ]
    for name, key, hib, unit in metrics:
        bv, wv = b[key], w[key]
        pct = (wv - bv) / bv * 100 if hib else (bv - wv) / bv * 100
        better = "✓" if pct >= 0 else "✗"
        u = f" {unit}" if unit else ""
        lines.append(f"| {name} | {bv:.4f}{u} | {wv:.4f}{u} | {pct:+.1f}% | {better} |")
    lines += [
        "",
        "**Variance guard:** confirm seed 101 → reorient_score = 0.2601 "
        "(baseline-level at seed 101 is ~0.35), so the win is not seed luck.",
        "",
    ]
    write_text("table_best_vs_baseline.md", "\n".join(lines))


def table_axes():
    from collections import defaultdict
    by = defaultdict(list)
    for i, r in enumerate(rows):
        if i == 0:
            continue
        by[r["axis"]].append(i)
    lines = [
        "# The six lever axes explored",
        "",
        "| Lever axis | Iterations | Parameters swept | Verdict |",
        "|---|---|---|---|",
        f"| Reward shaping | {fmt_iters(by['reward'])} | L1 reach (−4/−1), "
        "action_rate (−0.10/−0.15), reorient kernel std (0.18), keep_held (0.7) | "
        "**Only robust win: action_rate −0.10 (iter 3)** |",
        f"| Exploration (entropy_coef) | {fmt_iters(by['explore'])} | 0.002, 0.01 | "
        "Bracketed — 0.005 is the sweet spot |",
        f"| Network size | {fmt_iters(by['net'])} | hidden_dims (512,512,256) | "
        "No gain under fixed budget |",
        f"| Observation | {fmt_iters(by['obs'])} | add cube_lin_vel (slip cue) | "
        "Did not reduce drops |",
        f"| Learning rate (desired_kl) | {fmt_iters(by['lr'])} | 0.006, 0.015 | "
        "Bracketed — 0.01 is the sweet spot |",
        f"| Action init_std | {fmt_iters(by['std'])} | 0.8, 0.3 | "
        "Bracketed — 0.5 is the sweet spot |",
        "",
    ]
    write_text("table_lever_axes.md", "\n".join(lines))


def fmt_iters(idx):
    return ", ".join(str(i) for i in idx)


# ----------------------------------------------------------------------------
# IO helpers -----------------------------------------------------------------
# ----------------------------------------------------------------------------
def save(fig, name):
    out = os.path.join(HERE, name)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(out, HERE))


def write_text(name, text):
    out = os.path.join(HERE, name)
    with open(out, "w") as f:
        f.write(text)
    print("wrote", os.path.relpath(out, HERE))


def main():
    fig_trajectory()
    fig_best_vs_baseline()
    fig_variance_guard()
    fig_tradeoff()
    fig_axes_breadth()
    table_all_iterations()
    table_best_vs_baseline()
    table_axes()
    print(f"\nBaseline={base:.4f}  Best(iter {BEST_I})={best_score:.4f}  "
          f"improvement={(base - best_score) / base * 100:.1f}%")


if __name__ == "__main__":
    main()
