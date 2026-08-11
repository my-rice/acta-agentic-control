"""Plot the tuning search in `results.tsv`: score per iteration, keep vs discard.

Two panels over the same iteration axis. The top panel is the headline metric
(`val_success_rate`); it saturates at 1.0 from iteration 6, after which the first
tie-breaker `val_mean_cost` (bottom panel, lower is better) is what the search is
actually optimizing.

    python3 plot_search.py            # writes search_progress.png
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
RESULTS = HERE / "results.tsv"
OUT = HERE / "search_progress.png"

# Palette (validated reference instance): status colors for keep/discard state,
# categorical slot 1 for the best-so-far line, chrome ink for axes and text.
KEEP = "#0ca30c"
DISCARD = "#d03b3b"
BEST = "#2a78d6"
BASE = "#52514e"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

# Two or three words per iteration, for the x axis.
LABELS = {
    0: "baseline MPPI",
    1: "spread-normalized temperature",
    2: "gated cart cost",
    3: "normalized temp + gate",
    4: "CEM elite averaging",
    5: "AR(1) correlated noise",
    6: "hybrid MPPI + LQR",
    7: "horizon 80, 128 samples",
    8: "horizon 130, 80 samples",
    9: "320 samples",
    10: "192 samples",
    11: "gated velocity penalty",
    12: "energy shaping",
    13: "w_cart 4.0",
    14: "w_cart 12.0",
}


def load():
    with RESULTS.open() as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return [
        {
            "iter": int(r["iter"]),
            "success": float(r["success_rate"]),
            "cost": float(r["mean_cost"]),
            "status": r["status"],
        }
        for r in rows
    ]


def running_best(rows, key, better):
    """Value of the best kept iteration so far, per iteration."""
    out, best = [], None
    for r in rows:
        if r["status"] in ("keep", "baseline") and (best is None or better(r[key], best)):
            best = r[key]
        out.append(best)
    return out


def draw_points(ax, rows, key, labels=None, fmt=None, dy=0, dy_at=None):
    """One mark per iteration: filled dot = kept, hollow cross = discarded."""
    for r in rows:
        x, y = r["iter"], r[key]
        if r["status"] == "discard":
            ax.plot(x, y, marker="X", ms=11, mfc=DISCARD, mec=SURFACE, mew=1.6,
                    ls="none", zorder=5)
        else:
            color = BASE if r["status"] == "baseline" else KEEP
            ax.plot(x, y, marker="o", ms=10, mfc=color, mec=SURFACE, mew=1.8,
                    ls="none", zorder=6)
        if labels and r["iter"] in labels:
            off = (dy_at or {}).get(r["iter"], dy)
            ax.annotate(fmt.format(y), (x, y), textcoords="offset points",
                        xytext=(0, off), ha="center",
                        va="bottom" if off > 0 else "top",
                        fontsize=8.5, color=INK2, zorder=7)


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    for lbl in ax.get_yticklabels():
        lbl.set_color(INK2)


def main():
    rows = load()
    iters = [r["iter"] for r in rows]
    kept = [r for r in rows if r["status"] in ("keep", "baseline")]

    plt.rcParams["font.family"] = ["DejaVu Sans"]
    fig = plt.figure(figsize=(13.5, 8.4), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.45], hspace=0.14,
                          left=0.075, right=0.985, top=0.855, bottom=0.265)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)

    # ---- top: success rate, the headline metric -------------------------------
    style(ax1)
    ax1.axvspan(5.5, 14.6, color=GRID, alpha=0.45, zorder=0, lw=0)
    ax1.step(iters, running_best(rows, "success", lambda a, b: a > b),
             where="post", color=BEST, lw=2, zorder=3)
    draw_points(ax1, rows, "success",
                labels={r["iter"] for r in kept}, fmt="{:.2f}", dy=11)
    ax1.set_ylim(-0.08, 1.16)
    ax1.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_ylabel("val success rate\n(higher is better)", fontsize=10, color=INK2)
    ax1.annotate("metric saturated at 1.00 from iteration 6 —\nthe cost tie-breaker decides from here on",
                 xy=(10.0, 0.62), ha="center", va="center", fontsize=9,
                 color=INK2, linespacing=1.4)
    ax1.tick_params(labelbottom=False)

    # ---- bottom: mean cost, the first tie-breaker ------------------------------
    style(ax2)
    ax2.step(iters, running_best(rows, "cost", lambda a, b: a < b),
             where="post", color=BEST, lw=2, zorder=3)
    draw_points(ax2, rows, "cost",
                labels={r["iter"] for r in kept}, fmt="{:.2f}", dy=12,
                dy_at={2: -12})
    ax2.set_ylim(6.6, 18.6)
    ax2.set_ylabel("val mean cost\n(lower is better)", fontsize=10, color=INK2)
    ax2.set_xlim(-0.7, 14.7)
    ax2.set_xticks(iters)
    ax2.set_xticklabels([f"{i}  {LABELS[i]}" for i in iters], rotation=40,
                        ha="right", rotation_mode="anchor", fontsize=9.5, color=INK)
    ax2.set_xlabel("iteration", fontsize=10, color=INK2, labelpad=12)

    ax2.annotate("iterations 7–14 all sit between 7.84 and 8.00 —\n"
                 "9 has the best cost of the search but was discarded:\n"
                 "23 ms per MPPI step, over the 20 ms budget",
                 xy=(9, 7.836), xytext=(9.6, 11.8), fontsize=9,
                 color=INK2, linespacing=1.45, ha="left", va="bottom",
                 arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2,
                                 shrinkA=6, shrinkB=8,
                                 connectionstyle="arc3,rad=0.12"))

    # ---- titles and legend -----------------------------------------------------
    fig.text(0.075, 0.955, "Cartpole MPPI tuning — 15 iterations, 5 kept",
             fontsize=17, color=INK, fontweight="bold", ha="left")
    fig.text(0.075, 0.917,
             "Success rate 0.45 → 1.00, then mean cost 13.78 → 7.88. "
             "Blue step = best kept result so far.",
             fontsize=10.5, color=INK2, ha="left")

    handles = [
        Line2D([], [], marker="o", ms=10, mfc=BASE, mec=SURFACE, mew=1.8, ls="none",
               label="baseline"),
        Line2D([], [], marker="o", ms=10, mfc=KEEP, mec=SURFACE, mew=1.8, ls="none",
               label="kept"),
        Line2D([], [], marker="X", ms=11, mfc=DISCARD, mec=SURFACE, mew=1.6, ls="none",
               label="discarded"),
        Line2D([], [], color=BEST, lw=2, label="best kept so far"),
    ]
    leg = fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.975),
                     frameon=False, fontsize=10, ncol=4, handletextpad=0.5,
                     columnspacing=1.6)
    for txt in leg.get_texts():
        txt.set_color(INK2)

    fig.savefig(OUT, dpi=200, facecolor=SURFACE)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
