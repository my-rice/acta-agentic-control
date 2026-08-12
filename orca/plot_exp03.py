import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# short human labels for the change made at each iteration (results.tsv `description`
# is a full sentence; the axis needs two words)
LABELS = {
    0:  "baseline",
    1:  "L1 track_reach -1.0",
    2:  "gamma 0.99->0.95",
    3:  "desired_kl ->0.03",
    4:  "ref lookahead obs",
    5:  "track_vel on",
    6:  "desired_kl ->0.06",
    7:  "entropy_coef ->5e-4",
    8:  "ACTION_SCALE ->0.5",
    9:  "track std 0.15->0.35",
    10: "HAND_KP 2->8, KD->0.2",
    11: "track_sq penalty",
    12: "HAND_KD 0.1->0.02",
    13: "track std ->0.5",
    14: "desired_kl ->0.12",
    15: "ACTION_SCALE ->2.0",
    16: "ref-delta obs",
    17: "no obs noise",
}
BEST_ITER = 12  # kept state at the end of the search, held-out tested

with open("results.tsv", newline="") as fh:
    rows = [r for r in csv.DictReader(fh, delimiter="\t")]

it     = [int(r["iter"]) for r in rows]
score  = [float(r["track_score"]) for r in rows]
sem    = [float(r["score_sem"]) for r in rows]
status = [r["status"] for r in rows]
chg    = [LABELS[i] for i in it]

rbest, m = [], float("inf")
for s in score:
    m = min(m, s); rbest.append(m)
base = score[0]

C_KEEP, C_DISC, C_TIE, C_BEST, C_MUT = "#2a78d6", "#d03b3b", "#6f6f6f", "#b3730a", "#8a8a8a"


def draw_points(ax, size=55, star=230):
    """status-coded markers + 1 s.e.m. error bars over the 3 confirmation seeds"""
    ax.errorbar(it, score, yerr=sem, fmt="none", ecolor="#7f7f7f", elinewidth=1.0,
                capsize=2.5, capthick=1.0, zorder=3)
    for x, y, stt in zip(it, score, status):
        if x == BEST_ITER:
            ax.scatter([x], [y], s=star, marker="*", color=C_BEST, edgecolor="white",
                       linewidth=0.8, zorder=6)
        elif stt == "discard":
            ax.scatter([x], [y], s=size, marker="o", facecolor="white", edgecolor=C_DISC,
                       linewidth=1.8, zorder=5)
        elif stt == "tie":
            ax.scatter([x], [y], s=size, marker="o", facecolor="white", edgecolor=C_TIE,
                       linewidth=1.8, zorder=5)
        else:  # keep / baseline
            ax.scatter([x], [y], s=size, marker="o", color=C_KEEP, edgecolor="white",
                       linewidth=0.8, zorder=5)


fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=150)

ax.plot(it, score, "-", color="#9fb6cf", lw=1.6, zorder=1)
ax.step(it, rbest, where="mid", color="#555", lw=1.6, ls="--", zorder=2, label="running best")
ax.axhline(base, color=C_MUT, lw=1.3, ls=":", zorder=1)
ax.text(17.35, base, f"baseline {base:.3f}", color=C_MUT, va="center", ha="left", fontsize=9)
draw_points(ax)

ax.annotate(f"best {score[BEST_ITER]:.4f}", (BEST_ITER, score[BEST_ITER]),
            textcoords="offset points", xytext=(-4, -26), fontsize=9,
            color=C_BEST, fontweight="bold", ha="center")

ax.set_xticks(it)
ax.set_xticklabels([f"{i}\n{c}" for i, c in zip(it, chg)], fontsize=7.4, rotation=40, ha="right")
ax.set_ylabel("track_score", fontsize=11)
ax.set_xlabel("iteration", fontsize=11, labelpad=2)
ax.set_title("Orcahand tracking: tuning performance per iteration", fontsize=12)
ax.set_ylim(0, 0.75)
ax.margins(x=0.04)
ax.grid(axis="y", color="#e3e3df", lw=0.8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)

legend = [
    Line2D([], [], marker="o", color="none", markerfacecolor=C_KEEP, markeredgecolor="white", markersize=8, label="kept (new best)"),
    Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_DISC, markeredgewidth=1.8, markersize=8, label="discarded"),
    Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_TIE, markeredgewidth=1.8, markersize=8, label="tie (reverted)"),
    Line2D([], [], marker="*", color="none", markerfacecolor=C_BEST, markersize=14, label="final best (held-out tested)"),
    Line2D([], [], color="#555", lw=1.6, ls="--", label="running best"),
]
ax.legend(handles=legend, fontsize=9, frameon=False, loc="upper right",
          bbox_to_anchor=(1.0, 0.85), ncol=1)

fig.subplots_adjust(left=0.08, right=0.9, top=0.88, bottom=0.28)
out = "exp03_performance.png"
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
