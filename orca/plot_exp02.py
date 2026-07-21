import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

LAMBDA = 0.015
# iter, commit, change, track_rmse, hold_vel, success, status
rows = [
    (0,  "baseline",         0.650790, 0.692763, 0.142857, "baseline"),
    (1,  "L1 reach -16",     0.222851, 1.704594, 0.549944, "keep"),
    (2,  "HAND_KP 2->8",     0.117191, 4.734130, 0.720285, "keep"),
    (3,  "action_rate -0.05",0.087365, 3.473107, 1.000000, "keep"),
    (4,  "action_rate -0.10",0.107385, 1.499828, 0.857143, "keep"),
    (5,  "HAND_KD 0.1->0.4", 0.200047, 1.478958, 0.571429, "discard"),
    (6,  "L1 -16->-24",      0.088694, 1.493078, 1.000000, "best"),
    (7,  "L1 -24->-32",      0.088582, 1.511285, 1.000000, "discard"),
    (8,  "HAND_KP 8->12",    0.088323, 4.574734, 1.000000, "discard"),
    (9,  "init_std 0.5->1.0",0.089896, 1.492827, 1.000000, "discard"),
    (10, "track_vel on",     0.137781, 3.318356, 0.857143, "discard"),
    (11, "epochs 5->8",      0.094490, 3.104795, 0.978237, "discard"),
]
it     = [r[0] for r in rows]
chg    = [r[1] for r in rows]
rmse   = [r[2] for r in rows]
hv     = [r[3] for r in rows]
status = [r[5] for r in rows]
score  = [rm + LAMBDA*h for rm, h in zip(rmse, hv)]
rbest, m = [], float("inf")
for s in score:
    m = min(m, s); rbest.append(m)
base = score[0]

C_KEEP, C_DISC, C_BEST, C_MUT = "#2a78d6", "#d03b3b", "#b3730a", "#8a8a8a"

fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=150)

# trajectory line
ax.plot(it, score, "-", color="#9fb6cf", lw=1.6, zorder=1)
# running best + baseline references
ax.step(it, rbest, where="mid", color="#555", lw=1.6, ls="--", zorder=2, label="running best")
ax.axhline(base, color=C_MUT, lw=1.3, ls=":", zorder=1)
ax.text(11.35, base, f"baseline {base:.3f}", color=C_MUT, va="center", ha="left", fontsize=9)

# points by status
for x, y, stt in zip(it, score, status):
    if stt == "best":
        ax.scatter([x], [y], s=230, marker="*", color=C_BEST, edgecolor="white",
                   linewidth=0.8, zorder=5)
    elif stt == "discard":
        ax.scatter([x], [y], s=55, marker="o", facecolor="white", edgecolor=C_DISC,
                   linewidth=1.8, zorder=4)
    else:  # keep / baseline
        ax.scatter([x], [y], s=55, marker="o", color=C_KEEP, edgecolor="white",
                   linewidth=0.8, zorder=4)

# annotate best
b = it[[s == "best" for s in status].index(True)]
ax.annotate(f"best {score[b]:.3f}\n(confirmed)", (b, score[b]),
            textcoords="offset points", xytext=(6, 16), fontsize=9,
            color=C_BEST, fontweight="bold")

ax.set_xticks(it)
ax.set_xticklabels([f"{i}\n{c}" for i, c in zip(it, chg)], fontsize=7.8, rotation=40, ha="right")
ax.set_ylabel("track_score  (lower is better)", fontsize=11)
ax.set_xlabel("iteration", fontsize=11, labelpad=2)
ax.set_title("Orcahand exp02 — tuning performance per iteration\n"
             r"track_score = track_rmse + 0.015$\cdot$hold_vel_rmse", fontsize=12)
ax.set_ylim(0, 0.72)
ax.margins(x=0.04)
ax.grid(axis="y", color="#e3e3df", lw=0.8)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)

legend = [
    Line2D([], [], marker="o", color="none", markerfacecolor=C_KEEP, markeredgecolor="white", markersize=8, label="kept (new best)"),
    Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_DISC, markeredgewidth=1.8, markersize=8, label="discarded"),
    Line2D([], [], marker="*", color="none", markerfacecolor=C_BEST, markersize=14, label="confirmed best"),
    Line2D([], [], color="#555", lw=1.6, ls="--", label="running best"),
]
ax.legend(handles=legend, fontsize=9, frameon=False, loc="upper right", ncol=1)

fig.tight_layout()
out = "exp02_performance.png"
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
