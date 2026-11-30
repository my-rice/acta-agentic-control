"""Paper figures for the orca_inhand case study (Fig. 4 and Fig. 5).

  python paper/orca_inhand_figures.py OUT_DIR      # from the repository root

Reads the campaigns' results.tsv straight from their git branches, and the
random/TPE sweeps from baselines/results/orca_inhand/.

Writes two PNGs:
  orca_inhand_traces.png    (a) ACTA (autonomous) vs random search vs TPE,
                            (b) incumbent of the autonomous and human-in-the-loop campaigns
  orca_inhand_progress.png  every candidate of (a) the autonomous and
                            (b) the human-in-the-loop campaign
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "baselines"))
from report import git_show, load_baseline  # noqa: E402

AUTO = "orca_inhand_auto/exp01"
HITL = "orca_inhand_tuning/exp04"
METRIC = "reorient_score"

# Colours and marks of the nanodrone figure.
GREEN, ORANGE, RED = "#0a914a", "#f0a300", "#ef4444"
DARK, DASH, GRID, TICK = "#555555", "#808080", "#dfdfdf", "#737373"
C_AUTO, C_HITL = "#1f5fa8", "#8e3fb0"
C_RANDOM, C_TPE = "#d9822b", "#2e9e8f"

# Matplotlib defaults, as in the carla_overtake figure: DejaVu Sans at 8 pt on a
# 7.2 in wide canvas, included at 0.7\linewidth.
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

AUTO_LABELS = [
    "Baseline", "L1 yaw penalty", "Two-scale yaw kernel", "Yaw-progress reward",
    "Observation history", "Minibatches 4→8", "Epochs 5→8", "Minibatches 8→16",
    "Kernel mix 0.35/0.65", "Kernel mix 0.65/0.35", "Initial std 0.3", "Target KL 0.02",
    "Initial std 0.7", "Discount 0.97", "Grasp weight 1.0", "Yaw weight 1.5",
    "Noise-free actor obs.", "Grasp weight 1.5", "Grasp weight 2.0",
    "Noise-free obs., grasp 1.5", "Grasp kernel std",
]
HITL_LABELS = [
    "Baseline", "Yaw kernel, L1, grasp", "L1 penalty, action rate", "Epochs, minibatches, KL",
    "Entropy, initial std", "Hidden layers", "Max log-std", "Delta actions",
    "Delta scale 0.2", "Delta scale 0.35", "Yaw kernel, L1", "Privileged critic",
    "Lookahead: next goal", "Lookahead: all goals", "Hold-accuracy reward",
    "Yaw-rate reward", "Obs. history", "Grasp weight 0.25", "Discount 0.97",
    "Grasp, risk critic", "All goals, grasp, risk",
]


def load(branch: str) -> list[dict]:
    text = git_show(branch, "orca_inhand/results.tsv")
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def incumbent(rows: list[dict]) -> tuple[list[float], list[float]]:
    """Mean and s.e. of the incumbent after each iteration (keep rule of the campaign)."""
    mu, se, cur = [], [], None
    for r in rows:
        if r["status"] in ("baseline", "keep"):
            cur = (float(r[METRIC]), float(r["score_sem"]))
        mu.append(cur[0]); se.append(cur[1])
    return mu, se


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def progress(ax, rows: list[dict], labels: list[str], title: str) -> None:
    xs = range(len(rows))
    mu, _ = incumbent(rows)
    ax.step(xs, mu, where="post", color=DASH, ls=(0, (4, 2.5)), lw=1.2, zorder=2)
    style = {
        "baseline": dict(marker="s", s=34, facecolor="white", edgecolor=DARK, linewidth=1.2),
        "keep": dict(marker="o", s=26, color=GREEN),
        "tie": dict(marker="D", s=22, color=ORANGE),
        "discard": dict(marker="X", s=30, color=RED, linewidth=0),
    }
    for x, r in zip(xs, rows):
        y, e = float(r[METRIC]), float(r["score_sem"])
        ax.errorbar(x, y, yerr=e, fmt="none", ecolor="#bdbdbd", elinewidth=0.9, capsize=2, zorder=1)
        ax.scatter([x], [y], zorder=3, **style[r["status"]])
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{i}  {l}" for i, l in enumerate(labels)], rotation=50,
                       ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylabel("Validation cost")
    ax.set_title(title, loc="left")


def progress_figure(auto, hitl, out: Path) -> None:
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 6.4))
    progress(a1, auto, AUTO_LABELS, "(a) Autonomous campaign")
    progress(a2, hitl, HITL_LABELS, "(b) Human-in-the-loop campaign")
    fig.subplots_adjust(hspace=0.95)
    handles = [
        Line2D([], [], marker="s", ls="", mfc="white", mec=DARK, mew=1.2, ms=6, label="Baseline"),
        Line2D([], [], marker="o", ls="", color=GREEN, ms=6, label="Keep"),
        Line2D([], [], marker="D", ls="", color=ORANGE, ms=5, label="Tie"),
        Line2D([], [], marker="X", ls="", color=RED, mew=0, ms=7, label="Discard"),
        Line2D([], [], color=DASH, ls=(0, (4, 2.5)), lw=1.2, label="Incumbent"),
    ]
    a2.legend(handles=handles, loc="upper right", ncol=5, handletextpad=0.4,
              columnspacing=1.2)
    save(fig, out, "orca_inhand_progress")


def head_to_head(ax, auto: list[dict]) -> None:
    base = float(auto[0][METRIC])
    mu, _ = incumbent(auto)
    ax.step(range(len(mu)), mu, where="post", color=C_AUTO, lw=1.6, label="ACTA (autonomous)", zorder=3)
    bl = load_baseline("orca_inhand")
    for method, color, label in (("random", C_RANDOM, "Random search"), ("bo", C_TPE, "BO (TPE)")):
        rows = [r for r in bl if r.get("method") == method]
        ys, best = [base], base
        for r in rows:
            best = min(best, float(r[METRIC]))
            ys.append(best)
        ax.step(range(len(ys)), ys, where="post", color=color, lw=1.6, label=label, zorder=2)
    ax.axhline(base, color=DASH, ls=(0, (1, 2)), lw=0.8, zorder=1)
    ax.set_xlim(-1, 61)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Incumbent validation cost")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), handlelength=1.4,
              labelspacing=0.3, borderaxespad=0.3)
    ax.set_title("(a) ACTA versus parametric search", loc="left")


def hitl_vs_auto(ax, auto: list[dict], hitl: list[dict]) -> None:
    for rows, color, label in ((hitl, C_HITL, "ACTA, human-in-the-loop"),
                               (auto, C_AUTO, "ACTA, autonomous")):
        mu, se = incumbent(rows)
        xs = list(range(len(mu)))
        ax.fill_between(xs, [m - s for m, s in zip(mu, se)], [m + s for m, s in zip(mu, se)],
                        step="post", color=color, alpha=0.15, lw=0)
        ax.step(xs, mu, where="post", color=color, lw=1.6, label=label)
        keeps = [i for i, r in enumerate(rows) if r["status"] == "keep"]
        ax.scatter(keeps, [mu[i] for i in keeps], color=color, s=18, zorder=3)
    ax.set_xlim(-0.5, 20.5)
    ax.set_xticks(range(0, 21, 5))
    ax.set_xlabel("Iteration")
    ax.legend(loc="upper right", handlelength=1.4, labelspacing=0.3,
              borderaxespad=0.3)
    ax.set_title("(b) Autonomous versus human-in-the-loop", loc="left")


def traces_figure(auto, hitl, out: Path) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    head_to_head(a1, auto)
    hitl_vs_auto(a2, auto, hitl)
    a2.tick_params(labelleft=True)
    fig.subplots_adjust(wspace=0.22)
    save(fig, out, "orca_inhand_traces")


def main() -> None:
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    auto, hitl = load(AUTO), load(HITL)
    assert len(auto) == len(AUTO_LABELS) and len(hitl) == len(HITL_LABELS)
    traces_figure(auto, hitl, out)
    progress_figure(auto, hitl, out)


if __name__ == "__main__":
    main()
