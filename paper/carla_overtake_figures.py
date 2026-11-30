"""Paper figure for the carla_overtake case study (Fig. 6).

  python paper/carla_overtake_figures.py OUT_DIR      # from the repository root

Reads the traces of the two paper sessions straight from the branches
carla_overtake/paper/fast and carla_overtake/paper/cautious (see carla_overtake_data.py).

Writes the two panels of Fig. 6, as included by the paper (figures/...), plus PNG previews:
  carla_fig_traces.pdf   (top)    speed of the ego vehicle, baseline vs final iteration,
                                  passing phases of the tuned run shaded
  carla_fig_topdown.pdf  (bottom) trajectories on the tuning route in the CARLA frame,
                                  triangles where a lane change out of the ego lane starts

The plotting code is the one that produced the paper's figure (object-oriented
matplotlib, DejaVu Sans, 7.2 in wide, included at 0.7\\linewidth).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from carla_overtake_data import Session  # noqa: E402

C_FAST, C_SLOW, C_BASE = "#c0392b", "#2471a3", "#555555"
PDF_META = {"CreationDate": None}        # reproducible bytes


def save(fig: Figure, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.pdf", metadata=PDF_META)
    fig.savefig(out / f"{name}.png", dpi=110)


def lane_change_starts(st) -> list[int]:
    return [i for i in range(1, len(st)) if st[i] == "LC_LEFT" and st[i - 1] != "LC_LEFT"]


def traces_figure(fast: Session, slow: Session, out: Path) -> None:
    fig = Figure(figsize=(7.2, 4.6))
    axes = fig.subplots(2, 1, sharex=False)
    for ax, s, col, name in ((axes[0], fast, C_FAST, "Fast driver"),
                             (axes[1], slow, C_SLOW, "Cautious / slow driver")):
        last = s.tuning[-1]
        b, f = s.trace(s.tuning[0]), s.trace(last)
        ax.plot(b["t"], b["X"][:, 3], color=C_BASE, lw=1.2, label="baseline (iteration 0)")
        ax.plot(f["t"], f["X"][:, 3], color=col, lw=1.4, label=f"after tuning (iteration {last})")
        ax.plot(f["t"], f["X_ref"][:, 3], color=col, lw=0.9, ls=":", alpha=0.8,
                label="reference $v_{\\mathrm{ref}}$ (tuned)")
        # shade the passing phases of the tuned run
        in_pass = np.isin(f["planner_states"], ["LC_LEFT", "PASS", "LC_RIGHT"])
        t = f["t"]
        start = None
        for i, flag in enumerate(in_pass):
            if flag and start is None:
                start = t[i]
            if (not flag or i == len(in_pass) - 1) and start is not None:
                ax.axvspan(start, t[i], color=col, alpha=0.08, lw=0)
                start = None
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_ylabel("speed [m/s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower right")
    axes[1].set_xlabel("time [s]")
    fig.tight_layout()
    save(fig, out, "carla_fig_traces")


def topdown_figure(fast: Session, slow: Session, out: Path) -> None:
    fig = Figure(figsize=(7.2, 3.3))
    ax = fig.subplots(1, 1)
    b = fast.trace(fast.tuning[0])           # the baseline run (iteration 0 of the fast session)
    # lane centreline = reference positions while the baseline is in FOLLOW
    fol = b["planner_states"] == "FOLLOW"
    ax.plot(b["X_ref"][fol, 0], b["X_ref"][fol, 1], ".", color="#bbbbbb", ms=2,
            label="lane centreline (route)")
    # fleet start positions (drawn first, so the lane-change markers stay on top)
    F = b["fleet_X"][0]
    ax.plot(F[[0, 4]], F[[1, 5]], "s", color="#e67e22", ms=7, mec="k", mew=0.5,
            label="slow cars at $t=0$", zorder=2)
    for s, col, name in ((fast, C_FAST, "fast driver, final"),
                         (slow, C_SLOW, "cautious driver, final")):
        tr = s.trace(s.tuning[-1])
        ax.plot(tr["X"][:, 0], tr["X"][:, 1], color=col, lw=1.4, label=name, zorder=3)
        starts = lane_change_starts(tr["planner_states"])
        ax.plot(tr["X"][starts, 0], tr["X"][starts, 1], "v", color=col, ms=8, mec="k",
                mew=0.6, zorder=6)
    tr = b
    ax.plot(tr["X"][:, 0], tr["X"][:, 1], color=C_BASE, lw=1.0, ls="--", label="baseline", zorder=3)
    starts = lane_change_starts(tr["planner_states"])
    ax.plot(tr["X"][starts, 0], tr["X"][starts, 1], "v", color=C_BASE, ms=8, mec="k", mew=0.6,
            zorder=6)
    ax.plot(tr["X"][0, 0], tr["X"][0, 1], "o", color="k", ms=5, label="start")
    ax.annotate("finish", (tr["X"][-1, 0], tr["X"][-1, 1]), textcoords="offset points",
                xytext=(6, -12), fontsize=8)
    ax.annotate("corner", (334, 326), textcoords="offset points", xytext=(8, 4), fontsize=8)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("$x$ [m]")
    ax.set_ylabel("$y$ [m]  (CARLA frame, $y$ south)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper left", ncol=1,
              title="$\\blacktriangledown$ = lane change starts", title_fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "carla_fig_topdown")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    fast, slow = Session("fast"), Session("cautious")
    traces_figure(fast, slow, out)
    topdown_figure(fast, slow, out)
    print("wrote", ", ".join(f"{n}.pdf" for n in ("carla_fig_traces", "carla_fig_topdown")), "to", out)


if __name__ == "__main__":
    main()
