"""Human-in-the-loop versus autonomous agentic tuning on `orca_inhand`.

  python plot_hitl_vs_auto.py

Two figures, each its own file, plus the table view of every plotted number.  As
in `plot_comparison.py`, each is sized for one subfloat of a two-up LaTeX figure
and carries no title and no (a)/(b) tag -- the subcaptions hold those:

  (a)  incumbent `val_reorient_score` vs iteration, one candidate each.  The
       iteration is the comparable unit of search effort -- a candidate costs the
       same 3 training runs on both arms -- and both arms were given the same
       21-iteration budget, so the two traces end at the same x.
  (b)  the checkpoint each campaign ships, measured on the validation batch it
       selected on and on the held-out batch the selection never saw.

Why this comparison is clean: `orca_inhand_auto/exp01`'s PROGRAM.md is a diff of
`orca_inhand_tuning/exp04`'s in which *only the human is removed*.  Both branches
fork from the same commit (`d0362b7`); `prepare.py`, `assets/`, `model.py`,
`train.py` and `test.py` are byte-identical at both iteration-0 commits, so the
metric, the three training seeds (3742/101/202), the 400-iteration compute budget
and the keep/tie/discard rule are all held fixed.  The two baselines therefore
differ (0.311938 vs 0.317347) only by PPO training noise, which is inside the
protocol's own +/-0.006 noise floor.

Everything descriptive lives in the captions written to HITL_VS_AUTO.md beside the
table view, so the PNGs drop into a paper unmodified.
"""
from __future__ import annotations

import csv
import io
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from baselines import HERE, REPO, TASKS
from plot_comparison import (AGENT_HELDOUT, GRID, INK_2, MUTED, SURFACE,
                             TRACE_SIZE, incumbent_rows, new_fig, save)
from report import _f, score_of

TASK = "orca_inhand"
MM = 1 / 25.4

# Wider than plot_comparison.BAR_SIZE, and with a bigger left margin.  That panel
# is sized for row labels the length of "agent" and "BO (TPE)"; these two rows are
# named "human-in-the-loop" and "autonomous", which need ~24 mm of margin and are
# clipped at BAR_SIZE.  The height matches, so the pair still sets two-up.
CHAMP_SIZE = (95 * MM, 66 * MM)
CHAMP_LEFT = 0.325

# The two arms, in reading order.  Validated categorical slots 1 and 2 of
# references/palette.md -- a documented subset of the first three slots, which
# clear the all-pairs gates in light mode against this surface (worst CVD dE 9.2,
# worst normal-vision dE 24.0) and both sit above 3:1 contrast on it.  Only two
# series are on screen, so hue is comfortable for everyone; each trace is direct-
# labelled at its end anyway, so colour never carries identity alone.
ARMS = {
    "hitl": {
        "branch": "orca_inhand_tuning/exp04",
        "label": "human-in-the-loop",
        "color": "#2a78d6",
    },
    "auto": {
        "branch": "orca_inhand_auto/exp01",
        "label": "autonomous",
        "color": "#eb6834",
    },
}


# --------------------------------------------------------------------------- #
# data

def load(branch: str) -> list[dict]:
    """One arm's results.tsv, read off its own branch rather than a checkout."""
    out = subprocess.run(
        ["git", "show", f"{branch}:{TASKS[TASK]['dir']}/results.tsv"],
        cwd=str(REPO), capture_output=True, text=True, check=True).stdout
    rows = list(csv.DictReader(io.StringIO(out), delimiter="\t"))
    for r in rows:
        # incumbent_rows() gates agent arms on the statuses they actually kept.
        r["method"] = "agent"
    return rows


def champion(rows: list[dict]) -> dict:
    """The final incumbent -- the one config the campaign would ship."""
    return incumbent_rows(TASK, rows)[-1][1]


def heldout(rows: list[dict]) -> float:
    """The shipped checkpoint's held-out COMPOSITE `test_reorient_score`.

    Never the held-out `orient_rmse`: that is one non-negative term of
    `reorient_score = orient_rmse + 1.0*drop_rate + 0.3*action_slew`, so plotting
    it opposite a validation composite puts the part against the whole (see
    plot_comparison.HELDOUT).  `exp01` records the composite in results.tsv;
    `exp04` predates that column and carries only the component, so its composite
    comes from AGENT_HELDOUT, which sources it to that branch's journal.
    """
    if v := champion(rows).get("test_reorient_score"):
        if v != "NA":
            return _f(v)
    return AGENT_HELDOUT[TASK][0]


def arm_data() -> dict[str, dict]:
    """Everything both panels plot, per arm."""
    out = {}
    for key, spec in ARMS.items():
        rows = load(spec["branch"])
        pairs = incumbent_rows(TASK, rows)
        champ = pairs[-1][1]
        out[key] = dict(
            spec,
            rows=rows,
            xs=[it for it, _ in pairs],
            ys=[score_of(TASK, r) for _, r in pairs],
            # The incumbent's own 3-seed standard error at each iteration.  This
            # is the quantity the protocol decides on: a candidate is a `keep`
            # only if it beats `mean_best - sem_best`, so +/-1 s.e. of the
            # incumbent IS the decision threshold, not a generic error bar.
            sems=[_f(r["score_sem"]) for _, r in pairs],
            champ=champ,
            base=score_of(TASK, rows[0]),
            # Panel (b) needs ONE checkpoint measured on two batches.  The trace
            # ends on the 3-seed *selection* mean, which is not a checkpoint --
            # it is an average over three of them -- so the like-for-like partner
            # of a held-out run on the seed-A checkpoint is that checkpoint's own
            # seed-A validation score, not the mean.  Both arms ship seed A.
            val=_f(champ["score_seedA"]),
            held=heldout(rows),
            keeps=(keeps := [r for r in rows if r.get("status") == "keep"]),
            # Panel (a) marks the keeps, which are the only iterations where the
            # incumbent actually moves; a marker on every iteration would dot the
            # flat tails and read as a dashed line.
            keep_pts=[(int(r["iter"]), score_of(TASK, r)) for r in keeps],
            keep_sems=[_f(r["score_sem"]) for r in keeps],
            n_it=len(rows),
        )
    return out


# --------------------------------------------------------------------------- #
# figure

def panel_trace(ax, data: dict) -> None:
    ends = []
    for d in data.values():
        # +/-1 s.e. of the incumbent, as a band on the same step geometry as the
        # line, so the noise is read against the trace instead of in a second
        # figure.  `step="post"` matches ax.step's `where="post"`; without it the
        # band would ramp diagonally across each hold while the line stays flat.
        lo = [y - e for y, e in zip(d["ys"], d["sems"])]
        hi = [y + e for y, e in zip(d["ys"], d["sems"])]
        ax.fill_between(d["xs"], lo, hi, step="post", color=d["color"],
                        alpha=0.16, lw=0, zorder=2)
        ax.step(d["xs"], d["ys"], where="post", color=d["color"], lw=1.6,
                solid_capstyle="butt", label=d["label"], zorder=3)
        # The steps ARE the keeps, and where they fall on the axis is the
        # comparison -- exp04 buys most of its gain by iteration 8, exp01 not
        # until 17.  Ringed in the surface colour, not outlined in a darker shade.
        kx = [x for x, _ in d["keep_pts"]]
        ky = [y for _, y in d["keep_pts"]]
        ax.scatter(kx, ky, s=30, color=SURFACE, zorder=4)
        ax.scatter(kx, ky, s=12, color=d["color"], zorder=5)
        ends.append((d["xs"][-1], d["ys"][-1], d["label"], d["color"]))

    # Both arms start from the same commit, so one reference line serves both; it
    # is drawn at their mean and the two values are 0.005 apart, inside the
    # protocol's own noise floor.
    b = sum(d["base"] for d in data.values()) / len(data)
    ax.axhline(b, color=MUTED, lw=0.6, ls=(0, (1, 2)), zorder=1)
    ax.annotate("shared baseline", (1.0, b), xycoords=("axes fraction", "data"),
                fontsize=6, color=MUTED, va="bottom", ha="right",
                xytext=(-2, 2), textcoords="offset points")

    # Selective direct labels: the two trace ends, and nothing else.  The legend
    # names the arms, so the label here is the value.
    for x, y, _, color in ends:
        ax.annotate(f"{y:.3f}", (x, y), fontsize=6.5, color=color, va="center",
                    ha="left", xytext=(7, 0), textcoords="offset points", zorder=6,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])

    ax.margins(y=0.13)
    ax.set_xlim(-0.9, 24.6)          # headroom past 20 for the end labels
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("iteration", fontsize=7.5, color=INK_2)
    ax.set_ylabel(f"incumbent {TASKS[TASK]['metric']}", fontsize=7.5, color=INK_2)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor=MUTED, alpha=0.28, lw=0))
    labels.append("$\\pm$1 s.e. over 3 seeds")
    leg = ax.legend(handles, labels, fontsize=6.5, loc="lower left",
                    handlelength=1.6, borderpad=0.35, frameon=True,
                    facecolor=SURFACE, edgecolor="none", framealpha=0.93)
    for t in leg.get_texts():
        t.set_color(INK_2)


def panel_champion(ax, data: dict) -> None:
    """Each shipped checkpoint on both batches, as a gap."""
    order = list(data)
    ys = range(len(order))[::-1]

    for y, key in zip(ys, order):
        d = data[key]
        val, held, color = d["val"], d["held"], d["color"]
        ax.plot([val, held], [y, y], color=color, lw=1.4, zorder=2,
                solid_capstyle="butt")
        # Open = validation (what the search saw), filled = held-out (what it did
        # not).  Shape carries the batch, so each arm keeps one colour per row.
        ax.scatter([val], [y], s=26, facecolors=SURFACE, edgecolors=color,
                   linewidths=1.2, zorder=3)
        ax.scatter([held], [y], s=26, color=color, zorder=4)
        for v in (val, held):
            left = v <= min(val, held)      # each label on the outer side of its dot
            ax.annotate(f"{v:.4f}", (v, y), fontsize=6.5, color=INK_2, va="center",
                        ha="right" if left else "left",
                        xytext=(-7 if left else 7, 0), textcoords="offset points",
                        path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])
        ax.annotate("worse" if held > val else "better", ((val + held) / 2, y),
                    fontsize=5.6, color=MUTED, va="bottom", ha="center",
                    xytext=(0, 4), textcoords="offset points")

    ax.set_yticks(list(ys))
    ax.set_yticklabels([data[k]["label"] for k in order], fontsize=7, color=INK_2)
    ax.tick_params(axis="y", length=0)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=GRID, lw=0.5)
    ax.set_ylim(-0.7, len(order) - 0.3)
    flat = [v for k in order for v in (data[k]["val"], data[k]["held"])]
    lo, hi = min(flat), max(flat)
    pad = (hi - lo) * 1.05
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_xlabel(f"shipped checkpoint's {TASKS[TASK]['metric']}",
                  fontsize=7.5, color=INK_2)
    handles = [plt.Line2D([], [], marker="o", ls="none", mfc=SURFACE, mec=INK_2,
                          mew=1.1, ms=4.4, label="validation (selected on)"),
               plt.Line2D([], [], marker="o", ls="none", color=INK_2, ms=4.4,
                          label="held-out (never seen)")]
    leg = ax.legend(handles=handles, frameon=False, fontsize=6.3, loc="lower right",
                    handlelength=1.0, borderpad=0.2, labelspacing=0.35,
                    handletextpad=0.4)
    for t in leg.get_texts():
        t.set_color(INK_2)


# Both panels take the size their counterpart has in plot_comparison.py, so this
# pair sets beside the agent-vs-sampler figures at the same scale.  The trace is
# the wider of the two: it has 21 x positions to resolve and the other has 2.
def figures(data: dict, out_dir: Path) -> dict[str, Path]:
    """The two panels, each as its own file for a LaTeX subfloat."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{TASK}_hitl_vs_auto"

    fig, ax = new_fig(TRACE_SIZE)
    panel_trace(ax, data)
    fig.subplots_adjust(top=0.975, bottom=0.145, left=0.108, right=0.982)
    trace = save(fig, out_dir / f"{stem}_search_trace.png")

    fig, ax = new_fig(CHAMP_SIZE)
    panel_champion(ax, data)
    fig.subplots_adjust(top=0.975, bottom=0.145, left=CHAMP_LEFT, right=0.972)
    heldout_png = save(fig, out_dir / f"{stem}_heldout_champion.png")

    return {"trace": trace, "heldout": heldout_png}


# --------------------------------------------------------------------------- #
# table view -- the figure's accessible twin: every plotted number, as markdown

def sigma(h: dict, a: dict) -> float:
    """The final gap in units of the two arms' combined standard error."""
    return abs(a["ys"][-1] - h["ys"][-1]) / math.hypot(h["sems"][-1], a["sems"][-1])


def markdown(data: dict, pngs: dict[str, Path]) -> str:
    h, a = data["hitl"], data["auto"]
    runs = len(TASKS[TASK]["seeds"])
    gain = lambda d: 100 * (d["base"] - d["ys"][-1]) / d["base"]

    lines = [
        "# Human-in-the-loop vs. autonomous agentic tuning — `orca_inhand`", "",
        f"![search trace]({pngs['trace'].name})", "",
        f"**(a)** Incumbent `{TASKS[TASK]['metric']}` (lower is better) against "
        "iteration, one candidate each, linear. Only candidates an arm could "
        "actually adopt enter its incumbent — the rows it kept — since both "
        "protocols reset to the best kept commit after a `discard` or a `tie`. "
        "Markers are the keeps. The band is ±1 standard error of the incumbent "
        "over the three training seeds — the protocol's own decision threshold "
        "rather than a generic error bar, since a candidate is a `keep` only if "
        "it beats `mean_best − sem_best`. The dotted line is the untuned baseline "
        "both arms fork from; the two measured it at 0.311938 and 0.317347, a "
        "difference inside that same noise floor, so it is drawn once at their "
        "mean.", "",
        "**(b)** The single checkpoint each campaign ships, measured twice. The "
        "open marker is its `reorient_score` on the **validation** batch the "
        "search selected on; the filled marker is the same checkpoint re-scored on "
        "the **held-out** batch (`TEST_SEED = 24601`, 2048 envs) that the selection "
        "never saw, and the line between them is the generalisation gap. Both arms "
        "ship their seed-A checkpoint, so the open marker is that checkpoint's own "
        "seed-A score rather than the 3-seed selection mean panel (a) ends on — "
        "a mean is an average over three checkpoints and cannot be re-scored as "
        "one. All four numbers are in the table below.", "",
        f"![held-out champion]({pngs['heldout'].name})", "",
        "**Agentic tuning with and without a human in the loop, at equal compute.** "
        f"Both arms run the same task under the same protocol for the same "
        f"{h['n_it']}-iteration budget ({h['n_it'] * runs} training runs each, "
        f"3 seeds per candidate: {'/'.join(str(s) for s in TASKS[TASK]['seeds'])}), "
        "and both fork from commit `d0362b7`, where `prepare.py`, `assets/`, "
        "`model.py`, `train.py` and `test.py` are byte-identical. "
        "`orca_inhand_auto/exp01`'s `PROGRAM.md` is a diff of "
        "`orca_inhand_tuning/exp04`'s in which the human-in-the-loop step is "
        "replaced by a written per-iteration self-report: **the removal of the "
        "human is the only manipulation**, so the metric, the seeds, the "
        "400-iteration compute budget and the `keep`/`tie`/`discard` rule are all "
        "held fixed.", "",
        "The two arms invert between the panels. On the batch they selected on the "
        f"human-in-the-loop arm is {100 * (a['ys'][-1] - h['ys'][-1]) / a['ys'][-1]:.1f}% "
        f"ahead ({h['ys'][-1]:.6f} vs {a['ys'][-1]:.6f}), and it gets there far "
        f"earlier — most of its gain lands at iterations 7-8, where the user "
        f"proposed the delta-action interface, against iteration 17 for the "
        f"autonomous arm. On the held-out batch the order reverses: "
        f"{a['held']:.6f} for the autonomous arm against {h['held']:.6f}, a "
        f"{100 * (h['held'] - a['held']) / h['held']:.1f}% lead. Read panel (b) "
        "before panel (a): one held-out evaluation per arm is a single measurement, "
        "so the reversal is worth reporting but not worth much weight.", "",
        "**What the bands add: the final gap is not resolved at three seeds.** The "
        f"two arms' closing bands overlap on [{max(h['ys'][-1] - h['sems'][-1], a['ys'][-1] - a['sems'][-1]):.6f}, "
        f"{min(h['ys'][-1] + h['sems'][-1], a['ys'][-1] + a['sems'][-1]):.6f}]. "
        f"The {a['ys'][-1] - h['ys'][-1]:.6f} difference is {sigma(h, a):.2f}× the "
        "combined standard error, so a two-sample reading does not separate them; "
        "by the protocol's own one-sided rule it does, since "
        f"{h['ys'][-1]:.6f} < {a['ys'][-1] - a['sems'][-1]:.6f}. Both readings are "
        "reported because they disagree, and neither is a significance test. "
        "The clearer difference in panel (a) is not the endpoint but the "
        f"dispersion: the human-in-the-loop arm's s.e. stays between "
        f"{min(h['keep_sems']):.4f} and {max(h['keep_sems']):.4f} across its keeps, "
        f"while the autonomous arm's climbs from {a['keep_sems'][0]:.4f} to "
        f"{a['keep_sems'][-1]:.4f} — its own journal "
        "records the outcome distribution turning bimodal on the noise-free-"
        "observation candidates, which three seeds cannot resolve.", "",
        f"### Table view — metric `{TASKS[TASK]['metric']}` (minimize)", "",
        "| | human-in-the-loop | autonomous |",
        "|---|---|---|",
        f"| branch | `{h['branch']}` | `{a['branch']}` |",
        f"| iterations | {h['n_it']} | {a['n_it']} |",
        f"| training runs | {h['n_it'] * runs} | {a['n_it'] * runs} |",
        f"| baseline (iter 0, 3-seed mean) | `{h['base']:.6f}` | `{a['base']:.6f}` |",
        f"| keeps | {len(h['keeps'])} (iters {', '.join(r['iter'] for r in h['keeps'])}) "
        f"| {len(a['keeps'])} (iters {', '.join(r['iter'] for r in a['keeps'])}) |",
        f"| shipped iteration | {h['champ']['iter']} (`{h['champ']['commit']}`) "
        f"| {a['champ']['iter']} (`{a['champ']['commit']}`) |",
        f"| final incumbent, 3-seed mean *(panel a)* | `{h['ys'][-1]:.6f}` "
        f"| `{a['ys'][-1]:.6f}` |",
        f"| its standard error *(panel a, band)* | `±{h['sems'][-1]:.6f}` "
        f"| `±{a['sems'][-1]:.6f}` |",
        "| s.e. at each keep | "
        + ", ".join(f"`{e:.6f}`" for e in h["keep_sems"]) + " | "
        + ", ".join(f"`{e:.6f}`" for e in a["keep_sems"]) + " |",
        f"| improvement on baseline | {gain(h):.1f}% | {gain(a):.1f}% |",
        f"| shipped checkpoint, validation *(panel b, open)* | `{h['val']:.6f}` "
        f"| `{a['val']:.6f}` |",
        f"| shipped checkpoint, held-out *(panel b, filled)* | `{h['held']:.6f}` "
        f"| `{a['held']:.6f}` |", "",
        f"`exp04`'s held-out composite is not in its `results.tsv` — that column "
        f"was added after the campaign closed, so the branch records only the "
        f"`orient_rmse` component and the composite is read from "
        f"`{AGENT_HELDOUT[TASK][1]}`. `exp01` records it directly as "
        f"`test_reorient_score`.", "",
    ]
    return "\n".join(lines)


def main() -> None:
    out_dir = HERE / "results" / "comparison"
    data = arm_data()
    pngs = figures(data, out_dir)
    md = out_dir / "HITL_VS_AUTO.md"
    md.write_text(markdown(data, pngs))
    for path in pngs.values():
        print(path)
    print(md)


if __name__ == "__main__":
    main()
