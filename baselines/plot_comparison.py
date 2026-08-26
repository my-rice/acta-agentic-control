"""Agent-vs-baseline comparison figures, one per task.

  python plot_comparison.py                 # all three tasks
  python plot_comparison.py --task orca

Each figure has two panels:

  (a)  incumbent quality vs iteration -- one candidate each.  The iteration, not the
       training run, is the unit that is comparable across arms: a candidate costs 1
       run on cartpole and 3 on the PPO tasks, and on exp02 either 1 or 3 depending
       on whether it was promoted.  Linear, so axis distance is proportional to
       iterations; the panel is wide to keep the early iterations legible, since
       every arm's real movement happens in its first few.
  (b)  the held-out champion metric per arm -- the winner's-curse-free number of
       REPORT.md 3.2.  Screening scores are never plotted here.

The figures carry no title, subtitle or footnote: everything descriptive lives in
the captions written to COMPARISON.md beside the table view, so the PNGs drop into
a paper unmodified.

The agent branch per task is `AGENT_BRANCHES` below.  It differs from
`baselines.TASKS[...]["agent_branch"]` for `orca`: this figure compares against
`orca_tracking_tuning/exp02`, whose protocol scores each candidate at a single
seed and only pays for the 3-seed confirm on a promotion, while `exp03` (and both
sampler arms) score every candidate at 3 seeds.  `run_cost` accounts for that; the
y axis does not, so the orca panel's caption carries the caveat.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import re
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

from baselines import HERE, REPO, TASKS
from report import arm_methods, load_baseline, score_of, _f

# The agent branch each task is compared against.
AGENT_BRANCHES = {
    "cartpole": "archive/cartpole_tuning-exp01",   # branch deleted; tag keeps it reachable
    "orca": "orca_tracking_tuning/exp02",
    "orca_inhand": "orca_inhand_tuning/exp04",
}

# Statuses that mark a row as the agent's incumbent.  `keep-confirmed` is exp02's
# label for a keep that survived the 3-seed variance guard; `report.py` predates
# it and would silently drop exp02's actual champion.
INCUMBENT = ("keep", "keep-confirmed", "baseline")

# Validated categorical slots 1/2/3 (references/palette.md), all-pairs clean in
# light mode against this surface: worst CVD dE 9.2, worst normal-vision dE 24.0.
# NOT the green/grey/blue of report.py -- grey sits under the chroma floor (it
# reads as the muted ink it shares a hex with) and grey<->green measures dE 14.6,
# below the 15 normal-vision floor.  Slot 3 (aqua) is 2.74:1 on this surface, so
# every arm is also direct-labelled at its trace end: colour never carries
# identity alone here.
ARMS = {"agent": "#2a78d6", "random": "#eb6834", "bo": "#1baf7a"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = (
    "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7")
ARM_LABEL = {"agent": "agent", "random": "random", "bo": "BO (TPE)"}


# --------------------------------------------------------------------------- #
# data

def read_tsv(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def load_agent(task: str, branch: str) -> list[dict]:
    out = subprocess.run(["git", "show", f"{branch}:{TASKS[task]['dir']}/results.tsv"],
                         cwd=str(REPO), capture_output=True, text=True, check=True).stdout
    rows = read_tsv(out)
    for r in rows:
        r["method"] = "agent"
    return rows


def run_cost(task: str, row: dict) -> int:
    """Training runs one recorded row actually cost.

    A row carrying per-seed columns was scored at every seed in the task's
    CONFIRM set.  A single-seed row cost one run -- unless it is a
    `keep-confirmed`, where the promotion paid for the other two seeds as well.
    Sampler rows have no per-seed protocol of their own and always cost the full
    seed set.
    """
    n_seeds = len(TASKS[task]["seeds"] or [None])
    if row.get("method") != "agent":
        return n_seeds
    if any(row.get(c) not in (None, "", "NA") for c in ("score_seedB", "score_seedC")):
        return n_seeds
    return n_seeds if row.get("status") == "keep-confirmed" else 1


def feasible(row: dict) -> bool:
    return str(row.get("feasible", "")).lower() == "true"


def sel_key(task: str, row: dict) -> tuple:
    """The task's selection order as a sort key -- smaller is better.

    cartpole is lexicographic (cartpole/PROGRAM.md:184): max `success_rate`, then
    min `mean_cost` (tie-break 1), then min `time_to_upright` (tie-break 2).  The
    tie-breaks decide which config an arm actually ships once success_rate
    saturates at 1.0, which on this task is nearly always.
    """
    s = score_of(task, row)
    if task == "cartpole":
        return (-s, _f(row.get("mean_cost")), _f(row.get("time_to_upright")))
    return (s,) if TASKS[task]["direction"] == "minimize" else (-s,)


def incumbent_rows(task: str, rows: list[dict]) -> list[tuple[int, dict]]:
    """(iteration, the row that is the incumbent after it), 0-based iterations.

    The iteration is the comparable unit of search effort, not the training run: a
    candidate costs 1 run on cartpole and 3 on the PPO tasks, and on
    `orca_tracking_tuning/exp02` it costs 1 or 3 depending on whether the candidate
    was promoted.  `run_cost` still reports the compute each arm spent, in the
    table view.

    Returning the row, not just its score, is what lets the secondary-metric
    panels report `mean_cost` and `time_to_upright` *of the config the selection
    rule chose*.  Tracking those independently would draw a running minimum that
    belongs to no single candidate and that no arm ever shipped.

    For the agent only rows it kept can become the incumbent: its protocol resets
    to the best kept commit after a discard, so a discarded row is a config it
    explicitly rejected and never shipped.  The samplers have no keep/discard
    protocol -- the `status` column of their TSV is only a vs-baseline label -- so
    every candidate they drew is eligible.  On cartpole the wall-clock
    feasibility gate is applied first, per cartpole/PROGRAM.md.
    """
    is_agent = any(r.get("method") == "agent" for r in rows)
    out, best = [], None
    for n, r in enumerate(rows):
        # exp02's results.tsv predates the `iter` column; its row order is the
        # iteration order, so the enumeration index is the same number.
        it = int(r["iter"]) if str(r.get("iter", "")).strip().isdigit() else n
        eligible = score_of(task, r) is not None
        if eligible and is_agent:
            eligible = r.get("status") in INCUMBENT
        if eligible and task == "cartpole":
            eligible = feasible(r)
        if eligible and (best is None or sel_key(task, r) < sel_key(task, best)):
            best = r
        if best is not None:
            out.append((it, best))
    return out


def incumbent_trace(task: str, rows: list[dict]) -> tuple[list[int], list[float]]:
    """The incumbent's primary metric per iteration."""
    pairs = incumbent_rows(task, rows)
    return [it for it, _ in pairs], [score_of(task, r) for _, r in pairs]


def agent_champion(task: str, rows: list[dict]) -> tuple[dict | None, float | None]:
    """The agent's final incumbent and its held-out metric, off its own branch."""
    test_col = next(c for c, _ in TASKS[task]["columns"] if c.startswith("test_"))
    keeps = [r for r in rows if r.get("status") in INCUMBENT]
    row = keeps[-1] if keeps else None
    with_test = [r for r in keeps if r.get(test_col) not in (None, "", "NA")]
    # The agent records the held-out metric only on the run it shipped; if its
    # last keep is not that run, fall back to the last keep that has one.
    src = row if (row and row.get(test_col) not in (None, "", "NA")) else \
        (with_test[-1] if with_test else None)
    return row, (_f(src.get(test_col)) if src else None)


CHAMP_HEAD = re.compile(r"^(\w+) champion \(iter (\d+)\)")
CHAMP_VALS = re.compile(r"(\w+)=([-\d.eE]+)")


def baseline_champions(task: str) -> dict[str, list[dict]]:
    """Held-out repeats per arm, parsed from champion.log.

    champion.log is the record of the held-out re-evaluation; the numbers are not
    in the TSVs (those hold screening scores only) and reproducing them costs a
    GPU-hours re-run, so it is read rather than recomputed.
    """
    log = HERE / "results" / task / "champion.log"
    out: dict[str, list[dict]] = {}
    arm = None
    for line in log.read_text().splitlines() if log.exists() else []:
        if m := CHAMP_HEAD.match(line):
            arm = m.group(1)
            out[arm] = []
        elif arm and line.startswith("  repeat "):
            out[arm].append({k: float(v) for k, v in CHAMP_VALS.findall(line)
                             if k != "repeat"})
    return {a: v for a, v in out.items() if v}


# --------------------------------------------------------------------------- #
# figure

# Each panel is written to its own file, sized for one subfloat of a LaTeX figure.
# No (a)/(b) tag and no title: the subcaptions carry those.  Common height so a
# trace and a bar panel line up when set side by side; the trace is wider because
# it has 60 x positions to resolve on a linear axis and the bar panel has 3.
TRACE_SIZE = (125 / 25.4, 66 / 25.4)
BAR_SIZE = (78 / 25.4, 66 / 25.4)
PANEL_SIZE = (92 / 25.4, 66 / 25.4)


def new_fig(size=PANEL_SIZE):
    fig, ax = plt.subplots(figsize=size, dpi=300)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    return fig, ax


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return path


def better(task: str) -> str:
    return ("higher is better" if TASKS[task]["direction"] == "maximize"
            else "lower is better")


def spread_labels(ax, ends: list[tuple], min_sep_pt: float) -> list[tuple]:
    """Nudge end-of-trace labels apart, in points, only where they'd collide.

    Labels sharing an x are the ones at risk, so each such group is separated on
    the y axis to `min_sep_pt` and then re-centred on where it started, which
    keeps every label next to its own trace end.  Yields (x, y, dy_points, ...).
    """
    per_pt = ax.figure.dpi / 72.0
    out = []
    for x in {e[0] for e in ends}:
        grp = sorted((e for e in ends if e[0] == x),
                     key=lambda e: ax.transData.transform((e[0], e[1]))[1])
        pos = [ax.transData.transform((e[0], e[1]))[1] for e in grp]
        adj = list(pos)
        for k in range(1, len(adj)):
            adj[k] = max(adj[k], adj[k - 1] + min_sep_pt * per_pt)
        shift = (sum(pos) - sum(adj)) / len(adj)
        out += [(e[0], e[1], (a + shift - p) / per_pt, e[2], e[3])
                for e, p, a in zip(grp, pos, adj)]
    return out


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=MUTED, labelsize=6.5, length=2.5, width=0.6)


def panel_trace(ax, task: str, agent: list[dict], bl: list[dict],
                base_row: dict | None) -> None:
    cfg = TASKS[task]
    ends = []
    for arm, color in ARMS.items():
        labels = ["agent"] if arm == "agent" else arm_methods(bl, arm)
        for j, m in enumerate(labels):
            rows = agent if arm == "agent" else [r for r in bl if r.get("method") == m]
            if not rows:
                continue
            # Only evaluations that were actually run are plotted.  report.py
            # prepends the baseline row to each sampler arm so all curves start
            # together, but the samplers never evaluated the baseline config, and
            # the segment it draws lies exactly along the baseline reference line
            # below -- three arms overplotted on a line that already says it.
            xs, ys = incumbent_trace(task, rows)
            if not xs:
                continue
            lead = j == 0
            ax.step(xs, ys, where="post", color=color, solid_capstyle="butt",
                    lw=1.6 if lead else 0.8, alpha=1.0 if lead else 0.4,
                    label=ARM_LABEL[arm] if lead else None, zorder=3 if lead else 2)
            if lead:
                ends.append((xs[-1], ys[-1], ARM_LABEL[arm], color))

    if base_row is not None and (b := score_of(task, base_row)) is not None:
        ax.axhline(b, color=MUTED, lw=0.6, ls=(0, (1, 2)), zorder=1)
        ax.annotate("baseline", (1.0, b), xycoords=("axes fraction", "data"),
                    fontsize=6, color=MUTED, va="bottom", ha="right",
                    xytext=(0, 2), textcoords="offset points")

    ax.margins(y=0.14)
    # Linear so distance on the axis is proportional to iterations.  The headroom
    # past 59 is for the end-of-trace values, which sit to the right of each end.
    ax.set_xlim(-2, 68)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])

    # Final value at each arm's trace end, in that arm's colour: the legend names
    # the arms, so repeating the name here would say it twice.  The coloured value
    # beside each line is also the documented relief for slot 3's sub-3:1 contrast
    # against this surface.  Placed after the limits are fixed, because whether two
    # labels collide is a question
    # about points on screen, not about the metric: on cartpole all three arms
    # finish on 1.000 and must be spread, while on orca_inhand `random` 0.233 and
    # `BO` 0.215 are far enough apart to leave alone.
    last = max((e[0] for e in ends), default=0)
    for x, y, dy, text, color in spread_labels(ax, ends, min_sep_pt=8.0):
        # An arm that stopped early has the longer-running arms' flat tails passing
        # through where its label would sit, so lift it clear of them.
        if x < last:
            dy += 9.0
        ax.scatter([x], [y], s=14, color=SURFACE, zorder=4)
        ax.scatter([x], [y], s=7, color=color, zorder=5)
        ax.annotate(f"{y:.3f}", (x, y), fontsize=6.5, color=color,
                    va="center", ha="left", xytext=(7, dy), textcoords="offset points",
                    zorder=6,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])
    ax.set_xlabel("iteration", fontsize=7.5, color=INK_2)
    ax.set_ylabel(f"incumbent {cfg['metric']}", fontsize=7.5, color=INK_2)
    leg = ax.legend(fontsize=6.5, labelcolor=INK_2, loc="best", handlelength=1.6,
                    borderpad=0.3, frameon=True, facecolor=SURFACE,
                    edgecolor="none", framealpha=0.93)
    for t in leg.get_texts():
        t.set_color(INK_2)


# Metrics that are not the selection metric but decide what an arm ships once the
# primary saturates.  (column, axis label, decimals, threshold).  Only cartpole
# has them: its primary hits 1.0 for almost every arm, so the tie-breaks carry the
# whole comparison.  The PPO tasks' metrics are already composites.
SECONDARY = {
    "cartpole": [
        ("mean_cost", "incumbent mean_cost", 2, None),
        ("time_to_upright", "incumbent time_to_upright  (s)", 2, None),
        ("plan_time_ms", "incumbent mean_plan_time_ms", 1, 20.0),
    ],
}


def panel_secondary(ax, task: str, agent: list[dict], bl: list[dict],
                    col: str, ylabel: str, dec: int, threshold: float | None) -> None:
    """A secondary metric of the incumbent, per iteration.

    The series is the value of `col` on whichever config the selection rule held at
    that iteration -- so it can rise, when an arm trades a tie-break away for a
    better `success_rate`.  That is the point of the panel and not an artefact.
    """
    ends = []
    for arm, color in ARMS.items():
        labels = ["agent"] if arm == "agent" else arm_methods(bl, arm)
        for j, m in enumerate(labels):
            rows = agent if arm == "agent" else [r for r in bl if r.get("method") == m]
            pairs = [(it, _f(r.get(col))) for it, r in incumbent_rows(task, rows)]
            pairs = [(it, v) for it, v in pairs if math.isfinite(v)]
            if not pairs:
                continue
            xs, ys = [it for it, _ in pairs], [v for _, v in pairs]
            lead = j == 0
            ax.step(xs, ys, where="post", color=color, solid_capstyle="butt",
                    lw=1.6 if lead else 0.8, alpha=1.0 if lead else 0.4,
                    label=ARM_LABEL[arm] if lead else None, zorder=3 if lead else 2)
            if lead:
                ends.append((xs[-1], ys[-1], ARM_LABEL[arm], color))

    if threshold is not None:
        ax.axhline(threshold, color=MUTED, lw=0.6, ls=(0, (1, 2)), zorder=1)
        ax.annotate(f"{threshold:g} ms budget", (1.0, threshold),
                    xycoords=("axes fraction", "data"), fontsize=6, color=MUTED,
                    va="bottom", ha="right", xytext=(0, 2), textcoords="offset points")

    ax.margins(y=0.14)
    ax.set_xlim(-2, 68)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    last = max((e[0] for e in ends), default=0)
    for x, y, dy, _, color in spread_labels(ax, ends, min_sep_pt=8.0):
        if x < last:
            dy += 9.0
        ax.scatter([x], [y], s=14, color=SURFACE, zorder=4)
        ax.scatter([x], [y], s=7, color=color, zorder=5)
        ax.annotate(f"{y:.{dec}f}", (x, y), fontsize=6.5, color=color, va="center",
                    ha="left", xytext=(7, dy), textcoords="offset points", zorder=6,
                    path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])
    ax.set_xlabel("iteration", fontsize=7.5, color=INK_2)
    ax.set_ylabel(ylabel, fontsize=7.5, color=INK_2)
    leg = ax.legend(fontsize=6.5, labelcolor=INK_2, loc="best", handlelength=1.6,
                    borderpad=0.3, frameon=True, facecolor=SURFACE,
                    edgecolor="none", framealpha=0.93)
    for t in leg.get_texts():
        t.set_color(INK_2)


# What panel (b) plots, per task: (key in champion.log, axis label, is the
# selection metric itself?).
#
# This MUST be the same quantity as the trace panel wherever it is measured.  The
# PPO scores are composites of a non-negative RMSE plus non-negative penalties
# (`reorient_score = orient_rmse + 1.0*drop_rate + 0.3*action_slew`,
# `track_score = track_rmse + 0.015*hold_vel_rmse`), so plotting the held-out RMSE
# *component* against the validation *composite* invites a comparison that is not
# just incomparable but visibly absurd -- the part reading larger than the whole.
# On orca_inhand it also inverted the result: by held-out RMSE, bo (0.2396) beats
# random (0.2530); by the held-out score it is the other way round (0.3047 vs
# 0.2707), because bo's champion buys RMSE with drop_rate and action_slew.
HELDOUT = {
    # log_key: the held-out value's key in champion.log.
    # val_col: the SAME quantity measured on the validation batch, as a column of
    #          both results.tsv and baseline_results.tsv.  The panel plots the pair,
    #          so these two must name one quantity measured on two batches --
    #          otherwise the panel repeats the very mismatch it exists to explain.
    "cartpole": ("test_success_rate", "success_rate", "test_success_rate", True),
    # PENDING the gea re-run: orca/test.py now prints test_track_score, but the
    # agent's champion has not been re-scored yet, so the composite is not
    # available for all three arms.  Until it is, the pair is track_rmse on both
    # sides -- one quantity, two batches, internally consistent, and labelled as
    # the component it is.
    "orca": ("test_track_rmse", "track_rmse", "track_rmse", False),
    "orca_inhand": ("reorient_score", "reorient_score", "reorient_score", True),
}

# The agent's held-out COMPOSITE, where its results.tsv carries only the RMSE
# component.  Sourced from the tuning branch's own journal, not recomputed.
AGENT_HELDOUT = {
    "orca_inhand": (0.189516, "orca_inhand/search_journal.md:1432"),
}


def heldout_agent(task: str, rows: list[dict]) -> float | None:
    """Panel (b)'s agent value: the composite when recorded, else the TSV column."""
    if task in AGENT_HELDOUT:
        return AGENT_HELDOUT[task][0]
    return agent_champion(task, rows)[1]


def champion_pair(task: str, agent_rows: list[dict], bl: list[dict],
                  champs: dict[str, list[dict]], arm: str) -> tuple[float, float] | None:
    """(validation, held-out) for one arm's champion -- the same config, twice.

    Validation is the batch every arm selected on; held-out is a batch the
    selection never saw.  The difference between them is the screening's
    optimistic bias, which is the whole point of the panel.
    """
    log_key, val_col, _, _ = HELDOUT[task]
    if arm == "agent":
        pairs = incumbent_rows(task, agent_rows)
        held = heldout_agent(task, agent_rows)
        if not pairs or held is None:
            return None
        return _f(pairs[-1][1].get(val_col)), held
    vals, helds = [], []
    for m in arm_methods(bl, arm):
        rows = [r for r in bl if r.get("method") == m]
        reps = [r[log_key] for r in champs.get(m, []) if log_key in r]
        pairs = incumbent_rows(task, rows)
        if not reps or not pairs:
            continue
        vals.append(_f(pairs[-1][1].get(val_col)))
        helds.append(float(np.mean(reps)))
    if not vals:
        return None
    return float(np.mean(vals)), float(np.mean(helds))


def panel_champion(ax, task: str, agent_rows: list[dict], bl: list[dict],
                   champs: dict[str, list[dict]]) -> None:
    """Each champion measured on both batches, as a gap.

    Replaces a plain bar of the held-out number, which stated a value that
    disagreed with the search trace and gave the reader nothing to explain the
    disagreement with.  Here both measurements are on one row, so the gap is the
    mark and its direction reads directly.
    """
    _, _, label, _ = HELDOUT[task]
    maximize = TASKS[task]["direction"] == "maximize"
    pairs = {a: p for a in ARMS if (p := champion_pair(task, agent_rows, bl, champs, a))}
    order = [a for a in ARMS if a in pairs]
    ys = np.arange(len(order))[::-1]

    for y, arm in zip(ys, order):
        val, held = pairs[arm]
        color = ARMS[arm]
        ax.plot([val, held], [y, y], color=color, lw=1.4, zorder=2,
                solid_capstyle="butt")
        # Open = validation (what the search saw), filled = held-out (what it did
        # not).  Shape carries which batch, so the arm keeps one colour per row.
        ax.scatter([val], [y], s=26, facecolors=SURFACE, edgecolors=color,
                   linewidths=1.2, zorder=3)
        ax.scatter([held], [y], s=26, color=color, zorder=4)
        worse = (held < val) if maximize else (held > val)
        # Each label goes on the OUTER side of its own dot.  Keying the side to
        # val/held instead would collide whenever held-out lands left of
        # validation, which is every row on a maximize task.
        same = abs(val - held) < 1e-9
        for v in ((held,) if same else (val, held)):
            outer_left = v <= min(val, held)
            ax.annotate(f"{v:.4f}", (v, y), fontsize=6.5, color=INK_2, va="center",
                        ha="right" if outer_left else "left",
                        xytext=(-7 if outer_left else 7, 0),
                        textcoords="offset points",
                        path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])
        if worse and abs(val - held) > 1e-9:
            ax.annotate("worse", ((val + held) / 2, y), fontsize=5.6, color=MUTED,
                        va="bottom", ha="center", xytext=(0, 4),
                        textcoords="offset points")

    ax.set_yticks(ys)
    ax.set_yticklabels([ARM_LABEL[a] for a in order], fontsize=7, color=INK_2)
    ax.tick_params(axis="y", length=0)
    ax.grid(False, axis="y")
    ax.grid(True, axis="x", color=GRID, lw=0.5)
    ax.set_ylim(-0.75, len(order) - 0.25)
    flat = [v for p in pairs.values() for v in p]
    lo, hi = min(flat), max(flat)
    pad = max(hi - lo, hi * 0.06) * 0.55
    ax.set_xlim(max(0.0, lo - pad), hi + pad)
    # Tick only as far as the data: a success_rate cannot exceed 1.0, and the pad
    # would otherwise put 1.02 on the axis.
    ax.set_xticks([t for t in ax.get_xticks() if lo - pad <= t <= hi + 1e-9])
    ax.set_xlabel(label, fontsize=7.5, color=INK_2)
    handles = [plt.Line2D([], [], marker="o", ls="none", mfc=SURFACE, mec=INK_2,
                          mew=1.1, ms=4.4, label="validation (selected on)"),
               plt.Line2D([], [], marker="o", ls="none", color=INK_2, ms=4.4,
                          label="held-out (never seen)")]
    leg = ax.legend(handles=handles, frameon=False, fontsize=6.3, loc="best",
                    handlelength=1.0, borderpad=0.2, labelspacing=0.35,
                    handletextpad=0.4)
    for t in leg.get_texts():
        t.set_color(INK_2)


# Everything descriptive that used to be printed into the PNG.  Returns the main
# figure caption plus one subcaption per panel, which is the shape a two-subfloat
# LaTeX figure needs.
def caption(task: str) -> dict[str, str]:
    branch = AGENT_BRANCHES[task]
    cfg = TASKS[task]
    agent = load_agent(task, branch)
    champ_row, _ = agent_champion(task, agent)
    ident = (champ_row.get("iter") or champ_row.get("commit", "")[:7]) if champ_row else "?"
    per = len(cfg["seeds"] or [None])
    n_it = len(agent)
    runs = sum(run_cost(task, r) for r in agent)

    sub_trace = (
        f"Incumbent `{cfg['metric']}` ({better(task)}) against iteration, one "
        f"candidate each, linear. Dotted line is the untuned baseline, the "
        f"config every arm starts from. Only candidates an arm could actually adopt "
        f"enter its incumbent: for the agent that is the rows it kept, since its "
        f"protocol resets to the best kept commit after a discard.")
    _, val_col, _, is_metric = HELDOUT[task]
    sub_heldout = (
        f"Each arm's champion -- the single config it would ship -- measured twice. "
        f"The open marker is `{val_col}` on the **validation** batch, the data every "
        f"arm selected on, and is the same number the search trace ends at. The "
        f"filled marker is the same config re-scored on the **held-out** batch, "
        f"which the selection never saw. The line between them is the screening's "
        f"optimistic bias: picking the best of 60 noisy candidates flatters the "
        f"winner, so the held-out marker is the honest result and the gap length is "
        f"how much of each arm's apparent win was selection luck."
        + ("" if is_metric else
           f" Both markers are `track_rmse`, the RMSE component of `track_score`, "
           f"not the score: `orca/test.py` has been extended to print "
           f"`test_track_score` but the agent's champion has not yet been re-scored "
           f"on gea, so the composite is not yet available for all three arms. Using "
           f"the component keeps the two markers one quantity on two batches, which "
           f"is what this panel compares."))

    lead = (
        f"**Agentic tuning versus parametric search on `{task}`.** The agent arm is "
        f"`{branch}` ({n_it} candidates, {runs} training runs, final incumbent "
        f"{ident}); the two sampler arms each draw 60 candidates from the same declared "
        f"6-D distributions of `PREREGISTRATION.md`, so the sampler is the only "
        f"difference between them. A candidate costs "
        + (f"{per} training runs (seeds "
           f"{'/'.join(str(x) for x in cfg['seeds'])}) and is scored as their mean"
           if per > 1 else "one deterministic evaluation")
        + "; the iteration rather than the run is plotted so the arms are comparable.")

    caveats = {
        "cartpole": (
            "Each sampler arm is three independent searches (design seeds 0/1/2 for "
            "random, sampler seeds 0/1/2 for BO): the bold trace is the first, the two "
            "faint ones the others, and the held-out bar is their mean with the three "
            "values as dots. The agent arm is a single search. Candidates whose mean "
            "plan time exceeds the 20 ms control period are infeasible and cannot enter "
            "the incumbent however high they score."),
        "orca": (
            "The two arms do not use the same score estimator. `exp02` scores each "
            "candidate at one seed and pays for the 3-seed confirm only when promoting "
            "one, so its search-trace y values are the noisier single-seed estimate, "
            "while both sampler arms average 3 seeds throughout; the iteration axis is "
            "unaffected and so is the held-out panel. `exp03` is the 3-seed sibling of "
            "this branch if a like-for-like y axis is wanted."),
        "orca_inhand": (
            "`exp04` is the human-in-the-loop arm: its `search_journal.md` records user "
            "feedback before every iteration, including the delta-action interface that "
            "produced most of the gain, so it measures the framework with a human in "
            "the loop and is not an autonomous-agent result. `HAND_KP`, `HAND_KD` and "
            "`HAND_ACTION_SCALE` are frozen for this task and deliberately outside the "
            "declared space."),
    }
    out = {"main": lead + " " + caveats[task],
           "trace": sub_trace, "heldout": sub_heldout}

    # Secondary metrics get their own subcaptions, plus a main caption of their own
    # since they read as a separate figure from the primary comparison.
    if SECONDARY.get(task):
        out["secondary_main"] = (
            f"**Secondary metrics on `{task}`.** `success_rate` saturates at 1.000 for "
            f"almost every arm, so what each arm actually ships is decided by the "
            f"tie-breaks: `mean_cost` first, then `time_to_upright` "
            f"(`cartpole/PROGRAM.md`). Each series is that metric **on whichever "
            f"config the selection rule held at that iteration** -- not an independent "
            f"running minimum, which would describe a config no arm ever chose. A "
            f"series can therefore rise: an arm that finds a higher `success_rate` "
            f"adopts it even if the new config is costlier. BO does this at iteration "
            f"8 (success 0.10 -> 0.90, cost 8.66 -> 12.76) and recovers over iterations "
            f"30-47 once success saturates and cost becomes the active criterion; "
            f"random does it at iteration 9 (success 0.65 -> 1.00, cost 10.37 -> 11.18) "
            f"and never recovers, which is why its champion is the costliest of the "
            f"three. Same arms, colours and 60-candidate budgets as the "
            f"primary comparison; bold trace is each sampler's first of three "
            f"independent searches, faint ones the other two.")
        out["mean_cost"] = (
            "Integrated frozen quadratic cost of the incumbent, tie-break 1 (minimize). "
            "This is where the three arms actually differ: they tie at "
            "`success_rate` 1.000 but not here.")
        out["time_to_upright"] = (
            "Mean seconds for the incumbent to settle upright, tie-break 2 (minimize). "
            "Only consulted when `mean_cost` ties, so it is reported rather than "
            "decisive.")
        out["plan_time_ms"] = (
            "Mean per-step planning time of the incumbent against the 20 ms control "
            "period (dotted). This is not an objective -- it is the feasibility "
            "constraint, and a candidate over the line is excluded however well it "
            "scores. Headroom below the line matters because the gate is wall-clock "
            "and can flip under machine load.")
    return out


SUFFIX = {"trace": "search_trace", "heldout": "heldout_champion"}


def figures(task: str, out_dir: Path) -> dict[str, Path]:
    """The two panels, each as its own file for a LaTeX subfloat."""
    branch = AGENT_BRANCHES[task]
    agent = load_agent(task, branch)
    bl = load_baseline(task)
    base_row = next((r for r in agent if r.get("status") == "baseline"), None)

    fig, ax = new_fig(TRACE_SIZE)
    panel_trace(ax, task, agent, bl, base_row)
    fig.subplots_adjust(top=0.975, bottom=0.145, left=0.108, right=0.982)
    trace = save(fig, out_dir / f"{task}_{SUFFIX['trace']}.png")

    fig, ax = new_fig(BAR_SIZE)
    panel_champion(ax, task, agent, bl, baseline_champions(task))
    fig.subplots_adjust(top=0.975, bottom=0.145, left=0.21, right=0.975)
    heldout = save(fig, out_dir / f"{task}_{SUFFIX['heldout']}.png")

    out = {"trace": trace, "heldout": heldout}
    for col, ylabel, dec, thr in SECONDARY.get(task, []):
        fig, ax = new_fig(PANEL_SIZE)
        panel_secondary(ax, task, agent, bl, col, ylabel, dec, thr)
        fig.subplots_adjust(top=0.975, bottom=0.145, left=0.155, right=0.975)
        out[col] = save(fig, out_dir / f"{task}_secondary_{col}.png")
    return out


# --------------------------------------------------------------------------- #

def table(task: str) -> str:
    """The figure's table-view twin: every plotted number, as markdown."""
    branch = AGENT_BRANCHES[task]
    agent = load_agent(task, branch)
    bl = load_baseline(task)
    test_col = next(c for c, _ in TASKS[task]["columns"] if c.startswith("test_"))
    champs = baseline_champions(task)
    base_row = next((r for r in agent if r.get("status") == "baseline"), None)
    agent_test = heldout_agent(task, agent)
    hkey = HELDOUT[task][0]

    cap = caption(task)
    lines = [f"## `{task}`", "",
             f"![{task} search trace]({task}_{SUFFIX['trace']}.png)", "",
             f"**(a)** {cap['trace']}", "",
             f"![{task} held-out champion]({task}_{SUFFIX['heldout']}.png)", "",
             f"**(b)** {cap['heldout']}", "",
             cap["main"], ""]
    if SECONDARY.get(task):
        lines.append("### Secondary metrics")
        lines.append("")
        for tag, (col, *_ ) in zip("abc", SECONDARY[task]):
            lines += [f"![{task} {col}]({task}_secondary_{col}.png)", "",
                      f"**({tag})** {cap[col]}", ""]
        lines += [cap["secondary_main"], ""]
    lines += [f"### Table view — metric `{TASKS[task]['metric']}` "
             f"({TASKS[task]['direction']})", ""]
    if base_row is not None:
        lines += [f"Untuned baseline: `{score_of(task, base_row):.6f}` "
                  f"(agent branch iteration 0).", ""]
    # Every plotted number needs a table twin, so the secondary panels add their
    # final values as columns -- read off the same selected config the panels plot.
    sec = SECONDARY.get(task, [])
    head = ["arm", "source", "iterations", "training runs", "final incumbent"]
    head += [f"`{col}`" for col, *_ in sec] + [f"`{test_col}`"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def secondary_cells(rows: list[dict]) -> str:
        pairs = incumbent_rows(task, rows)
        final = pairs[-1][1] if pairs else {}
        return "".join(f" `{_f(final.get(col)):.{dec}f}` |" for col, _, dec, _ in sec)

    runs = sum(run_cost(task, r) for r in agent)
    _, ys = incumbent_trace(task, agent)
    lines.append(f"| agent | `{branch}` | {len(agent)} | {runs} | `{ys[-1]:.6f}` |"
                 + secondary_cells(agent)
                 + (f" `{agent_test:.6f}` |" if agent_test is not None else " — |"))
    for arm in ("random", "bo"):
        for m in arm_methods(bl, arm):
            rows = [r for r in bl if r.get("method") == m]
            _, ys = incumbent_trace(task, rows)
            reps = [r[hkey] for r in champs.get(m, []) if hkey in r]
            held = (f"`{np.mean(reps):.6f}`" + (f" (n={len(reps)})" if len(reps) > 1 else "")
                    ) if reps else "—"
            lines.append(f"| {m} | `baselines/exp01` | {len(rows)} | "
                         f"{sum(run_cost(task, r) for r in rows)} | `{ys[-1]:.6f}` |"
                         + secondary_cells(rows) + f" {held} |")
    return "\n".join(lines + [""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, action="append",
                    help="repeatable; default all three")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "comparison",
                    help="output directory for the figures and the table view")
    args = ap.parse_args()
    tasks = args.task or list(TASKS)

    md = ["# Agent vs. baseline comparison", "",
          "Figures from `plot_comparison.py`. Each task's two panels are separate PNGs, "
          "each sized for one subfloat of a two-up LaTeX figure, and carry no title, "
          "no (a)/(b) tag and no prose — the subcaptions and main caption below hold "
          "everything descriptive, and the table view holds every plotted number.", ""]
    for t in tasks:
        for path in figures(t, args.out).values():
            print(path)
        md.append(table(t))
    (args.out / "COMPARISON.md").write_text("\n".join(md))
    print(args.out / "COMPARISON.md")


if __name__ == "__main__":
    main()
