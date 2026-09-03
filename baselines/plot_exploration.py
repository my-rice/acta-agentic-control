"""Per-iteration exploration record of the baseline sweeps alone -- no agent arm.

  python plot_exploration.py                 # all three tasks
  python plot_exploration.py --task orca

One figure per task, one panel per sampler (`random` | `bo`), sharing a y axis so
the two searches are read against each other directly.  Each panel shows every
candidate the sampler drew at the iteration it drew it, plus that arm's
best-so-far incumbent.

The x axis is the **iteration** -- one candidate -- not the training run.  On the
two PPO tasks a candidate costs 3 training runs (seeds 3742/101/202) and the
plotted score is their mean, with the 3-seed sem drawn as a whisker; on cartpole a
candidate is one deterministic evaluation and there is nothing to average.

What the panels are for: whether the sampler concentrated.  `random` draws from a
fixed distribution forever, so its candidate cloud should look the same at
iteration 55 as at iteration 5.  `bo` spends its first 10 draws seeding the TPE
model (`n_startup_trials=10`, marked on the panel) and should visibly tighten
around the incumbent after that.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

from baselines import HERE, TASKS
from report import arm_methods, load_baseline, score_of, _f
from plot_comparison import (ARMS, ARM_LABEL, AXIS, INK_2, MUTED, SURFACE,
                             better, feasible, new_fig, save, style)

N_STARTUP = 10          # baselines.py: TPESampler(..., n_startup_trials=10)


def by_iteration(task: str, rows: list[dict]) -> tuple[list, list, list, list]:
    """(iteration, score, sem, feasible) per candidate, in the order drawn."""
    out = []
    for r in rows:
        s = score_of(task, r)
        if s is None:
            continue
        sem = _f(r.get("score_sem"))
        out.append((int(r["iter"]), s, 0.0 if sem == float("inf") else sem,
                    feasible(r) if task == "cartpole" else True))
    out.sort(key=lambda t: t[0])
    return tuple(list(c) for c in zip(*out)) if out else ([], [], [], [])


def incumbent(task: str, its: list[int], ys: list[float],
              ok: list[bool]) -> tuple[list[int], list[float]]:
    """Running best over candidates.  cartpole gates on feasibility first."""
    maximize = TASKS[task]["direction"] == "maximize"
    xs, out, best = [], [], None
    for i, y, f in zip(its, ys, ok):
        if f and (best is None or (y > best if maximize else y < best)):
            best = y
        if best is not None:
            xs.append(i)
            out.append(best)
    return xs, out


def panel(ax, task: str, bl: list[dict], arm: str, base: float | None,
          ylim: tuple[float, float, float]) -> None:
    color = ARMS[arm]
    methods = arm_methods(bl, arm)
    for j, m in enumerate(methods):
        its, ys, sems, ok = by_iteration(task, [r for r in bl if r.get("method") == m])
        if not its:
            continue
        # The 3-seed sem of each candidate, so the run-to-run noise the sampler is
        # choosing against is visible next to the spread it is choosing among.
        if any(sems):
            ax.errorbar(its, ys, yerr=sems, fmt="none", ecolor=color, elinewidth=0.6,
                        alpha=0.3, capsize=0, zorder=2)
        solid = [i for i, f in enumerate(ok) if f]
        hollow = [i for i, f in enumerate(ok) if not f]
        a = 0.75 if len(methods) == 1 else 0.4
        ax.scatter([its[i] for i in solid], [ys[i] for i in solid], s=9, color=color,
                   alpha=a, linewidths=0, zorder=3)
        # Infeasible candidates are hollow, not a second colour: shape carries the
        # distinction so the arm keeps one identity per panel.
        ax.scatter([its[i] for i in hollow], [ys[i] for i in hollow], s=11,
                   facecolors="none", edgecolors=color, alpha=a, linewidths=0.6,
                   zorder=3)
        xs, inc = incumbent(task, its, ys, ok)
        ax.step(xs, inc, where="post", color=color, solid_capstyle="butt",
                lw=1.7 if j == 0 else 0.8, alpha=1.0 if j == 0 else 0.45,
                zorder=5 if j == 0 else 4,
                path_effects=[pe.withStroke(linewidth=2.6, foreground=SURFACE)]
                if j == 0 else None)
        if j == 0 and inc:
            ax.annotate(f"{inc[-1]:.3f}", (xs[-1], inc[-1]), fontsize=6.5, color=color,
                        va="center", ha="left", xytext=(4, 0),
                        textcoords="offset points", zorder=6,
                        path_effects=[pe.withStroke(linewidth=2.2, foreground=SURFACE)])

    if arm == "bo":
        ax.axvline(N_STARTUP - 0.5, color=AXIS, lw=0.6, zorder=1)
        ax.annotate("TPE model starts", (N_STARTUP - 0.5, 0.985),
                    xycoords=("data", "axes fraction"), fontsize=5.8, color=MUTED,
                    va="top", ha="left", xytext=(3, 0), textcoords="offset points")

    if base is not None:
        ax.axhline(base, color=MUTED, lw=0.6, ls=(0, (1, 2)), zorder=1)
        ax.annotate("baseline", (0.0, base), xycoords=("axes fraction", "data"),
                    fontsize=5.8, color=MUTED, va="bottom", ha="left",
                    xytext=(2, 2), textcoords="offset points")

    ax.set_xlabel("iteration", fontsize=7.5, color=INK_2)
    ax.set_xlim(-3, 78)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_ylabel(f"{TASKS[task]['metric']}", fontsize=7.5, color=INK_2)
    lo, hi, hi_data = ylim
    ax.set_ylim(lo, hi)
    # The legend headroom is deliberately empty, so tick it only up to the data:
    # a success_rate cannot exceed 1.0 and labelling 1.2 / 1.4 invents a range.
    ax.set_yticks([t for t in ax.get_yticks() if lo <= t <= hi_data + 1e-9])
    legend(ax, task, arm)


def legend(ax, task: str, arm: str) -> None:
    """Names every mark in the panel, so none is identified by colour alone.

    Each panel is now its own file, so the legend has to live inside the axes
    rather than as one strip shared across a two-up figure.
    """
    color = ARMS[arm]
    handles = [plt.Line2D([], [], marker="o", ls="none", color=color, ms=3,
                          label="candidate")]
    if task == "cartpole":
        handles.append(plt.Line2D([], [], marker="o", ls="none", mfc="none",
                                  mec=color, mew=0.7, ms=3.4,
                                  label="infeasible (>20 ms)"))
    handles.append(plt.Line2D([], [], color=color, lw=1.7, label="best so far"))
    leg = ax.legend(handles=handles, frameon=False, fontsize=6.5, loc="upper right",
                    handlelength=1.4, borderpad=0.2, labelspacing=0.35,
                    handletextpad=0.5)
    for t in leg.get_texts():
        t.set_color(INK_2)


def y_range(task: str, bl: list[dict], base: float | None) -> tuple[float, float, float]:
    """One y range for both panels.

    The panels used to share an axis via `sharey`; split into separate files they
    would each autoscale to their own arm, and the two searches would silently
    stop being comparable side by side in the paper.
    """
    vals = [] if base is None else [base]
    for arm in ("random", "bo"):
        for m in arm_methods(bl, arm):
            _, ys, sems, _ = by_iteration(task, [r for r in bl if r.get("method") == m])
            vals += [y + s for y, s in zip(ys, sems)] + [y - s for y, s in zip(ys, sems)]
    lo, hi = min(vals), max(vals)
    span, pad = hi - lo, (hi - lo) * 0.12
    # The legend sits upper-right.  On a minimize task the incumbent plateaus at the
    # bottom, so that corner is already empty; on a maximize task it plateaus at the
    # top and would be printed through, so reserve a legend's worth of headroom.
    head = span * 0.30 if TASKS[task]["direction"] == "maximize" else 0.0
    return lo - pad, hi + pad + head, hi


SUFFIX = {"random": "exploration_random", "bo": "exploration_bo"}


def figures(task: str, out_dir: Path) -> dict[str, Path]:
    """One file per sampler, each sized for a LaTeX subfloat."""
    bl = load_baseline(task)
    base = next((score_of(task, r) for r in bl if r.get("status") == "baseline"), None)
    if base is None:
        # The sampler TSVs carry no baseline row; take the reference off the
        # agent branch's iteration 0, which is the same untuned config.
        from plot_comparison import AGENT_BRANCHES, load_agent
        rows = load_agent(task, AGENT_BRANCHES[task])
        base = next((score_of(task, r) for r in rows if r.get("status") == "baseline"), None)

    ylim = y_range(task, bl, base)
    out = {}
    for arm in ("random", "bo"):
        fig, ax = new_fig()
        panel(ax, task, bl, arm, base, ylim)
        fig.subplots_adjust(top=0.975, bottom=0.135, left=0.165, right=0.975)
        out[arm] = save(fig, out_dir / f"{task}_{SUFFIX[arm]}.png")
    return out


# Everything descriptive that used to be printed into the PNG.
def caption(task: str) -> dict[str, str]:
    cfg = TASKS[task]
    per = len(cfg["seeds"] or [None])
    subs = {
        "random": ("Uniform random over the declared space: it draws from the same "
                   "fixed distribution at iteration 59 as at iteration 0, so the "
                   "candidate cloud is the null against which concentration is read."),
        "bo": (f"Optuna `TPESampler` over the same distributions. The vertical rule is "
               f"`n_startup_trials={N_STARTUP}`: candidates left of it are random draws "
               f"seeding the TPE model, so concentration can only appear to its right."),
    }
    lead = (
        f"**Baseline search on `{task}`, per iteration.** Every candidate each "
        f"sampler drew, at the iteration it drew it, with that arm's best-so-far "
        f"incumbent as the step line. Metric "
        f"`{cfg['metric']}` ({better(task)}); both panels share one y range so they "
        f"can be read against each other. A candidate costs "
        + (f"{per} training runs (seeds {'/'.join(str(x) for x in cfg['seeds'])}) and "
           f"is plotted as their mean, with the 3-seed sem as a whisker -- the "
           f"run-to-run noise the sampler is selecting against, next to the spread it "
           f"is selecting among"
           if per > 1 else "one deterministic evaluation, so there is nothing to average")
        + ". Because both arms draw from identical declared distributions, the "
        "sampler is the only difference between the panels.")

    caveats = {
        "cartpole": (
            "Three independent searches per sampler (design seeds 0/1/2 for random, "
            "sampler seeds 0/1/2 for BO); all three clouds are drawn together, the bold "
            "step is the first search's incumbent and the two faint ones the others. "
            "Hollow candidates exceeded the 20 ms control period and cannot become the "
            "incumbent however low they scored: 14/19/11 of random's draws and 17/13/7 "
            "of BO's. Candidate medians pooled over the three searches are 9.08 s for "
            "random against 4.03 s for BO: TPE pulls the cloud off the 10 s "
            "never-swings-up ceiling that random keeps drawing into, while random's "
            "median barely leaves it. The step line is the screening argmin over the 20 "
            "validation ICs; the evaluation is deterministic, so its optimism is over "
            "that finite IC set rather than run-to-run noise — the unbiased number is "
            "the held-out champion (40 ICs) in `COMPARISON.md`."),
        "orca": (
            "Candidate medians are 0.329 for random against 0.121 for BO: after its "
            "startup draws TPE collapses onto the incumbent, while random keeps drawing "
            "from the same distribution to iteration 59. The step line is the screening "
            "argmin, optimistically biased by the max-order statistic over 60 noisy "
            "candidates — the unbiased number is the held-out champion in "
            "`COMPARISON.md`. Note the measured noise floor for this task is sd 0.011, "
            "roughly a tenth of the spread being modelled."),
        "orca_inhand": (
            "Candidate medians are 0.407 for random against 0.299 for BO: TPE's cloud "
            "drops but never tightens the way it does on `orca`, consistent with a "
            "flatter landscape inside the declared space, and with BO's high tie-rate "
            "there (17 of 60). `HAND_KP`, `HAND_KD` and `HAND_ACTION_SCALE` are frozen "
            "for this task and deliberately outside the space. The step line is the "
            "screening argmin, optimistically biased over 60 noisy candidates; the "
            "unbiased number is the held-out champion in `COMPARISON.md`."),
    }
    return {"main": lead + " " + caveats[task], **subs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, action="append",
                    help="repeatable; default all three")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "comparison")
    args = ap.parse_args()
    md = ["# Baseline exploration, per iteration", "",
          "Figures from `plot_exploration.py`. Each task's two panels are separate "
          "PNGs, each sized for one subfloat of a two-up LaTeX figure, and carry no "
          "title, no (a)/(b) tag and no prose — the subcaptions and main caption below "
          "hold everything descriptive.", ""]
    # cartpole has no baseline sweep under the new metric yet, and its old-metric
    # results were removed, so there is nothing to plot for it until it is re-run.
    wanted = args.task or list(TASKS)
    for t in wanted:
        if not (HERE / "results" / t / "baseline_results.tsv").exists():
            print(f"skipping {t}: no baseline_results.tsv")
    for t in [t for t in wanted
              if (HERE / "results" / t / "baseline_results.tsv").exists()]:
        paths = figures(t, args.out)
        cap = caption(t)
        md.append(f"## `{t}`")
        for tag, arm in (("a", "random"), ("b", "bo")):
            print(paths[arm])
            md += ["", f"![{t} {arm}]({paths[arm].name})", "",
                   f"**({tag})** {cap[arm]}"]
        md += ["", cap["main"], ""]
    out = args.out / "EXPLORATION.md"
    out.write_text("\n".join(md))
    print(out)


if __name__ == "__main__":
    main()
