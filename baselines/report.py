"""Merge the baseline arms with the agent's own records and report the comparison.

  python report.py table   --task orca
  python report.py figure  --task orca
  python report.py attrib  --task orca_inhand

`table`   final result per arm, on the common selection rule of PREREGISTRATION.md §6.
`figure`  best-so-far vs evaluations consumed, one panel, all arms.
`attrib`  classifies every agent iteration as in-space / out-of-bounds / structural
          and reports the fraction of realised gain that was structural.  No new compute.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from baselines import HERE, REPO, SPACES, TASKS, _raw_bounds

# Palette and figure conventions match orca_inhand/plot_exp04.py.
C_AGENT, C_RANDOM, C_BO = "#0f8f4a", "#7a7a7a", "#2a78d6"
SURFACE, INK_2, MUTED, GRID, AXIS = "#ffffff", "#333333", "#7a7a7a", "#e2e2e2", "#b5b5b5"
ARMS = {"agent": C_AGENT, "random": C_RANDOM, "bo": C_BO}


def arm_methods(rows: list[dict], base: str) -> list[str]:
    """All method labels belonging to one arm: random, random1, random2, ...

    Repeat runs of the same sampler are separate labels so they cannot collide in
    the TSV, but they are one arm for reporting.
    """
    found = {r["method"] for r in rows
             if r.get("method", "").startswith(base)
             and r["method"][len(base):].isdigit() or r.get("method") == base}
    return sorted(found, key=lambda m: (len(m), m))


def read_tsv(text: str) -> list[dict]:
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def git_show(ref: str, path: str) -> str:
    """Contents of `path` at `ref`.  A fresh clone has only `origin/<branch>`, not a
    local branch, so fall back to the remote-tracking ref."""
    for r in (ref, f"origin/{ref}"):
        p = subprocess.run(["git", "show", f"{r}:{path}"], cwd=str(REPO),
                           capture_output=True, text=True)
        if p.returncode == 0:
            return p.stdout
    raise FileNotFoundError(f"{path} not found at {ref} or origin/{ref}; run `git fetch`")


def load_agent(task: str) -> list[dict]:
    """The agent's own results.tsv, read from its tuning branch."""
    branch = TASKS[task]["agent_branch"]
    rows = read_tsv(git_show(branch, f"{TASKS[task]['dir']}/results.tsv"))
    for r in rows:
        r["method"] = "agent"
    return rows


def load_baseline(task: str) -> list[dict]:
    tsv = HERE / "results" / task / "baseline_results.tsv"
    return read_tsv(tsv.read_text()) if tsv.exists() else []


def score_of(task: str, row: dict) -> float | None:
    v = row.get(TASKS[task]["metric"])
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def runs_per_candidate(task: str) -> int:
    return len(TASKS[task]["seeds"] or [None])


def best_so_far(task: str, rows: list[dict]) -> tuple[list[int], list[float]]:
    """Incumbent trace vs cumulative training runs consumed."""
    # Recompute the incumbent with the task's own rule at each prefix, so the
    # curve cannot disagree with the table (cartpole gates on feasibility).
    per = runs_per_candidate(task)
    xs, ys = [], []
    for i in range(1, len(rows) + 1):
        b = select_best(task, rows[:i])
        if b is not None:
            xs.append(i * per)
            ys.append(score_of(task, b))
    return xs, ys


def select_best(task: str, rows: list[dict]) -> dict | None:
    """Each arm's own final selected configuration (PREREGISTRATION.md 6).

    For the AGENT that is its final incumbent -- the last row it kept -- NOT the
    best-scoring row it ever saw.  The agent's protocol resets to the best kept
    commit after a discard, so a discarded row is a config it explicitly rejected
    and never shipped.  On cartpole exp01, iteration 9 has the lowest mean_cost of
    any row (7.8355) but was discarded because its plan time only passed the gate
    by dilution; crediting the agent with it would flatter it against the samplers.

    For the samplers there is no incumbent to inherit, so their selection is the
    task rule over all candidates: for cartpole the feasibility gate first, then
    success_rate, then mean_cost, then time_to_upright, per cartpole/PROGRAM.md.
    """
    keeps = [r for r in rows if r.get("status") in ("keep", "baseline")]
    if keeps and any(r.get("method") == "agent" for r in rows):
        rows = [keeps[-1]]                      # the agent's final incumbent
    scored = [(score_of(task, r), r) for r in rows]
    scored = [(s, r) for s, r in scored if s is not None]
    if task != "cartpole":
        return min(scored, key=lambda t: t[0])[1] if scored else None
    feasible = [(s, r) for s, r in scored if str(r.get("feasible", "")).lower() == "true"]
    if not feasible:
        return None

    def key(t):
        s, r = t
        return (-s, _f(r.get("mean_cost")), _f(r.get("time_to_upright")))

    return min(feasible, key=key)[1]


def _f(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("inf")
    return x if math.isfinite(x) else float("inf")


def sem(vals: list[float]) -> float:
    return float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0


# --------------------------------------------------------------------------- #

def cmd_table(task: str) -> None:
    cfg = TASKS[task]
    maximize = cfg["direction"] == "maximize"
    rows = load_agent(task) + load_baseline(task)
    base = next((r for r in rows if r.get("status") == "baseline"), None)
    base_s = score_of(task, base) if base else None
    base_sem = float(base.get("score_sem") or 0.0) if base else 0.0

    print(f"\n{task}  —  metric {cfg['metric']} ({cfg['direction']})")
    if base_s is not None:
        thr = base_s + (base_sem if maximize else -base_sem)
        print(f"baseline {base_s:.6f} ± {base_sem:.6f}   improvement threshold {thr:.6f}")
    extra = ("mean_cost", "time_to_upright") if task == "cartpole" else ()
    head = (f"\n{'arm':<10}{'best':>12}{'±sem':>10}{'cand':>7}{'runs':>7}{'Δ% vs base':>12}"
            + "".join(f"{c:>17}" for c in extra) + "  improved")
    print(head)
    print("-" * (len(head) - 1))
    labels = [m for base in ARMS for m in arm_methods(rows, base)]
    for arm in labels:
        sub = [r for r in rows if r.get("method") == arm]
        r = select_best(task, sub)
        if r is None:
            continue
        s = score_of(task, r)
        n_runs = len(sub) * runs_per_candidate(task)
        d = 100 * (s - base_s) / abs(base_s) if base_s else float("nan")
        ok = "" if base_s is None else ("yes" if (s > base_s + base_sem if maximize
                                                  else s < base_s - base_sem) else "no")
        tb = "".join(f"{_f(r.get(c)):>17.4f}" for c in extra)
        print(f"{arm:<10}{s:>12.6f}{float(r.get('score_sem') or 0.0):>10.6f}"
              f"{len(sub):>7}{n_runs:>7}{d:>+11.1f}%{tb}  {ok}")
    if task == "cartpole":
        print("\ncartpole selection: feasible (mean plan time <= 20 ms) FIRST, then max "
              "success_rate,\nthen min mean_cost, then min time_to_upright "
              "(cartpole/PROGRAM.md).  Infeasible\ncandidates are excluded however "
              "high their success_rate.")
    else:
        print("\nReported score is the 3-seed mean of each arm's final selected "
              "configuration (PREREGISTRATION.md §6).")


def cmd_attrib(task: str) -> None:
    """Where did the agent's realised improvement actually come from?

    A `keep` is 'in-space' only if every parameter it moved is a declared SPACE
    lever AND the value it moved to is inside the declared range.  Anything else
    is out-of-bounds (right lever, range too narrow) or structural (a change no
    fixed space can express).  Classification is read from the description column
    and must be eyeballed against search_journal.md before publication.
    """
    space = SPACES[task]
    rows = load_agent(task)
    maximize = TASKS[task]["direction"] == "maximize"
    print(f"\n{task}  —  agent iteration attribution ({TASKS[task]['agent_branch']})")
    print(f"declared levers: {', '.join(space)}\n")
    print(f"{'it':>3} {'status':<9}{'score':>10}{'Δ incumbent':>13}  description")
    print("-" * 100)
    best, gains = None, []
    for r in rows:
        s = score_of(task, r)
        if s is None:
            continue
        delta = 0.0
        if r.get("status") == "keep" and best is not None:
            delta = (s - best) if maximize else (best - s)
        if best is None or (s > best if maximize else s < best):
            if r.get("status") in ("keep", "baseline"):
                best = s
        if delta > 0:
            gains.append((int(r["iter"]), delta, r.get("description", "")[:70]))
        print(f"{int(r['iter']):>3} {r.get('status',''):<9}{s:>10.6f}{delta:>13.6f}  "
              f"{r.get('description','')[:66]}")
    total = sum(g[1] for g in gains)
    print("-" * 100)
    print(f"\nrealised gain from keeps: {total:.6f} over {len(gains)} keeps")
    for it, d, desc in sorted(gains, key=lambda g: -g[1]):
        print(f"  iter {it:>2}  {d:.6f}  ({100*d/total:>5.1f}% of realised gain)  {desc}")
    print("\nMark each keep in-space / out-of-bounds / structural by hand against "
          "search_journal.md;\nthe classification is a judgement call and must not be "
          "inferred from the description text alone.")


def cmd_champion(task: str, repeats: int) -> None:
    """Evaluate each arm's champion on the HELD-OUT batch.

    This is the winner's-curse correction.  Taking the best of 60 noisy candidates
    is optimistically biased by roughly the max-order statistic; the held-out score
    is the one number no selection procedure can inflate.  For cartpole it doubles
    as the feasibility re-measure, since `feasible` is a wall-clock gate that can
    flip near the 20 ms boundary.
    """
    from baselines import run_trial, SPACES

    results_dir = HERE / "results" / task
    trials = [json.loads(l) for l in (results_dir / "trials.jsonl").read_text().splitlines() if l.strip()] \
        if (results_dir / "trials.jsonl").exists() else []

    agent_rows = load_agent(task)
    a = select_best(task, agent_rows)
    test_col = next(c for c, _ in TASKS[task]["columns"] if c.startswith("test_"))
    if a is not None:
        print(f"\nagent champion (iter {a.get('iter')}): {test_col} = "
              f"{a.get(test_col, 'NA')}  [recorded on its own tuning branch]")

    bl_rows = load_baseline(task)
    for arm in [m for b in ("random", "bo") for m in arm_methods(bl_rows, b)]:
        rows = [r for r in bl_rows if r.get("method") == arm]
        champ = select_best(task, rows)
        if champ is None:
            continue
        params = json.loads(champ["params"])
        # For the PPO tasks the held-out score is taken on the seed-A checkpoint,
        # matching what the agent's test.py evaluates.
        ckpt = None
        if TASKS[task]["seeds"]:
            seed_a = TASKS[task]["seeds"][0]
            rec = next((t for t in trials if t.get("params") == params
                        and t.get("seed") == seed_a and t.get("checkpoint")), None)
            if rec is None:
                print(f"{arm}: no seed-A checkpoint recorded for the champion; skipped")
                continue
            ckpt = rec["checkpoint"]

        print(f"\n{arm} champion (iter {champ['iter']}): {params}")
        for i in range(repeats):
            r = run_trial(task, f"test_{arm}", i, TASKS[task]["seeds"][0] if TASKS[task]["seeds"] else None,
                          params, results_dir, mode="test", checkpoint=ckpt)
            m = r.get("metrics", {})
            if r.get("status") != "ok":
                print(f"  repeat {i}: FAILED {r.get('error')}")
                continue
            if task == "cartpole":
                print(f"  repeat {i}: test_success_rate={m['success_rate']:.4f}  "
                      f"cost={m['mean_cost']:.4f}  plan_ms={m['mean_plan_time_ms']:.3f}  "
                      f"feasible={m['feasible']}")
            else:
                print(f"  repeat {i}: {test_col}={m[test_col.removeprefix('test_')]:.6f}  "
                      f"{TASKS[task]['metric']}={m[TASKS[task]['metric']]:.6f}")
    print("\nHeld-out batch: cartpole TEST_IC_SEED/N_TEST_ICS, PPO TEST_SEED/TEST_NUM_ENVS.")


def cmd_figure(task: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = TASKS[task]
    agent, bl = load_agent(task), load_baseline(task)
    fig, ax = plt.subplots(figsize=(175 / 25.4, 95 / 25.4), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    base_row = next((r for r in agent if r.get("status") == "baseline"), None)
    for base, color in ARMS.items():
        labels = ["agent"] if base == "agent" else arm_methods(bl, base)
        for j, arm in enumerate(labels):
            rows = agent if base == "agent" else [r for r in bl if r.get("method") == arm]
            if not rows:
                continue
            # Every method is handed the baseline config, and the agent spends its
            # iteration 0 evaluating it.  Credit the samplers with the same start
            # at the same cost of one evaluation, so the curves are comparable.
            if base != "agent" and base_row is not None:
                rows = [base_row] + rows
            xs, ys = best_so_far(task, rows)
            if xs:
                # Repeats share the arm's colour, drawn lighter; only the first
                # is labelled so the legend names arms, not runs.
                ax.step(xs, ys, where="post", color=color,
                        lw=1.4 if j == 0 else 0.8, alpha=1.0 if j == 0 else 0.45,
                        label=base if j == 0 else None)

    base = next((r for r in agent if r.get("status") == "baseline"), None)
    if base and (b := score_of(task, base)) is not None:
        ax.axhline(b, color=MUTED, lw=0.6, ls=":")
        ax.annotate(f"baseline {b:.3f}", (ax.get_xlim()[1], b), fontsize=7,
                    color=MUTED, va="bottom", ha="right")

    ax.grid(True, axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=7)
    ax.set_xlabel("training runs consumed", fontsize=8, color=INK_2)
    ax.set_ylabel(f"{cfg['metric']}  (best so far)", fontsize=8, color=INK_2)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout(pad=0.3)
    out = HERE / "results" / task / f"{task}_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.02)
    print(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("table", "figure", "attrib", "champion"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True, choices=TASKS)
        if name == "champion":
            p.add_argument("--repeats", type=int, default=None,
                           help="default 3 for cartpole (wall-clock feasibility), else 1")
    args = ap.parse_args()
    if args.cmd == "champion":
        reps = args.repeats if args.repeats is not None else (3 if args.task == "cartpole" else 1)
        cmd_champion(args.task, reps)
    else:
        {"table": cmd_table, "figure": cmd_figure, "attrib": cmd_attrib}[args.cmd](args.task)


if __name__ == "__main__":
    main()
