"""Fixed-parameter-space baselines (random search / Optuna TPE) for the agentic
tuning benchmark.

This is the non-agentic control arm: it searches a declared, pre-registered
parameter space using the SAME single-run evaluation path `train.py` uses, on the
SAME validation seeds from `prepare.py`, and writes one row per candidate to
`baseline_results.tsv` using each task's existing column contract plus `method`.

See PREREGISTRATION.md for the space, the bound rule and the selection rule, and
README.md for why a loop script lives here and not in a task directory.

Usage
-----
  python baselines.py selftest
  python baselines.py space --task orca
  python baselines.py drive --task cartpole --method random --n 60
  python baselines.py drive --task orca --method bo --n 60
  python baselines.py replay --task orca --params '{"gamma": 0.985, ...}' --seed 3742
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LOCK_FILE = HERE / ".sweep.lock"

# --------------------------------------------------------------------------- #
# Search spaces.  See PREREGISTRATION.md -- these values are the pre-registered
# contract and must not be edited once a sweep has started.
#
# Entry schema:
#   kind    "float" | "int" | "cat"
#   scale   "log" | "linear" | "log1m"      (float/int only)
#   low/high                                 bounds in the SAMPLED (raw) space
#   choices                                  categorical options
#   sign    -1 to negate the sampled magnitude (for penalty weights)
#   target  how to apply the value -- see worker.apply_*
#   base    the task's baseline value, for reference and for the iteration-0 replay
# --------------------------------------------------------------------------- #

K = 8.0  # bound width: log-uniform over [base/K, base*K]


def _k(base: float) -> tuple[float, float]:
    return base / K, base * K


SPACES: dict[str, dict[str, dict]] = {
    # MPPI controller, no training, deterministic.
    "cartpole": {
        # horizon and n_samples are bounded by the 20 ms real-time budget rather
        # than by K: base/K..base*K would spend most of the budget on points that
        # are infeasible by construction.  Deviation recorded in PREREGISTRATION.md.
        "horizon":      {"kind": "int",   "scale": "log", "low": 15, "high": 160,
                         "target": ("params", "horizon"), "base": 40},
        "n_samples":    {"kind": "int",   "scale": "log", "low": 48, "high": 1024,
                         "target": ("params", "n_samples"), "base": 256},
        "temperature":  {"kind": "float", "scale": "log", "low": _k(0.5)[0], "high": _k(0.5)[1],
                         "target": ("params", "temperature"), "base": 0.5},
        "noise_sigma":  {"kind": "float", "scale": "log", "low": _k(1.0)[0], "high": _k(1.0)[1],
                         "target": ("params", "noise_sigma"), "base": 1.0},
        "w_cart":       {"kind": "float", "scale": "log", "low": _k(1.0)[0], "high": _k(1.0)[1],
                         "target": ("params", "w_cart"), "base": 1.0},
        "w_velocity":   {"kind": "float", "scale": "log", "low": _k(0.1)[0], "high": _k(0.1)[1],
                         "target": ("params", "w_velocity"), "base": 0.1},
    },
    # PPO joint tracking.  HAND_KP/KD/ACTION_SCALE are free here (model.py locals).
    "orca": {
        "desired_kl":   {"kind": "float", "scale": "log", "low": _k(0.01)[0], "high": _k(0.01)[1],
                         "target": ("config_pars", "desired_kl"), "base": 0.01},
        "gamma":        {"kind": "float", "scale": "log1m", "low": 0.90, "high": 0.997,
                         "target": ("config_pars", "gamma"), "base": 0.99},
        "entropy_coef": {"kind": "float", "scale": "log", "low": _k(0.005)[0], "high": _k(0.005)[1],
                         "target": ("config_pars", "entropy_coef"), "base": 0.005},
        "track_pos_std": {"kind": "float", "scale": "log", "low": _k(0.15)[0], "high": _k(0.15)[1],
                          "target": ("reward_param", "track_pos", "std"), "base": 0.15},
        "hand_kd":      {"kind": "float", "scale": "log", "low": _k(0.1)[0], "high": _k(0.1)[1],
                         "target": ("model_attr", "HAND_KD"), "base": 0.1},
        # Baseline weight is exactly 0 (term inactive), so x/K is degenerate: we
        # sample a magnitude whose lower end is functionally off against the
        # primary weight of 1.0.  This puts "enable the L1 term" -- an actual
        # agent keep on this task -- inside the baseline's reach.
        "track_reach":  {"kind": "float", "scale": "log", "low": 0.02, "high": 4.0, "sign": -1,
                         "target": ("reward_weight", "track_reach"), "base": 0.0},
    },
    # PPO in-hand reorientation.  HAND_KP/KD/ACTION_SCALE are FROZEN by
    # orca_inhand/PROGRAM.md and are deliberately absent from this space.
    "orca_inhand": {
        "reorient_std":   {"kind": "float", "scale": "log", "low": _k(0.25)[0], "high": _k(0.25)[1],
                           "target": ("reward_param", "reorient", "std"), "base": 0.25},
        "keep_held_w":    {"kind": "float", "scale": "log", "low": _k(0.5)[0], "high": _k(0.5)[1],
                           "target": ("reward_weight", "keep_held"), "base": 0.5},
        "keep_held_std":  {"kind": "float", "scale": "log", "low": _k(0.04)[0], "high": _k(0.04)[1],
                           "target": ("reward_param", "keep_held", "std"), "base": 0.04},
        "action_rate":    {"kind": "float", "scale": "log", "low": _k(0.05)[0], "high": _k(0.05)[1],
                           "sign": -1, "target": ("reward_weight", "action_rate"), "base": -0.05},
        "reorient_reach": {"kind": "float", "scale": "log", "low": 0.02, "high": 4.0, "sign": -1,
                           "target": ("reward_weight", "reorient_reach"), "base": 0.0},
        "desired_kl":     {"kind": "float", "scale": "log", "low": _k(0.01)[0], "high": _k(0.01)[1],
                           "target": ("config_pars", "desired_kl"), "base": 0.01},
    },
}

# --------------------------------------------------------------------------- #
# Task metadata
# --------------------------------------------------------------------------- #

TASKS: dict[str, dict] = {
    "cartpole": {
        "dir": "cartpole",
        "metric": "cartpole_score",
        "direction": "minimize",
        "seeds": None,                      # deterministic: one evaluation per candidate
        # Wall time is almost exactly the planning time: 500 control steps x 20 ICs
        # = 1e4 plan() calls, so wall_s ~ 10 * mean_plan_time_ms.  A FEASIBLE config
        # (<= 20 ms) therefore finishes in ~200 s; 420 s covers everything up to
        # ~42 ms, i.e. twice the real-time budget.  Anything slower is decisively
        # infeasible and is recorded as such by `timeout_metrics` rather than being
        # scored -- the far corner of the space (160 x 1024) would need ~29 min.
        "nominal_s": 140,
        "timeout_metrics": lambda t: {
            # A timeout never produced a trajectory, so it was out of tolerance for
            # the whole episode: the worst attainable score, EPISODE_LENGTH_S.  It
            # MUST be a finite number -- leaving it NaN (as `mean_cost` is) would
            # make `score_of` return None and the candidate would silently vanish
            # from the sweep instead of counting as the worst possible result.
            "cartpole_score": 10.0,
            "success_rate": 0.0, "feasible": False,
            "mean_cost": float("nan"), "mean_time_to_upright": float("nan"),
            # Lower bound: it failed to finish 1e4 plan calls within the timeout.
            "mean_plan_time_ms": 1000.0 * t / 1e4, "control_period_ms": 20.0,
        },
        # The single-metric (`cartpole_score`) agent campaign.  The PREVIOUS
        # campaign (`cartpole_tuning/exp01`, tag `archive/cartpole_tuning-exp01`)
        # is NOT a valid comparison target: it was scored under the old
        # lexicographic rule and its numbers are on a different scale.
        "agent_branch": "cartpole_tuning/exp02",
        # (tsv column, metric key)  -- None means "filled in by the driver"
        "columns": [
            ("cartpole_score", "cartpole_score"),
            ("feasible", "feasible"),
            ("success_rate", "success_rate"),
            ("mean_cost", "mean_cost"),
            ("time_to_upright", "mean_time_to_upright"),
            ("plan_time_ms", "mean_plan_time_ms"),
            ("test_cartpole_score", None),
        ],
    },
    "orca": {
        "dir": "orca",
        "metric": "track_score",
        "direction": "minimize",
        "seeds": [3742, 101, 202],
        "nominal_s": 300,
        "agent_branch": "orca_tracking_tuning/exp03",
        "columns": [
            ("track_score", "track_score"),
            ("score_sem", None), ("score_seedA", None), ("score_seedB", None), ("score_seedC", None),
            ("track_rmse", "track_rmse"),
            ("hold_rmse", "hold_rmse"),
            ("hold_vel_rmse", "hold_vel_rmse"),
            ("settle_time", "settle_time"),
            ("success_rate", "success_rate"),
            ("test_track_rmse", None),
        ],
    },
    "orca_inhand": {
        "dir": "orca_inhand",
        "metric": "reorient_score",
        "direction": "minimize",
        "seeds": [3742, 101, 202],
        "nominal_s": 900,
        "agent_branch": "orca_inhand_tuning/exp04",
        "columns": [
            ("reorient_score", "reorient_score"),
            ("score_sem", None), ("score_seedA", None), ("score_seedB", None), ("score_seedC", None),
            ("orient_rmse", "orient_rmse"),
            ("hold_err", "hold_err"),
            ("drop_rate", "drop_rate"),
            ("success_rate", "success_rate"),
            ("settle_time", "settle_time"),
            ("action_slew", "action_slew"),
            ("test_orient_rmse", None),
        ],
    },
}


def header(task: str) -> list[str]:
    cols = [c for c, _ in TASKS[task]["columns"]]
    return ["iter", "method", "commit"] + cols + ["status", "video", "description", "params"]


# --------------------------------------------------------------------------- #
# Sampling: random and Optuna share the same declared distributions, so the two
# arms draw from an identical space.  `raw` is what the sampler proposes; `decode`
# maps it to the value the controller actually receives.
# --------------------------------------------------------------------------- #

def decode(space: dict, raw: dict) -> dict:
    """Map sampler-space values to applied values."""
    out = {}
    for name, e in space.items():
        v = raw[name]
        if e.get("scale") == "log1m":
            v = 1.0 - v
        if e.get("sign") == -1:
            v = -abs(v)
        out[name] = v
    return out


def sample_raw(space: dict, rng: np.random.Generator) -> dict:
    """Uniform sampling over SPACE, respecting each entry's declared scaling."""
    raw = {}
    for name, e in space.items():
        if e["kind"] == "cat":
            raw[name] = e["choices"][int(rng.integers(len(e["choices"])))]
            continue
        lo, hi = _raw_bounds(e)
        if e["scale"] == "linear":
            v = float(rng.uniform(lo, hi))
        else:  # "log" and "log1m" are both log-uniform in raw space
            v = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        raw[name] = int(round(v)) if e["kind"] == "int" else v
    return raw


def _raw_bounds(e: dict) -> tuple[float, float]:
    """Bounds in sampler space.  log1m samples (1-gamma), so the bounds flip."""
    if e.get("scale") == "log1m":
        return 1.0 - e["high"], 1.0 - e["low"]
    return e["low"], e["high"]


def optuna_distributions(space: dict) -> dict:
    from optuna.distributions import (CategoricalDistribution, FloatDistribution,
                                      IntDistribution)
    dists = {}
    for name, e in space.items():
        if e["kind"] == "cat":
            dists[name] = CategoricalDistribution(list(e["choices"]))
            continue
        lo, hi = _raw_bounds(e)
        log = e["scale"] in ("log", "log1m")
        if e["kind"] == "int":
            dists[name] = IntDistribution(int(lo), int(hi), log=log)
        else:
            dists[name] = FloatDistribution(float(lo), float(hi), log=log)
    return dists


def baseline_raw(space: dict) -> dict:
    """The task's unmodified baseline, expressed in sampler space.

    Used by `replay --baseline` to reproduce iteration 0 through this same path.
    Entries whose base is 0 (inactive terms) are clamped to the range floor.
    """
    raw = {}
    for name, e in space.items():
        b = e["base"]
        if e["kind"] == "cat":
            raw[name] = b
            continue
        if e.get("scale") == "log1m":
            raw[name] = 1.0 - b
        elif e.get("sign") == -1:
            lo, hi = _raw_bounds(e)
            raw[name] = min(max(abs(b), lo), hi)
        else:
            raw[name] = b
    return raw


# --------------------------------------------------------------------------- #
# Objective: a single scalar to MINIMIZE, handed to the sampler.
# --------------------------------------------------------------------------- #

def objective(task: str, metrics: dict) -> float:
    """Scalar to minimize.  Selection/status still uses the task's own rule."""
    if task == "cartpole":
        # Hard real-time gate.  cartpole/PROGRAM.md: "there is no amount of score
        # that buys a controller which cannot run in real time", so an infeasible
        # candidate must sort strictly worse than ANY feasible one -- hence the
        # offset past the worst attainable score (EPISODE_LENGTH_S = 10 s).  The
        # `over` term still encodes the *direction* of the boundary, so the
        # sampler learns which way is feasible instead of seeing a plateau.
        if not metrics.get("feasible", False):
            over = metrics["mean_plan_time_ms"] / max(metrics["control_period_ms"], 1e-9)
            return 10.0 + over
        # cartpole/PROGRAM.md: "one metric, one comparison".  success_rate is
        # report-only and saturates at 1.0, where the retired lexicographic proxy
        # went flat -- exactly the region this campaign is decided in.
        return float(metrics["cartpole_score"])
    return float(metrics[TASKS[task]["metric"]])


def advance(task: str, cand: dict, best: dict | None) -> tuple[str, dict | None]:
    """Classify a candidate and return the incumbent that stands after it."""
    if cand.get("status") == "fail":
        return "fail", best
    status = classify(task, cand, best)
    return status, (cand if status == "keep" else best)


def classify(task: str, cand: dict, best: dict | None) -> str:
    """keep / tie / discard, using each task's own protocol rule."""
    if task == "cartpole":
        # cartpole/PROGRAM.md: infeasible is a discard regardless of score, and
        # that holds for the FIRST candidate too -- an incumbent that cannot run
        # in real time is not a controller.  Checked before `best is None`.
        if not cand.get("feasible", False):
            return "discard"
        if best is None or not best.get("feasible", False):
            return "keep"
        # PROGRAM.md: "keep it only if val_cartpole_score decreased versus the
        # current best.  There is nothing else to check: one metric, one
        # comparison."  success_rate / mean_cost / time_to_upright are reported
        # but never selected on.
        return "keep" if cand["cartpole_score"] < best["cartpole_score"] else "discard"
    if best is None:
        return "keep"
    # PPO tasks: PROGRAM.md three-seed rule, against the INCUMBENT's s.e.
    m, mb, sem = cand["_mean"], best["_mean"], best["_sem"]
    if m < mb - sem:
        return "keep"
    if abs(m - mb) <= sem:
        return "tie"
    return "discard"


# --------------------------------------------------------------------------- #
# Trial execution: one fresh subprocess in the task's own venv.
# --------------------------------------------------------------------------- #

# Raising save_interval suppresses the 8 intermediate checkpoints (~40 MB/run).
# VERIFIED INERT on orca: 2 runs at save_interval=1e9 gave track_score 0.673610 /
# 0.648806 and 2 at the stock 50 gave 0.673926 / 0.651038 -- the same distribution,
# so the ONNX-export-on-save does not perturb the RNG stream.  See
# PREREGISTRATION.md §10.  None keeps the stock value.
SAVE_INTERVAL: int | None = 10 ** 9


def run_trial(task: str, method: str, idx: int, seed: int | None,
              params: dict, results_dir: Path, mode: str = "train",
              checkpoint: str | None = None) -> dict:
    cfg = TASKS[task]
    task_dir = REPO / cfg["dir"]
    tag = f"{method}_{idx:03d}" + (f"_s{seed}" if seed is not None else "")
    run_dir = results_dir / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    spec = {"task": task, "method": method, "trial": idx, "seed": seed,
            "params": params, "space": SPACES[task],
            "save_interval": SAVE_INTERVAL,
            "mode": mode, "checkpoint": checkpoint,
            # Keep training artifacts OUT of the task's logs/ tree.
            "log_dir": str(run_dir / "train"),
            "out_json": str(run_dir / "out.json")}
    spec_path = run_dir / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=2))

    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
    log_path = results_dir / "trial_logs" / f"{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def die_with_parent():
        """SIGTERM the worker if the driver dies, so a killed sweep leaves no
        orphan holding the GPU (which would then race a resumed sweep)."""
        import ctypes, signal
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)   # PR_SET_PDEATHSIG

    t0 = time.time()
    with open(LOCK_FILE, "w") as lock, open(log_path, "w") as logf:
        # One trial at a time, machine-wide: a single 12 GB GPU, and cartpole's
        # feasibility gate is wall-clock and would be corrupted by a concurrent run.
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            proc = subprocess.run(
                [str(task_dir / ".venv" / "bin" / "python"), str(HERE / "worker.py"), str(spec_path)],
                cwd=str(task_dir), env=env, stdout=logf, stderr=subprocess.STDOUT,
                timeout=3 * cfg["nominal_s"], preexec_fn=die_with_parent,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = -1
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    wall = time.time() - t0

    out_path = Path(spec["out_json"])
    timeout_s = 3 * cfg["nominal_s"]
    if rc == 0 and out_path.exists():
        rec = json.loads(out_path.read_text())
    elif rc == -1 and cfg.get("timeout_metrics"):
        # A timeout is itself an observation: this candidate is too slow to be a
        # real-time controller.  Record it as a scored, infeasible point so the
        # sampler learns to avoid the region instead of being told nothing.
        rec = {"status": "ok", "timed_out": True,
               "error": f"timeout after {timeout_s}s -> recorded as infeasible",
               "metrics": cfg["timeout_metrics"](timeout_s)}
    else:
        rec = {"status": "fail",
               "error": f"timeout after {timeout_s}s" if rc == -1
                        else f"exit {rc}; see {log_path.name}",
               "metrics": {}}
    rec.update({"task": task, "method": method, "trial": idx, "seed": seed,
                "params": params, "wall_s": round(wall, 1)})
    prune_run(run_dir)
    return rec


def prune_run(run_dir: Path) -> None:
    """Keep only the final checkpoint and the tfevents trace (~6 MB, not ~45 MB)."""
    train_dir = run_dir / "train"
    if not train_dir.exists():
        return
    ckpts = sorted(train_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    for p in ckpts[:-1]:
        p.unlink(missing_ok=True)
    for p in train_dir.glob("*.onnx"):
        p.unlink(missing_ok=True)


# --------------------------------------------------------------------------- #
# Aggregation and TSV
# --------------------------------------------------------------------------- #

def aggregate(task: str, runs: list[dict]) -> dict:
    """Collapse the per-seed runs of one candidate into a single record."""
    cfg = TASKS[task]
    ok = [r for r in runs if r.get("status") == "ok"]
    # PROGRAM.md: "a crash at one seed invalidates the whole iteration".  Match it,
    # rather than reporting a 2-seed mean in a column contract that says 3 -- a
    # partial mean is both noisier and not comparable with the agent's rows.
    if len(ok) < len(runs):
        return {"status": "fail", "_n_ok": len(ok), "_n": len(runs),
                "error": "; ".join(str(r.get("error", "?"))[:80]
                                   for r in runs if r.get("status") != "ok")}
    metric = cfg["metric"]
    scores = [r["metrics"][metric] for r in ok]
    agg = {"status": "ok", "_mean": float(np.mean(scores)), "_scores": scores,
           "_sem": float(np.std(scores, ddof=1) / math.sqrt(len(scores))) if len(scores) > 1 else 0.0,
           "_n_ok": len(ok), "_n": len(runs),
           "_timed_out": any(r.get("timed_out") for r in ok)}
    # Every other reported metric is the mean over the completed seeds.
    for key in ok[0]["metrics"]:
        vals = [r["metrics"][key] for r in ok]
        agg[key] = (all(vals) if isinstance(vals[0], bool)
                    else float(np.mean([float(v) for v in vals])))
    return agg


def fmt(v) -> str:
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, float):
        return f"{v:.6f}" if math.isfinite(v) else "NA"
    return str(v)


def build_row(task: str, method: str, idx: int, commit: str,
              agg: dict, params: dict, status: str) -> list[str]:
    cfg = TASKS[task]
    seeds = cfg["seeds"] or []
    row = [str(idx), method, commit]
    for col, key in cfg["columns"]:
        if col == "score_sem":
            row.append(fmt(agg.get("_sem")))
        elif col.startswith("score_seed"):
            i = "ABC".index(col[-1])
            sc = agg.get("_scores", [])
            row.append(fmt(sc[i]) if i < len(sc) else "NA")
        elif key is None:
            row.append("NA")           # held-out test columns: champion only
        else:
            row.append(fmt(agg.get(key)))
    moved = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                      for k, v in sorted(params.items()))
    desc = f"{method} trial {idx}: {moved}"
    if agg.get("_timed_out"):
        desc += "  [timed out -> recorded infeasible]"
    if agg.get("status") == "fail":
        desc = f"{method} trial {idx} FAILED: {str(agg.get('error', ''))[:120]}"
    row += [status, "NA", desc.replace("\t", " ").replace("\n", " "),
            json.dumps(params, sort_keys=True, separators=(",", ":"))]
    return row


def append_row(tsv: Path, task: str, row: list[str]) -> None:
    new = not tsv.exists()
    tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(tsv, "a") as f:
        if new:
            f.write("\t".join(header(task)) + "\n")
        f.write("\t".join(row) + "\n")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #

def stable_seed(*parts) -> int:
    """Process-independent seed.  Python's hash() is randomised per process."""
    import zlib
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0xFFFFFFFF


def git_commit() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO),
                           capture_output=True, text=True, check=True).stdout.strip()
        # --untracked-files=no: the sweep's own results/ output is untracked
        # until it is committed, and it must not make the code stamp read +dirty.
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=str(REPO),
                               capture_output=True, text=True).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def arm_label(method: str, seed: int) -> str:
    """Repeat runs of the same method are distinct arms: random, random1, random2...

    Keeps repeats from colliding on (method, trial) in the TSV and lets report.py
    group them for error bars.
    """
    return method if seed == 0 else f"{method}{seed}"


def drive(task: str, method: str, n: int, seed: int = 0) -> None:
    cfg = TASKS[task]
    space = SPACES[task]
    seeds = cfg["seeds"] or [None]
    label = arm_label(method, seed)
    results_dir = HERE / "results" / task
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl = results_dir / "trials.jsonl"
    tsv = results_dir / "baseline_results.tsv"
    commit = git_commit()

    done, prior = load_state(jsonl, label, seeds)
    print(f"[{task}/{label}] {len(done)} candidates already complete, target {n}", flush=True)

    study = None
    if method == "bo":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        from optuna.samplers import TPESampler
        dists = optuna_distributions(space)
        study = optuna.create_study(direction="minimize",
                                    sampler=TPESampler(seed=seed, n_startup_trials=10))
        for raw, value in prior:                       # replay history on resume
            study.add_trial(optuna.trial.create_trial(
                params=raw, distributions=dists, value=value))

    # The random design is drawn up front from a stable seed, so candidate i is a
    # pure function of (task, seed, i) and a resume reproduces it exactly.
    design = None
    if method == "random":
        rng = np.random.default_rng(stable_seed(task, "random", seed))
        design = [sample_raw(space, rng) for _ in range(n)]
        (results_dir / f"design_{label}.json").write_text(json.dumps(design, indent=2))

    incumbent = None
    for i in range(n):
        if i in done:
            _, incumbent = advance(task, done[i], incumbent)
            continue
        if method == "bo":
            trial = study.ask(dists)
            raw = dict(trial.params)
        else:
            raw = design[i]
        params = decode(space, raw)

        runs = [run_trial(task, label, i, s, params, results_dir) for s in seeds]
        for r in runs:
            with open(jsonl, "a") as f:
                f.write(json.dumps({**r, "raw": raw}) + "\n")

        agg = aggregate(task, runs)
        status, incumbent = advance(task, agg, incumbent)
        value = None if status == "fail" else objective(task, agg)
        if method == "bo":
            import optuna
            if value is None:
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
            else:
                study.tell(trial, value)

        append_row(tsv, task, build_row(task, label, i, commit, agg, params, status))
        best = f"{incumbent['_mean']:.4f}" if incumbent else "n/a"
        got = f"{agg.get('_mean'):.4f}" if agg.get("_mean") is not None else "FAIL"
        eta = (n - i - 1) * len(seeds) * cfg["nominal_s"] / 3600
        print(f"[{task}/{label}] trial {i:3d}/{n}  {status:8s} score={got}  "
              f"best={best}  eta={eta:.1f}h", flush=True)

    print(f"[{task}/{label}] done.", flush=True)


def load_state(jsonl: Path, method: str, seeds: list) -> tuple[dict, list]:
    """Replay trials.jsonl: which candidates are complete, and the BO history."""
    if not jsonl.exists():
        return {}, []
    # Keyed by (trial, seed) so a candidate that was interrupted part-way and then
    # re-run on resume does not end up averaged over duplicate seeds: the later
    # record wins.  Without this, killing mid-candidate silently corrupts its mean.
    by_key: dict[tuple, dict] = {}
    raws: dict[int, dict] = {}
    for line in jsonl.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("method") != method:
            continue
        by_key[(r["trial"], r.get("seed"))] = r
        raws[r["trial"]] = r.get("raw", {})
    by_trial: dict[int, list] = {}
    for (trial, _), r in by_key.items():
        by_trial.setdefault(trial, []).append(r)
    done, prior = {}, []
    for idx in sorted(by_trial):
        runs = by_trial[idx]
        if len(runs) < len(seeds):
            continue
        task = runs[0]["task"]
        agg = aggregate(task, runs)
        done[idx] = agg
        if agg["status"] == "ok" and raws.get(idx):
            prior.append((raws[idx], objective(task, agg)))
    return done, prior


# --------------------------------------------------------------------------- #
# selftest / inspection
# --------------------------------------------------------------------------- #

def selftest() -> int:
    fails = []
    for task, space in SPACES.items():
        rng = np.random.default_rng(0)
        assert len(space) == 6, f"{task}: expected d=6, got {len(space)}"
        for _ in range(1000):
            raw = sample_raw(space, rng)
            dec = decode(space, raw)
            for name, e in space.items():
                lo, hi = _raw_bounds(e)
                r, v = raw[name], dec[name]
                if not (lo - 1e-12 <= r <= hi + 1e-12):
                    fails.append(f"{task}.{name}: raw {r} outside [{lo}, {hi}]")
                if e.get("scale") == "log1m" and not (e["low"] <= v <= e["high"]):
                    fails.append(f"{task}.{name}: decoded {v} outside [{e['low']}, {e['high']}]")
                if e.get("sign") == -1 and v > 0:
                    fails.append(f"{task}.{name}: sign -1 produced {v}")
                if e["kind"] == "int" and not isinstance(r, int):
                    fails.append(f"{task}.{name}: int kind produced {type(r)}")
        # Optuna must accept the same declared distributions.
        try:
            optuna_distributions(space)
        except Exception as exc:                                  # pragma: no cover
            fails.append(f"{task}: optuna_distributions failed: {exc}")
        # The baseline point must be representable and inside the declared space.
        b = baseline_raw(space)
        for name, e in space.items():
            lo, hi = _raw_bounds(e)
            if e["kind"] != "cat" and not (lo - 1e-12 <= b[name] <= hi + 1e-12):
                fails.append(f"{task}.{name}: baseline_raw {b[name]} outside [{lo}, {hi}]")
        assert len(header(task)) == len(set(header(task))), f"{task}: duplicate TSV column"
    for f in fails:
        print("FAIL", f)
    print(f"selftest: {'PASS' if not fails else str(len(fails)) + ' FAILURES'} "
          f"({len(SPACES)} spaces x 1000 draws)")
    return 1 if fails else 0


def read_back(target: tuple, model, train, controller) -> object:
    """Read the value a SPACE target currently holds, for verify()."""
    kind = target[0]
    if kind == "config_pars":
        return train.config_pars[target[1]]
    if kind == "model_attr":
        return getattr(model, target[1])
    if kind == "params":
        return model.PARAMS[target[1]]
    if kind == "reward_weight":
        return controller["rewards"][target[1]].weight
    if kind == "reward_param":
        return controller["rewards"][target[1]].params[target[2]]
    if kind == "obs_noise":
        return abs(controller["observations"][target[1]].terms[target[2]].noise.n_max)
    if kind == "actuator_attr":
        return getattr(controller["actuators"][target[1]], target[2])
    raise KeyError(f"unknown target kind {kind!r}")


def verify(task: str) -> int:
    """Assert every declared SPACE target actually reaches the built controller.

    A target that silently fails to apply would turn its dimension into a no-op:
    the sweep would explore a smaller space than declared and nothing would error.
    Must be run with the task's own venv.  Builds the controller only -- no
    training, no GPU.
    """
    import worker
    task_dir = REPO / TASKS[task]["dir"]
    os.chdir(task_dir)
    sys.path.insert(0, str(task_dir))
    space = SPACES[task]

    import model
    train = None
    if task != "cartpole":
        import train  # noqa: F811 -- task-local module

    # A probe value per dimension, distinct from the base and inside the range.
    rng = np.random.default_rng(12345)
    probe = decode(space, sample_raw(space, rng))
    worker.apply_phase1(probe, space, model, train)
    controller = model.build_controller()
    worker.apply_phase2(probe, space, controller)
    if train is not None:
        train.build_agent_cfg()      # must not raise with the probe values applied

    print(f"\n{task}: verifying {len(space)} declared targets reach the controller")
    print(f"{'param':<16}{'wanted':>14}{'read back':>14}  target")
    bad = 0
    for name, e in space.items():
        want = probe[name]
        try:
            got = read_back(e["target"], model, train, controller)
        except Exception as exc:
            got, ok = f"ERROR {exc}", False
        else:
            ok = (abs(float(got) - float(want)) <= 1e-9 * max(1.0, abs(float(want)))
                  if isinstance(want, (int, float)) else got == want)
        if want == e["base"]:
            ok, got = False, f"{got} (probe == base, inconclusive)"
        bad += not ok
        w = f"{want:.6g}" if isinstance(want, (int, float)) else str(want)
        g = f"{got:.6g}" if isinstance(got, (int, float)) else str(got)
        print(f"{name:<16}{w:>14}{g:>14}  {'ok' if ok else 'MISMATCH'}  "
              f"{'.'.join(map(str, e['target']))}")
    print(f"{task}: {'ALL TARGETS APPLY' if not bad else f'{bad} TARGET(S) DID NOT APPLY'}")
    return 1 if bad else 0


def check(task: str | None = None) -> int:
    """Integrity of the recorded results -- run after every stop/resume.

    A kill mid-candidate is the hazard: it can leave duplicate (trial, seed)
    records, a TSV row without its runs, or a score that no longer matches the
    raw records.  Verifies all of that plus that the random design still
    reproduces the parameters actually evaluated.
    """
    import csv
    from collections import Counter

    bad = 0
    for t in ([task] if task else list(TASKS)):
        jl = HERE / "results" / t / "trials.jsonl"
        if not jl.exists():
            continue
        recs = [json.loads(l) for l in jl.read_text().splitlines() if l.strip()]
        tsv = HERE / "results" / t / "baseline_results.tsv"
        rows = list(csv.DictReader(tsv.open(), delimiter="\t")) if tsv.exists() else []
        seeds = TASKS[t]["seeds"] or [None]
        metric = TASKS[t]["metric"]
        print(f"\n=== {t} ===  {len(recs)} run records, {len(rows)} TSV rows")

        dup = [k for k, n in Counter((r["method"], r["trial"], r.get("seed"))
                                     for r in recs).items() if n > 1]
        dup_rows = [k for k, n in Counter((r["method"], r["iter"])
                                          for r in rows).items() if n > 1]
        bad += len(dup) + len(dup_rows)
        print(f"  duplicate run records   : {len(dup) or 'OK'}")
        print(f"  duplicate TSV rows      : {len(dup_rows) or 'OK'}")

        worst = 0.0
        for method in sorted({r["method"] for r in rows}):
            done, _ = load_state(jl, method, seeds)
            n_rows = sum(1 for r in rows if r["method"] == method)
            ok = n_rows == len(done)
            bad += not ok
            for r in rows:
                agg = done.get(int(r["iter"])) if r["method"] == method else None
                if agg and agg.get("status") == "ok" and r.get(metric) not in ("NA", None):
                    worst = max(worst, abs(float(r[metric]) - agg["_mean"]))
            print(f"  {method:<9} rows {n_rows:>3} vs complete {len(done):>3}  "
                  f"{'OK' if ok else 'MISMATCH'}")
        bad += worst >= 1e-6
        print(f"  TSV vs re-aggregated    : {worst:.2e} {'OK' if worst < 1e-6 else 'MISMATCH'}")

        for m in {r["method"] for r in recs if r["method"].startswith("random")}:
            dpath = HERE / "results" / t / f"design_{m}.json"
            if not dpath.exists():
                dpath = HERE / "results" / t / "design.json"
            if not dpath.exists():
                continue
            design = json.loads(dpath.read_text())
            rr = [r for r in recs if r["method"] == m]
            ok = all(decode(SPACES[t], design[r["trial"]]) == r["params"] for r in rr)
            bad += not ok
            print(f"  {m:<9} design reproduces params  {'OK' if ok else 'MISMATCH'}")

    print(f"\n{'INTEGRITY OK' if not bad else f'{bad} PROBLEM(S)'}")
    return 1 if bad else 0


def show_space(task: str) -> None:
    space = SPACES[task]
    print(f"{task}: d={len(space)}   metric={TASKS[task]['metric']} "
          f"({TASKS[task]['direction']})   seeds={TASKS[task]['seeds']}")
    print(f"{'param':<16}{'base':>10}{'low':>12}{'high':>12}  scale  target")
    for name, e in space.items():
        lo, hi = _raw_bounds(e)
        sign = " (negated)" if e.get("sign") == -1 else ""
        print(f"{name:<16}{e['base']:>10.4g}{lo:>12.4g}{hi:>12.4g}  "
              f"{e['scale']:<7}{'.'.join(map(str, e['target']))}{sign}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    p = sub.add_parser("space"); p.add_argument("--task", required=True, choices=TASKS)
    p = sub.add_parser("verify"); p.add_argument("--task", required=True, choices=TASKS)
    p = sub.add_parser("check"); p.add_argument("--task", choices=TASKS, default=None)
    p = sub.add_parser("drive")
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--method", required=True, choices=["random", "bo"])
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("replay")
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--params", help="JSON of applied params; omit with --baseline")
    p.add_argument("--baseline", action="store_true", help="replay the task's iteration-0 config")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--tag", default="replay")
    args = ap.parse_args()

    if args.cmd == "selftest":
        return selftest()
    if args.cmd == "space":
        show_space(args.task); return 0
    if args.cmd == "verify":
        return verify(args.task)
    if args.cmd == "check":
        return check(args.task)
    if args.cmd == "drive":
        drive(args.task, args.method, args.n, args.seed); return 0

    space = SPACES[args.task]
    # --baseline uses the literal base values, NOT decode(baseline_raw(...)):
    # inactive terms have base 0.0, which the sampler space cannot represent
    # (it clamps to the magnitude floor).  For reproducing iteration 0 we want
    # the true config, so this path is exact.
    params = ({name: e["base"] for name, e in space.items()} if args.baseline
              else json.loads(args.params))
    seeds = [args.seed] if args.seed is not None else (TASKS[args.task]["seeds"] or [None])
    out = HERE / "results" / args.task
    recs = [run_trial(args.task, args.tag, 0, s, params, out) for s in seeds]
    print(json.dumps({"params": params, "runs": recs,
                      "agg": aggregate(args.task, recs)}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
