"""Reproduce the nanodrone paper figures, tables and held-out videos.

Run from nanodrone with ``uv run python scripts/reproduce_paper.py``; outputs go to artifacts/working/.
Frozen checkpoints are evaluated on CPU (verified existing evaluations are reused); nothing is trained.
``--skip-videos`` skips MuJoCo rendering, which uses OSMesa by default.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import textwrap
import time
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("MUJOCO_GL", "osmesa")
sys.dont_write_bytecode = True
TASK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, FancyBboxPatch, Wedge
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

from campaign.evidence import bundles as review
from campaign.utils.records import decision_record
from src import visualize as vis
from src.paper_evaluations import load_recipe, regenerate, publish_outputs, validate_finished_outputs
from src.paper_metrics import checkpoint_sha256, episode_metrics, rotor_metrics, summarize
from src.visualize import _readable_3d_box_aspect

# ============================================================================
# Paper settings and figure annotations
# ============================================================================

TOLERANCE = 0.12
STEPS = 360
HELDOUT_SEED = 1901
CONTROLLERS = (0, 7, 12)
SENSITIVITY_CONDITIONS = (
    ("position_4x", r"Initial-position std. $\times 4$", 4.0, 1.0),
    ("disturbance_1p25x", r"Disturbance std. $\times 1.25$", 1.0, 1.25),
    ("combined_4x_1p25x", "Combined", 4.0, 1.25),
)
TABLE_METRICS = ((r"Safe successes (\%) $\uparrow$", "safe_success_percent", 1),
                 (r"Median settling time (s) $\downarrow$", "median_settling_seconds", 2),
                 (r"Mean drone/obstacle violations $\downarrow$", "mean_drone_and_obstacle_violations", 3),
                 (r"Median RMS thrust deviation (mN) $\downarrow$", "median_rotor_effort", 2),
                 (r"Median rotor-thrust rate (N/s) $\downarrow$", "median_rotor_variation", 3))
CHANGE_LABELS = (
    "Baseline", "Gains + boxes ×2", "Pairwise ×10", "Tilt / obstacle weights",
    "CVaR 25%", "LR 1e−4", "XY velocity ×3", "IMC scale ×25",
    "IMC scale ×2", "IMC / pairwise", "Safety weights ×1.5",
    "Vertical weight 155", "CVaR 40% / LR 1e−3",
)
PAPER_STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 13, "axes.labelsize": 13,
    "axes.titlesize": 14, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
}
COMPACT_STYLE = {**PAPER_STYLE, "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8}
DECISION_STYLES = {"baseline": ("#555555", "s", "Baseline"),   # color, marker, legend label
                   "accept": ("#0a914a", "o", "Accepted"),
                   "reject": ("#ef4444", "X", "Rejected"),
                   "mixed": ("#f0a300", "D", "Mixed")}

# candidate: (agent hypothesis, operator feedback, card position)
DIALOGUE_CARDS = {
    0: (None, "keep drifting in and out of the target region", (1.45, 40)),
    1: ("stabilizing layer is too weak and too poorly damped to hold position",
        "considerably better at settling […] However, in several videos you can see drones […] colliding",
        (1.05, .31)),
    2: ("the [pairwise barrier] term […] is both narrow and weak",
        "I’m happy to accept slightly slower arrivals if the drones follow smooth, well-separated arcs",
        (3.85, .31)),
    7: ("the REN […] responds only weakly to the disturbances that make a scenario hard",
        "Safe successes have improved substantially […] However, the purple drone still passes through "
        "a floating obstacle in the hard case",
        (3.96, 40)),
    8: ("the REN's disturbance response is now useful but still too weak",
        "the purple drone now avoids the floating obstacle […] However, […] increased pillar violations",
        (6.49, 40)),
    11: ("halving the vertical-position tracking weight […] makes vertical layering cheap",
         "keep exchanging one safety problem for another […] propose a more substantive, bold, coherent change",
         (9.02, 40)),
    12: ("not a weight-balance problem but a weighting-of-scenarios problem",
         "eliminating both drone contacts and floating-obstacle violations […] this controller is already acceptable",
         (11.55, 40)),
}
DIALOGUE_WRAP = {1: 23, 2: 23}
EDITORIAL_MARK = re.compile(r"\[[^\]]*\]")
CARD_HALF_WIDTH = .37   # inches
OPERATOR_COLORS = ("#e8eef6", "#3b4a5c")
AGENT_COLORS = ("#e0f0ee", "#237a74")

# candidate: (drone, floating hazard, camera x shift)
HARD_CASE_PANELS = {6: (3, 2, -.12), 7: (3, 2, -.12), 8: (3, 2, -.12), 10: (0, 3, .12), 12: (0, 3, .12)}
# values reported in the paper
HARD_CASE_EPISODES = {6: 148, 7: 82, 8: 82, 10: 13, 12: 13}
HAZARD_PASS_EPISODES = {6: 10, 7: 1, 8: 0, 10: 2, 12: 0}
VALIDATION_SEEDS = (201, 202, 203)
STILL_SIZE = (760, 700)
STILL_CAMERA = dict(azimuth=90., elevation=-62., distance=1.)
FROZEN_FIELDS = (
    "x0", "xbar", "n_agents", "t_end", "std_ini", "init_noise_mask_per_entity",
    "qvel_disturbance", "obstacles", "box_obstacles", "bounds", "agent_radius",
    "min_dist", "collision_security_margin", "control_center", "position_indices",
)


# ============================================================================
# Evaluation data and metric computation
# ============================================================================

def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def read_evaluation(directory, checkpoint_hash, count, dt):
    """Recompute every metric from saved states, policy commands and rotor thrusts."""
    config = read_json(directory / "system_config.json")
    arrays = {key: np.load(directory / f"{key}.npy", allow_pickle=False)
              for key in ("trajectories", "controls", "actuator_controls")}
    require(arrays["trajectories"].shape == (count, STEPS, 52),
            f"Unexpected trajectory count or horizon: {directory}")
    episodes = episode_metrics(arrays["trajectories"], arrays["controls"], config,
                               dt=dt, radius=TOLERANCE)
    summary = summarize(episodes)
    recorded = read_json(directory / "paper_metrics.json")
    require(recorded["checkpoint_sha256"] == checkpoint_hash,
            f"Evaluation checkpoint mismatch: {directory}")
    require(episodes == recorded["episodes"] and summary == recorded["summary"],
            f"Recomputed metrics disagree with the archive: {directory}")
    rotor = rotor_metrics(arrays["actuator_controls"], config, dt=dt)
    return dict(config=config, arrays=arrays, episodes=episodes, summary=summary,
                rotor=rotor, directory=directory, checkpoint_sha256=checkpoint_hash)


def metric_row(summary, rotor):
    return dict(
        safe_success_percent=summary["safe_success_percent"],
        median_settling_seconds=summary["median_settling_time_seconds"],
        mean_drone_and_obstacle_violations=summary["mean_drone_obstacle_violations"],
        median_rotor_effort=float(np.median(rotor["rotor_effort"])),
        median_rotor_variation=float(np.median(rotor["rotor_variation"])),
    )


def collect_data(task=TASK):
    runs = task / "artifacts/runs"
    xml = task / "assets/mjcf/crazyflies4_medium.xml"
    dt = float(ET.parse(xml).getroot().find("option").get("timestep"))
    require(dt == .025, "The paper sampling interval must be 0.025 s.")
    rows, hashes = [], {}
    incumbent = "run_000"
    for index in range(13):
        run = runs / f"run_{index:03d}"
        state = read_json(run / "run.json")
        require(state["guardrail_status"] == "pass", f"Guardrails did not pass: {run}")
        event = {} if index == 0 else read_json(decision_record(run))
        decision = "baseline" if index == 0 else event["human_decision"]
        require(decision in {"baseline", "accept", "reject", "mixed"},
                f"Unresolved decision: {run}")
        if index:
            require(event["previous_incumbent_run"] == incumbent,
                    f"Inconsistent incumbent history: {run}")
        if decision == "accept":
            incumbent = run.name
        if index:
            require(event["post_decision_incumbent_run"] == incumbent,
                    f"Inconsistent post-decision incumbent: {run}")
        checkpoint = run / "folds/fold_1/controller.eqx"
        hashes[index] = checkpoint_sha256(checkpoint)
        require(read_json(Path(str(checkpoint) + ".meta.json"))["checkpoint_sha256"] == hashes[index],
                f"Checkpoint metadata mismatch: {checkpoint}")
        evaluations = [read_evaluation(task / f"artifacts/runs/{run.name}/folds/fold_1/validation_eval/seed_{seed}",
                                       hashes[index], 80, dt) for seed in (201, 202, 203)]
        episodes = {key: sum((b["episodes"][key] for b in evaluations), [])
                    for key in evaluations[0]["episodes"]}
        summary = summarize(episodes)
        recorded = read_json(run / "paper_metrics.json")
        require(recorded == dict(episodes=episodes, summary=summary, checkpoint_sha256=hashes[index]),
                f"Pooled validation metrics disagree with the archive: {run}")
        rows.append(dict(run=index, run_id=run.name, human_decision=decision,
                         incumbent_run=incumbent, **metric_row(summary, pooled_rotor(evaluations))))
        print(f"Recomputed {run.name}: {summary['n_episodes']} validation episodes.", flush=True)
    require(incumbent == "run_012", "The paper campaign must end at run_012.")
    bundles = []
    for index in CONTROLLERS:
        root = task / f"artifacts/working/eval/test/specific_run_run_{index:03d}"
        bundle = read_evaluation(root / f"fold_1/seed_{HELDOUT_SEED}", hashes[index], 192, dt)
        for key in ("initial_states", "disturbances"):
            bundle["arrays"][key] = np.load(bundle["directory"] / f"{key}.npy", allow_pickle=False)
        if bundles:
            for field in FROZEN_FIELDS:
                require(bundle["config"][field] == bundles[0]["config"][field],
                        f"Held-out task mismatch: {field}")
            for key in ("initial_states", "disturbances"):
                require(np.array_equal(bundle["arrays"][key], bundles[0]["arrays"][key]),
                        f"Unpaired held-out scenarios: {key}")
        bundles.append(bundle)
    final = bundles[-1]
    diagnostics = review._review_diagnostics(
        trajectories=final["arrays"]["trajectories"], controls=final["arrays"]["controls"],
        actuator_controls=final["arrays"]["actuator_controls"], diagnostics={},
        system_config=final["config"], time_to_goal_radius=TOLERANCE)
    scores = diagnostics["selection_score"]
    representative = int(np.argmin(np.abs(scores - np.median(scores))))
    # Hard case: most baseline violations among the final controller's safe successes.
    baseline_violations = np.asarray(bundles[0]["episodes"]["drone_obstacle_violations"])
    final_safe = np.asarray(final["episodes"]["safe_success"])
    hard = int(np.argmax(np.where(final_safe, baseline_violations, -1)))
    require((representative, hard) == (166, 104), "Held-out cases differ from the paper figure.")
    cases = ((representative, "Representative"), (hard, "Hard case"))
    return rows, bundles, cases, dt


# ============================================================================
# Sensitivity data and sampling checks
# ============================================================================

def initially_feasible(states, config):
    """Apply the paper's clearance checks to each initial state."""
    neutral = np.broadcast_to(config["control_center"], (len(states), 1, 16))
    metrics = episode_metrics(states[:, None, :], neutral, config)
    positions = states.reshape(len(states), 4, 13)[..., config["position_indices"]]
    bounds = np.asarray(config["bounds"])
    radius = float(config["agent_radius"])
    inside = np.all((positions >= bounds[::2] + radius) &
                    (positions <= bounds[1::2] - radius), axis=(1, 2))
    return inside & (np.asarray(metrics["drone_obstacle_violations"]) == 0)


def check_sensitivity_samples(bundle, nominal, position_scale, disturbance_scale):
    config, reference = bundle["config"], nominal["config"]
    require(set(config) == set(reference), "Sensitivity configuration fields differ.")
    for key in reference:
        if key not in {"init_noise_mask_per_entity", "qvel_disturbance"}:
            require(config[key] == reference[key], f"Sensitivity changed task/controller field: {key}")
    mask = np.asarray(reference["init_noise_mask_per_entity"], dtype=float).copy()
    mask[reference["position_indices"]] *= position_scale
    require(np.allclose(config["init_noise_mask_per_entity"], mask, rtol=2e-7, atol=1e-8),
            "Incorrect sensitivity initial-position standard deviations.")
    for key, value in reference["qvel_disturbance"].items():
        if key != "std":
            require(config["qvel_disturbance"][key] == value, f"Sensitivity changed disturbance field: {key}")
    require(np.allclose(config["qvel_disturbance"]["std"],
                        np.asarray(reference["qvel_disturbance"]["std"]) * disturbance_scale,
                        rtol=2e-7, atol=1e-8), "Incorrect sensitivity disturbance standard deviations.")
    directory = bundle["directory"]
    variation = read_json(directory / "evaluation_variation.json")
    require(variation["seed"] == HELDOUT_SEED and
            variation["initial_position_std_scale"] == position_scale and
            variation["disturbance_std_scale"] == disturbance_scale,
            f"Sensitivity sampling settings mismatch: {directory}")
    initial = np.load(directory / "initial_states.npy", allow_pickle=False)
    disturbance = np.load(directory / "disturbances.npy", allow_pickle=False)
    base_initial, base_disturbance = (nominal["arrays"][key] for key in ("initial_states", "disturbances"))
    require(initial.shape == base_initial.shape and disturbance.shape == base_disturbance.shape and
            np.isfinite(initial).all() and np.isfinite(disturbance).all(),
            f"Invalid sensitivity scenario arrays: {directory}")
    resampling = read_json(directory / "initial_resampling.json")
    require(resampling["enabled"] and resampling["episodes_dropped"] == 0 and
            resampling["final_infeasible_count"] == 0 and
            resampling["attitude_and_initial_velocities_preserved"],
            f"Invalid sensitivity feasibility record: {directory}")
    indices = resampling["original_infeasible_indices"]
    attempts = np.asarray(resampling["attempts_by_episode"])
    require(attempts.shape == (192,) and np.all(attempts >= 0) and
            np.array_equal(attempts, attempts.astype(int)) and
            indices == np.flatnonzero(attempts).tolist() and
            len(indices) == resampling["original_infeasible_count"] and
            int(attempts.sum()) == resampling["position_redraws"],
            f"Inconsistent sensitivity rejection record: {directory}")
    expected = base_initial.reshape(192, 4, 13).astype(float).copy()
    center = np.asarray(reference["x0"]).reshape(4, 13)
    axes = reference["position_indices"]
    expected[..., axes] = center[:, axes] + (expected[..., axes] - center[:, axes]) * position_scale
    require(np.flatnonzero(~initially_feasible(expected.reshape(192, 52), config)).tolist() == indices,
            f"Rejection indices do not identify the infeasible draws: {directory}")
    retained = np.ones(192, dtype=bool)
    retained[indices] = False
    require(np.allclose(initial.reshape(192, 4, 13)[retained], expected[retained], atol=3e-7, rtol=0),
            f"Initial-position scaling mismatch: {directory}")
    non_position = [axis for axis in range(13) if axis not in axes]
    require(np.array_equal(initial.reshape(192, 4, 13)[..., non_position],
                           base_initial.reshape(192, 4, 13)[..., non_position]),
            f"Sensitivity changed initial attitude/velocity: {directory}")
    require(initially_feasible(initial, config).all(), f"Infeasible sensitivity starts: {directory}")
    require(np.allclose(disturbance, base_disturbance * disturbance_scale, atol=1e-8, rtol=2e-7),
            f"Disturbance pairing/scaling mismatch: {directory}")
    bundle["arrays"].update(initial_states=initial, disturbances=disturbance)


def collect_sensitivity_data(nominal_bundles, task=TASK, dt=.025):
    root = task / "artifacts/working/eval/sensitivity"
    protocol = read_json(task / "config/paper_reproduction.json")["sensitivity"]
    require(protocol["seed"] == HELDOUT_SEED and protocol["episodes_per_cell"] == 192 and
            protocol["steps"] == STEPS and protocol["dt_seconds"] == dt and
            protocol["resample_infeasible_initial_positions"], "Sensitivity protocol mismatch.")
    require(protocol["conditions"] == [dict(name=name, position_std_scale=ps, disturbance_std_scale=ds)
                                      for name, _label, ps, ds in SENSITIVITY_CONDITIONS],
            "Sensitivity conditions differ from the paper design.")
    groups, paired_positions, paired_disturbances = [], {}, {}
    for name, label, position_scale, disturbance_scale in SENSITIVITY_CONDITIONS:
        bundles, rows = [], []
        for index, nominal in zip(CONTROLLERS, nominal_bundles):
            run = f"run_{index:03d}"
            record = protocol["controllers"][run]
            checkpoint = task / f"artifacts/runs/{run}/folds/fold_1/controller.eqx"
            require(not Path(record["checkpoint"]).is_absolute() and
                    (task / "config" / record["checkpoint"]).resolve() == checkpoint.resolve() and
                    record["checkpoint_sha256"] == nominal["checkpoint_sha256"],
                    f"Sensitivity controller identity mismatch: {run}")
            directory = root / name / run / f"fold_1/seed_{HELDOUT_SEED}"
            bundle = read_evaluation(directory, nominal["checkpoint_sha256"], 192, dt)
            check_sensitivity_samples(bundle, nominal, position_scale, disturbance_scale)
            if bundles:
                for key in ("initial_states", "disturbances"):
                    require(np.array_equal(bundle["arrays"][key], bundles[0]["arrays"][key]),
                            f"Unpaired sensitivity controllers: {name}, {key}")
            bundles.append(bundle)
            rows.append(bundle_row(bundle))
        for key, scale, paired in (("initial_states", position_scale, paired_positions),
                                   ("disturbances", disturbance_scale, paired_disturbances)):
            values = bundles[0]["arrays"][key]
            if scale in paired:
                require(np.array_equal(values, paired[scale]), f"Sensitivity conditions are not paired: {key}")
            paired[scale] = values
        groups.append((label, rows))
        print(f"Recomputed sensitivity {name}: 192 paired episodes per controller.", flush=True)
    return groups


# ============================================================================
# Training-seed replicates
# ============================================================================

def bundle_row(bundle):
    return metric_row(bundle["summary"], bundle["rotor"])


def pooled_rotor(evaluations):
    return {key: np.concatenate([b["rotor"][key] for b in evaluations]) for key in evaluations[0]["rotor"]}


def collect_replicate_data(rows, bundles, sensitivity, replicates, task=TASK, dt=.025):
    """Metric rows per training seed for each paper controller: campaign seed 101 first, then the replicates."""
    seeds = replicates["train_seeds"]
    directories = {job["id"]: task / job["directory"] for job in replicates["jobs"]}
    validation = {index: [rows[index]] for index in CONTROLLERS}
    heldout = {index: [bundle_row(bundle)] for index, bundle in zip(CONTROLLERS, bundles)}
    conditions = {name: dict(zip(CONTROLLERS, ([row] for row in group)))
                  for (name, *_), (_label, group) in zip(SENSITIVITY_CONDITIONS, sensitivity)}
    for index, reference in zip(CONTROLLERS, bundles):
        for seed in seeds:
            key = f"run_{index:03d}/train_seed_{seed}"
            archive = task / "artifacts/seed_replicates" / key
            checkpoint = checkpoint_sha256(archive / "controller.eqx")
            require(read_json(archive / "controller.eqx.meta.json")["checkpoint_sha256"] == checkpoint and
                    read_json(archive / "fold_result.json")["train_seed"] == seed,
                    f"Replicate checkpoint metadata mismatch: {key}")
            evaluations = [read_evaluation(directories[f"validation/{index:03d}/{seed}/{s}"], checkpoint, 80, dt)
                           for s in (201, 202, 203)]
            episodes = {name: sum((b["episodes"][name] for b in evaluations), [])
                        for name in evaluations[0]["episodes"]}
            summary = summarize(episodes)
            require(read_json(archive / "paper_metrics.json") ==
                    dict(episodes=episodes, summary=summary, checkpoint_sha256=checkpoint),
                    f"Pooled replicate validation metrics disagree with the archive: {key}")
            validation[index].append(metric_row(summary, pooled_rotor(evaluations)))
            nominal = read_evaluation(directories[f"heldout/{index:03d}/{seed}/{HELDOUT_SEED}"], checkpoint, 192, dt)
            for name in ("initial_states", "disturbances"):
                nominal["arrays"][name] = np.load(nominal["directory"] / f"{name}.npy", allow_pickle=False)
                require(np.array_equal(nominal["arrays"][name], reference["arrays"][name]),
                        f"Unpaired replicate held-out scenarios: {key}, {name}")
            heldout[index].append(bundle_row(nominal))
            for name, _label, position_scale, disturbance_scale in SENSITIVITY_CONDITIONS:
                bundle = read_evaluation(directories[f"{name}/{index:03d}/{seed}/{HELDOUT_SEED}"], checkpoint, 192, dt)
                check_sensitivity_samples(bundle, nominal, position_scale, disturbance_scale)
                conditions[name][index].append(bundle_row(bundle))
            print(f"Recomputed replicate {key}: validation, held-out and sensitivity.", flush=True)
    return validation, heldout, conditions


# ============================================================================
# LaTeX table creation
# ============================================================================

def controller_table(rows, bundles, output):
    validation = [rows[index] for index in CONTROLLERS]
    heldout = [bundle_row(b) for b in bundles]
    specs = TABLE_METRICS
    lines = [r"\begin{table}[pos=t]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Validation} & \multicolumn{3}{c}{Held-out} \\",
             r"\cmidrule(lr){2-4}", r"\cmidrule(l){5-7}",
             r" & Baseline & \shortstack{Early\\(cand.~7)} & \shortstack{Final\\(cand.~12)}",
             r" & Baseline & \shortstack{Early\\(cand.~7)} & \shortstack{Final\\(cand.~12)} \\",
             r"\midrule"]
    for label, key, decimals in specs:
        if key == "median_rotor_effort":
            lines.append(r"\midrule")
        cells = []
        for split in (validation, heldout):
            for row in split:
                value = f"{row[key]:.{decimals}f}"
                if key == "median_settling_seconds" and row[key] == STEPS * .025:
                    value += r"^{\dagger}"
                cells.append("$" + value + "$")
        lines.append(label + "\n & " + " & ".join(cells[:3]) + "\n & " + " & ".join(cells[3:]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}",
                  "% Dagger: nonsettling episodes are capped at the 9 s horizon."])
    path = output / "nanodrone_results.txt"
    path.write_text("\n".join(lines) + "\n")
    print(f"Saved {path}", flush=True)
    return path


def sensitivity_table(groups, output):
    """Write the three-condition appendix table from recomputed metrics."""
    lines = [r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule"]
    for index, (label, _rows) in enumerate(groups):
        lines.append(r" & \multicolumn{3}{c}{" + label + "}" + (r" \\" if index == 2 else ""))
    lines.extend([r"\cmidrule(lr){2-4}", r"\cmidrule(lr){5-7}", r"\cmidrule(l){8-10}"])
    header = r" & Baseline & \shortstack{Early\\(cand.~7)} & \shortstack{Final\\(cand.~12)}"
    lines.extend([header, header, header + r" \\", r"\midrule"])
    for label, key, decimals in TABLE_METRICS:
        if key == "median_rotor_effort":
            lines.append(r"\midrule")
        lines.append(label)
        for index, (_condition, rows) in enumerate(groups):
            cells = []
            for row in rows:
                text = f"{row[key]:.{decimals}f}"
                if key == "median_settling_seconds" and row[key] == STEPS * .025:
                    text += r"^{\dagger}"
                cells.append("$" + text + "$")
            lines.append(" & " + " & ".join(cells) + (r" \\" if index == 2 else ""))
    lines.extend([r"\bottomrule", r"\end{tabular}",
                  "% 192 paired episodes per controller and condition; base seed 1901.",
                  "% Initial-position proposal standard deviations are scaled by 4; infeasible joint draws",
                  "% are resampled before simulation. Attitudes and initial velocities are preserved.",
                  "% No rollout outcomes are discarded. Dagger: nonsettling episodes capped at 9 s."])
    path = output / "nanodrone_sensitivity.txt"
    path.write_text("\n".join(lines) + "\n")
    print(f"Saved {path}", flush=True)
    return path


def mean_std_cell(values, key, decimals):
    """Mean with the sample standard deviation over training seeds in brackets."""
    text = f"{np.mean(values):.{decimals}f}"
    if key == "median_settling_seconds" and all(value == STEPS * .025 for value in values):
        text += r"^{\dagger}"
    return "$" + text + f"\\ (\\pm {np.std(values, ddof=1):.{decimals}f})$"


def seed_note(seeds):
    return (f"% Mean ($\\pm$ sample standard deviation) over training seeds {', '.join(map(str, seeds))}.")


def replicate_results_table(validation, heldout, seeds, output):
    """The controller table as mean and standard deviation over training seeds."""
    lines = [r"\begin{table}[pos=t]", r"\centering", r"\footnotesize",
             r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
             r" & \multicolumn{3}{c}{Validation} & \multicolumn{3}{c}{Held-out} \\",
             r"\cmidrule(lr){2-4}", r"\cmidrule(l){5-7}",
             r" & Baseline & \shortstack{Early\\(cand.~7)} & \shortstack{Final\\(cand.~12)}",
             r" & Baseline & \shortstack{Early\\(cand.~7)} & \shortstack{Final\\(cand.~12)} \\",
             r"\midrule"]
    for label, key, decimals in TABLE_METRICS:
        if key == "median_rotor_effort":
            lines.append(r"\midrule")
        cells = [mean_std_cell([row[key] for row in split[index]], key, decimals)
                 for split in (validation, heldout) for index in CONTROLLERS]
        lines.append(label + "\n & " + " & ".join(cells[:3]) + "\n & " + " & ".join(cells[3:]) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", seed_note(seeds),
                  "% Dagger: nonsettling episodes are capped at the 9 s horizon."])
    path = output / "nanodrone_results_seeds.txt"
    path.write_text("\n".join(lines) + "\n")
    print(f"Saved {path}", flush=True)
    return path


def replicate_sensitivity_table(conditions, seeds, output):
    """The sensitivity table as mean and standard deviation over training seeds.

    The wider cells do not fit three conditions side by side, so the combined
    condition gets its own block below the two single-factor conditions.
    """
    lines = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule"]
    header = r" & Baseline & \shortstack{Early\\(cand.~7)} & \shortstack{Final\\(cand.~12)}"
    for block, group in enumerate((SENSITIVITY_CONDITIONS[:2], SENSITIVITY_CONDITIONS[2:])):
        if block:
            lines.append(r"\midrule[\heavyrulewidth]")
        lines.append("".join(r" & \multicolumn{3}{c}{" + label + "}" for _name, label, *_ in group) + r" \\")
        lines.extend(r"\cmidrule(" + ("l" if index == len(group) - 1 else "lr") + f"){{{2 + 3 * index}-{4 + 3 * index}}}"
                     for index in range(len(group)))
        lines.extend([header * len(group) + r" \\", r"\midrule"])
        for label, key, decimals in TABLE_METRICS:
            if key == "median_rotor_effort":
                lines.append(r"\midrule")
            cells = [mean_std_cell([row[key] for row in conditions[name][controller]], key, decimals)
                     for name, *_ in group for controller in CONTROLLERS]
            lines.append(label + "\n & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", seed_note(seeds),
                  "% 192 paired episodes per controller, condition and training seed; base seed 1901.",
                  "% Dagger: nonsettling episodes capped at 9 s."])
    path = output / "nanodrone_sensitivity_seeds.txt"
    path.write_text("\n".join(lines) + "\n")
    print(f"Saved {path}", flush=True)
    return path


# ============================================================================
# Paper figures
# ============================================================================

def save_figure(fig, output, name):
    path = output / f"{name}.pdf"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}", flush=True)


def polish_axis(ax, key: str, horizon: float) -> None:
    ax.grid(axis="y", alpha=0.18)
    if key.endswith("percent"):
        ax.set_ylim(-3, 103)
    elif key == "median_settling_seconds":
        ax.set_ylim(0, horizon * 1.07)
        ax.axhline(horizon, color="0.65", lw=0.7, ls=":")
        ax.set_yticks([0, 3, 6, horizon], ["0", "3", "6", "9 (cap)"])
    else:
        ax.set_ylim(bottom=0)

def campaign_trace(rows, output, horizon):
    styles = DECISION_STYLES
    fig, axes = plt.subplots(1, 3, figsize=(6.48, 2.95), sharex=True, layout="constrained")
    keys = (("safe_success_percent", "Safe successes (%)"),
            ("median_rotor_variation", "Median rotor-thrust rate (N/s)"),
            ("median_rotor_effort", "Median RMS thrust deviation (mN)"))
    for panel, ax, (key, label) in zip("abc", axes, keys):
        for status, (color, marker, _) in styles.items():
            subset = [r for r in rows if r["human_decision"] == status]
            ax.scatter([r["run"] for r in subset], [r[key] for r in subset],
                       facecolor="white" if status == "baseline" else color,
                       edgecolor=color if status == "baseline" else "white",
                       linewidths=1.0 if status == "baseline" else .5,
                       marker=marker, s=24, zorder=5)
        incumbent_values = [rows[int(r["incumbent_run"].split("_")[1])][key] for r in rows]
        ax.step(range(13), incumbent_values, where="post", color="#808080", lw=.9,
                linestyle=(0, (4, 3)), zorder=2)
        ax.set_xlim(-0.35, 12.35)
        ax.set_title(f"({panel}) {label}", loc="left", pad=4, fontsize=8.5)
        polish_axis(ax, key, horizon)
        for spine in ax.spines.values():
            spine.set_color("#222222")
            spine.set_linewidth(.6)
        ax.tick_params(axis="both", which="both", colors="#222222", width=.6, length=2.5, labelsize=8)
        ax.grid(axis="y", color="#dedede", linewidth=.5, alpha=1)
        ax.set_xticks(range(13))
        ax.set_xlabel("Candidate", fontsize=8, labelpad=2)
    handles = [Line2D([], [], color=c, marker=m, ls="none", label=label,
                      markerfacecolor="white" if status == "baseline" else c,
                      markeredgecolor=c if status == "baseline" else "white",
                      markersize=5, markeredgewidth=1.0 if status == "baseline" else .5)
               for status, (c, m, label) in styles.items()]
    fig.legend(handles=handles, loc="outside upper center",
               frameon=False, fontsize=8.5, handlelength=1.1, columnspacing=1.8, ncol=4)
    key = [Line2D([], [], ls="none", label=f"{r}: {label}") for r, label in enumerate(CHANGE_LABELS)]
    fig.legend(handles=key, loc="outside lower center", frameon=False, fontsize=7.5,
               ncol=5, handlelength=0, handletextpad=0, columnspacing=1.4, labelspacing=.25)
    save_figure(fig, output, "nanodrone_3metric_progress")


def check_dialogue_quotes(task=TASK):
    """Every quote fragment must appear in the archived proposal or operator feedback it cites."""
    def normalize(text):
        return " ".join(text.replace("’", "'").split()).lower()

    for candidate, (hypothesis, feedback, _anchor) in DIALOGUE_CARDS.items():
        run = task / f"artifacts/runs/run_{candidate:03d}"
        for quote, sources in ((hypothesis, [run / "proposal.md"]),
                               (feedback, sorted(run.glob("feedback_events/*/raw.md")))):
            if quote is None:
                continue
            require(sources and all(path.is_file() for path in sources), f"Missing quote source in {run}")
            text = normalize(" ".join(path.read_text() for path in sources))
            for fragment in EDITORIAL_MARK.split(quote):
                require(normalize(fragment) in text,
                        f"Quote fragment not found in {run.name}: {fragment.strip()!r}")


def operator_icon(fig, x, y):
    transform, color = fig.dpi_scale_trans, OPERATOR_COLORS[1]
    fig.add_artist(Circle((x, y + .028), .021, transform=transform, color=color, lw=0))
    fig.add_artist(Wedge((x, y - .035), .040, 0, 180, transform=transform, color=color, lw=0))


def agent_icon(fig, x, y):
    transform, color = fig.dpi_scale_trans, AGENT_COLORS[1]
    fig.add_artist(FancyBboxPatch((x - .036, y - .032), .072, .056, boxstyle="round,pad=0,rounding_size=0.012",
                                  transform=transform, color=color, lw=0))
    for dx in (-.015, .015):
        fig.add_artist(Circle((x + dx, y - .006), .008, transform=transform, color="white", lw=0))
    fig.add_artist(Line2D([x, x], [y + .024, y + .045], transform=transform, color=color, lw=.8))
    fig.add_artist(Circle((x, y + .048), .008, transform=transform, color=color, lw=0))


def quote_bubble(fig, x, top, text, fill, align, wrap):
    """Draw one quote at (x, top) inches and return its bubble extent in inches."""
    artist = fig.text(x, top, textwrap.fill(text, wrap), transform=fig.dpi_scale_trans, ha=align, va="top",
                      fontsize=7, style="italic", linespacing=1.05, color="#1e1e1e", zorder=5,
                      bbox=dict(boxstyle="round,pad=0.32,rounding_size=0.5", fc=fill, ec="none"))
    fig.canvas.draw()
    return artist.get_bbox_patch().get_window_extent().transformed(fig.dpi_scale_trans.inverted())


def quote_card(fig, x, top, hypothesis, feedback, wrap):
    """Agent hypothesis (right-aligned) above the operator's feedback (left-aligned), centred on x."""
    boxes = []
    if hypothesis:
        box = quote_bubble(fig, x + CARD_HALF_WIDTH, top, hypothesis, AGENT_COLORS[0], "right", wrap)
        agent_icon(fig, box.x1 + .06, box.y1 - .07)
        boxes.append(box)
        top = box.y0 - .045
    box = quote_bubble(fig, x - CARD_HALF_WIDTH, top, feedback, OPERATOR_COLORS[0], "left", wrap)
    operator_icon(fig, box.x0 - .06, box.y1 - .07)
    boxes.append(box)
    return Bbox.union(boxes)


def dialogue_trace(rows, output):
    """Violations of every candidate with the incumbent line and quote cards for six candidates."""
    violations = [row["mean_drone_and_obstacle_violations"] for row in rows]
    fig = plt.figure(figsize=(6.3, 4.35))
    ax = fig.add_axes([.085, .11, .905, .835])
    ax.set_yscale("log")
    ax.set(xlim=(-.6, 12.6), ylim=(.035, 45))
    ticks = (.05, .1, .2, .5, 1, 2, 5)
    ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
    ax.minorticks_off()
    for tick in ticks:
        ax.axhline(tick, color="#ededed", lw=.6, zorder=0)
    ax.set_xticks(range(13))
    ax.set_xlabel("Candidate")
    ax.set_ylabel("Mean drone/obstacle violations per episode", loc="bottom")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_bounds(.035, 7)
    incumbent = [violations[int(row["incumbent_run"].split("_")[1])] for row in rows]
    ax.step(range(13), incumbent, where="post", color=DECISION_STYLES["accept"][0], lw=1.4, alpha=.55, zorder=2)
    for row, value in zip(rows, violations):
        color, marker, _ = DECISION_STYLES[row["human_decision"]]
        baseline = row["human_decision"] == "baseline"
        ax.scatter([row["run"]], [value], marker=marker, s=66 if marker == "X" else 62, zorder=6,
                   facecolor="white" if baseline else color, edgecolor=color if baseline else "white",
                   linewidths=1.4 if baseline else .6)
    fig.canvas.draw()
    to_inches = (ax.transData + fig.dpi_scale_trans.inverted()).transform
    for candidate, (hypothesis, feedback, anchor) in DIALOGUE_CARDS.items():
        card = quote_card(fig, *to_inches(anchor), hypothesis, feedback, DIALOGUE_WRAP.get(candidate, 17))
        point = (candidate, violations[candidate])
        x, y = to_inches(point)
        start = (np.clip(x, card.x0 + .1, card.x1 - .1), card.y1 + .02 if y > card.y1 else card.y0 - .02)
        fig.add_artist(ConnectionPatch(start, point, coordsA=fig.dpi_scale_trans, coordsB=ax.transData,
                                       color=DECISION_STYLES[rows[candidate]["human_decision"]][0],
                                       lw=.7, alpha=.8, shrinkB=4, zorder=1))
    handles = [Line2D([], [], ls="none", marker=marker, ms=6.5 if marker == "X" else 6, label=label,
                      markerfacecolor="white" if status == "baseline" else color,
                      markeredgecolor=color if status == "baseline" else "white",
                      markeredgewidth=1.4 if status == "baseline" else .6)
               for status, (color, marker, label) in DECISION_STYLES.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, 1.), ncol=4, fontsize=8, frameon=False,
               handletextpad=.3, columnspacing=1.8)
    save_figure(fig, output, "nanodrone_dialogue_trace")


def draw_box(ax, center: np.ndarray, half: np.ndarray, **style) -> None:
    vertices = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half + center
    faces = ((0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5))
    ax.add_collection3d(Poly3DCollection([vertices[list(face)] for face in faces], **style))

def draw_hazards(ax, cfg: dict) -> None:
    for box in cfg["box_obstacles"]:
        draw_box(ax, np.array(box["center"]), np.array(box["half_extents"]),
                 facecolors="#858585", edgecolors="#676767", linewidths=0.3, alpha=0.16)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 20), np.linspace(0, np.pi, 12))
    sphere = (np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v))
    for obs in cfg["obstacles"]:
        xyz = [obs["center"][d] + obs["radii"][d] * sphere[d] for d in range(3)]
        ax.plot_surface(*xyz, color="#969696", alpha=0.17, linewidth=0, shade=False)
    bounds = np.array(cfg["bounds"]).reshape(3, 2)
    draw_box(ax, bounds.mean(axis=1), np.diff(bounds, axis=1).ravel() / 2,
             facecolors=(0, 0, 0, 0), edgecolors="#999999", linewidths=0.45)

def heldout_figure(baseline: dict, final: dict, output: Path, dt: float,
                   cases: tuple,
                   name: str = "nanodrone_trajs") -> None:
    with plt.rc_context({**PAPER_STYLE, "font.size": 16, "axes.labelsize": 16,
                         "axes.titlesize": 16.5, "xtick.labelsize": 15.5, "ytick.labelsize": 15.5}):
        _draw_heldout_comparison(baseline, final, output, dt, cases, name)

def _draw_heldout_comparison(baseline: dict, final: dict, output: Path, dt: float,
                             cases: tuple, name: str) -> None:
    fig = plt.figure(figsize=(14.4, 4.0 * len(cases)), layout="constrained")
    grid = fig.add_gridspec(len(cases), 3, width_ratios=(1, 1, 1.45), wspace=.12)
    column_styles = (("#79508f", "#f6f2f8"), ("#168368", "#f0f7f4"))
    bundles = (baseline, final)
    cfg = final["config"]
    colors = review._fallback_agent_plot_colors(cfg)
    positions_by_case = [[review._positions(b["arrays"]["trajectories"][episode], b["config"])
                          for b in bundles] for episode, _ in cases]
    targets = review._goal_positions(cfg)
    bounds = np.array(cfg["bounds"]).reshape(3, 2)
    all_positions = np.concatenate([p.reshape(-1, 3) for positions in positions_by_case for p in positions]
                                   + [targets, review._positions(final["arrays"]["initial_states"][[c[0] for c in cases]], cfg).reshape(-1, 3)])
    low = np.minimum(bounds[:, 0], all_positions.min(axis=0)) - 0.06
    high = np.maximum(bounds[:, 1], all_positions.max(axis=0)) + 0.06
    limits = list(zip(low, high))
    error_series = [[review._position_error_series_all(b["arrays"]["trajectories"][episode:episode + 1], b["config"])[0].max(axis=1)
                     for b in bundles] for episode, _ in cases]
    max_error = max(float(series.max()) for pair in error_series for series in pair)
    for case_index, ((episode, case_label), positions) in enumerate(zip(cases, positions_by_case)):
        start = review._positions(final["arrays"]["initial_states"][episode], cfg)
        for index, (p, label) in enumerate(zip(positions, ("Baseline", "Final"))):
            ax = fig.add_subplot(grid[case_index, index], projection="3d")
            accent, tint = column_styles[index]
            ax.set_facecolor(tint)
            ax.set_proj_type("ortho")
            draw_hazards(ax, cfg)
            for drone, color in enumerate(colors):
                path = np.concatenate([start[drone][None, :], p[:, drone, :]])
                ax.plot(*path.T, color=color, lw=2)
                ax.scatter(*start[drone], color=color, s=36, marker="o", edgecolors="white", depthshade=False)
                ax.scatter(*targets[drone], color=color, s=52, marker="x", linewidths=1.8, depthshade=False)
            ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2], xlabel="x (m)", ylabel="y (m)", zlabel="z (m)")
            ax.set_box_aspect(_readable_3d_box_aspect(*limits))
            ax.view_init(elev=24, azim=-58)
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([-1, 0, 1])
            ax.set_zticks([0, .4, .8])
            ax.tick_params(labelsize=15.5, pad=0, colors="#666666")
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.line.set_color("#bdbdbd")
                axis._axinfo["grid"].update(color="#dddddd", linewidth=.6)
                axis.labelpad = 5
            panel = "abcdef"[case_index * 3 + index]
            ax.set_title(f"({panel}) {label} · {case_label}", color=accent, pad=12,
                         bbox={"boxstyle": "round,pad=.35", "facecolor": tint,
                               "edgecolor": accent, "linewidth": .7})
        ax = fig.add_subplot(grid[case_index, 2])
        for series, label, color, style in zip(error_series[case_index], ("Baseline", "Final"), ("#79508f", "#168368"), ("--", "-")):
            ax.plot(np.arange(STEPS) * dt, series, label=label, color=color, ls=style, lw=2)
        ax.axhline(TOLERANCE, color="0.35", lw=1.2, ls=":", label="0.12 m threshold")
        ax.set(xlabel="Time (s)", ylabel="Maximum target error (m)", xlim=(0, STEPS * dt), ylim=(0, 1.05 * max_error))
        ax.set_title(f"({'abcdef'[case_index * 3 + 2]}) Target error · {case_label}", loc="left", pad=12)
        ax.set_xticks([0, 3, 6, 9])
        ax.spines[["top", "right"]].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#bdbdbd")
        ax.tick_params(colors="#666666", width=.8)
        ax.grid(color="#dedede", linewidth=.7)
        ax.legend(fontsize=15.5, frameon=False, loc="upper right", handlelength=2.3)
    save_figure(fig, output, name)

# ============================================================================
# Scene rendering: render palette, scene screenshot and held-out videos
# ============================================================================

PAPER_MATERIALS = {
    "air_hazard_mat": "0.80 0.14 0.14 0.26",
    "air_hazard_core_mat": "0.66 0.07 0.07 0.58",
    "hazard_ring_mat": "0.72 0.10 0.10 0.62",
    "wall_mat": "0.93 0.94 0.96 0.22",
    "gate_mat": "0.52 0.55 0.58 0.80",
}
DRONE_MARKER = dict(radius=0.012, height=0.012)
ARENA_WALLS = ("arena_back", "arena_front", "arena_left", "arena_right")
HIDDEN_GEOM_GROUP = 4  
SCENE_CAMERA = dict(lookat=(-0.10, -0.08, 0.22), distance=3.1, azimuth=30.0, elevation=-32.0)
SCENE_SIZE = (1920, 1080)


def task_scene(xml_path):
    """Parse the task MJCF with an absolute mesh directory, so that edited copies compile anywhere."""
    tree = ET.parse(xml_path)
    compiler = tree.getroot().find("compiler")
    compiler.set("meshdir", str((xml_path.parent / compiler.get("meshdir")).resolve()))
    return tree


def compile_render_model(tree, workspace, name, width, height):
    """Compile an MJCF tree with an offscreen framebuffer of at least width x height."""
    import mujoco

    source = workspace / f"{name}.xml"
    tree.write(source, encoding="unicode")
    return mujoco.MjModel.from_xml_path(str(vis.build_recording_xml(source, offwidth=width, offheight=height)))


def paper_scene_model(xml_path, workspace, width, height):
    """Compile the styled render model; return it with each drone's color from the unstyled model."""
    tree = task_scene(xml_path)
    root = tree.getroot()
    base = compile_render_model(tree, workspace, "scene", width, height)
    colors = vis.infer_agent_colors_from_model(base, n_agents=4, qpos_dim_per_entity=7, alpha=1.0)
    for material in root.iter("material"):
        if material.get("name") in PAPER_MATERIALS:
            material.set("rgba", PAPER_MATERIALS[material.get("name")])
    for index, color in enumerate(colors, 1):
        body = root.find(f".//body[@name='cf{index}']")
        require(body is not None, f"Missing drone body cf{index} in {xml_path}")
        ET.SubElement(body, "geom", name=f"paper_marker_d{index}", type="sphere",
                      size=str(DRONE_MARKER["radius"]), pos=f"0 0 {DRONE_MARKER['height']}",
                      rgba=" ".join(f"{value:.4f}" for value in color), contype="0", conaffinity="0")
    model = compile_render_model(tree, workspace, "paper_scene", width, height)
    require((model.nq, model.nv, model.nu, model.nbody) == (base.nq, base.nv, base.nu, base.nbody),
            "The render-only palette changed the model structure.")
    return model, colors


def camera_side_wall_culler(model):
    """Return a per-frame function that hides the arena walls between the camera and the room."""
    import mujoco

    walls = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in ARENA_WALLS]
    require(min(walls) >= 0, "Missing arena wall geoms.")
    shown = {geom: int(model.geom_group[geom]) for geom in walls}

    def cull(model, camera):
        azimuth, elevation = np.deg2rad([camera.azimuth, camera.elevation])
        forward = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
        position = np.asarray(camera.lookat) - camera.distance * forward
        for geom in walls:
            axis = int(np.argmin(model.geom_size[geom]))  # A wall is thin along its normal.
            center = model.geom_pos[geom]
            outside = (position[axis] - center[axis]) * np.sign(center[axis]) > 0
            model.geom_group[geom] = HIDDEN_GEOM_GROUP if outside else shown[geom]

    return cull


def render_scene_still(output, xml_path, system_config):
    """Render the nominal initial configuration from a fixed camera."""
    import imageio.v2 as imageio
    import mujoco

    output.mkdir(parents=True, exist_ok=True)
    width, height = SCENE_SIZE
    with tempfile.TemporaryDirectory(prefix="crazyflie_paper_") as temporary:
        model, _ = paper_scene_model(xml_path, Path(temporary), width, height)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        nominal = np.asarray(system_config["x0"], dtype=float).reshape(4, 13)
        for index, state in enumerate(nominal, 1):
            body = model.body(f"cf{index}").id
            require(np.allclose(data.xpos[body], state[:3]) and np.allclose(data.xquat[body], state[3:7]),
                    f"Scene drone cf{index} is not at the nominal initial state.")
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = SCENE_CAMERA["lookat"]
        camera.distance = SCENE_CAMERA["distance"]
        camera.azimuth = SCENE_CAMERA["azimuth"]
        camera.elevation = SCENE_CAMERA["elevation"]
        camera_side_wall_culler(model)(model, camera)
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            renderer.update_scene(data, camera=camera)
            destination = output / "nanodrone_scene.png"
            imageio.imwrite(destination, renderer.render())
    print(f"Saved {destination}", flush=True)


def reviewed_hard_case(task, candidate):
    """Validation seed and rollout index of the hard case shown to the operator for this candidate."""
    run = f"run_{candidate:03d}"
    reviews = sorted((task / f"artifacts/runs/{run}/evidence/reviews").glob("review_*/selection.json"))
    require(len(reviews) == 1, f"Expected exactly one evidence review for {run}.")
    selection = read_json(reviews[0])
    hard = [item for item in selection["evidence"] if item["category"] == "hard_case"]
    require(selection["candidate_run"] == run and len(hard) == 1 and
            hard[0]["selection_notes"]["basis"] == "highest_paired_difficulty",
            f"Unexpected hard-case selection: {reviews[0]}")
    return hard[0]["validation_seed"], hard[0]["rollout_index"]


def inside_hazard(positions, obstacle):
    """True where a drone centre lies inside the floating ellipsoid (the paper's violation rule)."""
    normalized = (positions - np.asarray(obstacle["center"])) / np.asarray(obstacle["radii"])
    return np.sum(normalized ** 2, axis=-1) < 1


def draw_path(scene, points, rgba, width):
    """Append a polyline of capsules to a MuJoCo scene."""
    import mujoco

    for start, end in zip(points[:-1], points[1:]):
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                            np.asarray(rgba, dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                             start.astype(np.float64), end.astype(np.float64))
        scene.ngeom += 1


def render_hazard_approach(renderer, model, states, drone, obstacle, color, shift):
    """Frame at the drone's closest approach to the hazard, with its path drawn."""
    import mujoco

    path = states[:, drone, :3]
    data = mujoco.MjData(model)
    approach = int(np.argmin(np.sum(((path - obstacle["center"]) / obstacle["radii"]) ** 2, axis=-1)))
    data.qpos[:] = states[approach, :, :7].ravel()
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = np.asarray(obstacle["center"]) + (shift, 0, 0)
    camera.azimuth, camera.elevation, camera.distance = (STILL_CAMERA[key] for key in ("azimuth", "elevation", "distance"))
    renderer.update_scene(data, camera=camera)
    draw_path(renderer.scene, path[::2], (*color[:3], .95), .0065)
    inside = inside_hazard(path, obstacle)
    if inside.any():
        draw_path(renderer.scene, path[inside], (.95, 0, 0, 1), .011)
    return renderer.render()


def render_hard_case_stills(task, rows, output, xml_path):
    """One still per reviewed hard case, at the concerned drone's closest approach to the hazard."""
    import mujoco

    width, height = STILL_SIZE
    with tempfile.TemporaryDirectory(prefix="crazyflie_paper_") as temporary:
        model = compile_render_model(task_scene(xml_path), Path(temporary), "scene", width, height)
        require(model.nq == 4 * 7, "Expected four free-flying drones and no other free joints.")
        with plt.rc_context(COMPACT_STYLE), mujoco.Renderer(model, height=height, width=width,
                                                             max_geom=4000) as renderer:
            fig, axes = plt.subplots(1, len(HARD_CASE_PANELS), figsize=(6.3, 1.6))
            fig.subplots_adjust(left=.003, right=.997, top=.86, bottom=.01, wspace=.035)
            for ax, (candidate, (drone, hazard, shift)) in zip(axes, HARD_CASE_PANELS.items()):
                seed, episode = reviewed_hard_case(task, candidate)
                validation = task / f"artifacts/runs/run_{candidate:03d}/folds/fold_1/validation_eval"
                config = read_json(validation / f"seed_{seed}/system_config.json")
                require(config["position_indices"] == [0, 1, 2], "Drone positions must be state entries 0-2.")
                obstacles = config["obstacles"]
                colors = review._fallback_agent_plot_colors(config)
                states = {s: np.load(validation / f"seed_{s}/trajectories.npy", allow_pickle=False).reshape(80, STEPS, 4, 13)
                          for s in VALIDATION_SEEDS}
                passes = sum(int(np.any([inside_hazard(states[s][..., :3], o) for o in obstacles], axis=(0, 2, 3)).sum())
                             for s in VALIDATION_SEEDS)
                number = (seed - VALIDATION_SEEDS[0]) * 80 + episode + 1
                require(number == HARD_CASE_EPISODES[candidate] and passes == HAZARD_PASS_EPISODES[candidate],
                        f"Candidate {candidate}: hard case {number} with {passes} hazard pass-through episodes "
                        "differs from the paper figure.")
                print(f"Rendering hard case of candidate {candidate}: episode {number}, "
                      f"{passes} episodes with a floating-hazard pass-through.", flush=True)
                image = render_hazard_approach(renderer, model, states[seed][episode], drone,
                                               obstacles[hazard], colors[drone], shift)
                ax.imshow(image, interpolation="none")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color("#bdbdbd")
                ax.text(.03, .97, f"episode {number}", transform=ax.transAxes, ha="left", va="top", fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=.85))
                color, marker, _ = DECISION_STYLES[rows[candidate]["human_decision"]]
                box = ax.get_position()
                fig.text(box.x0 + .004, box.y1 + .075, {"o": "●", "D": "◆", "X": "✖"}[marker], color=color, fontsize=8,
                         va="center")
                fig.text(box.x0 + .026, box.y1 + .075, f"Candidate {candidate}", fontsize=7.4, va="center",
                         weight="bold")
            save_figure(fig, output, "nanodrone_hardcase_stills")


def render_videos(baseline, final, cases, output, xml_path):
    """Replay the same two cases as the trajectory figure, without simulation."""
    import imageio.v2 as imageio
    import mujoco

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="crazyflie_paper_") as temporary:
        model, drone_colors = paper_scene_model(xml_path, Path(temporary), 1920, 1080)
        cull_walls = camera_side_wall_culler(model)
        fps = 1.0 / float(model.opt.timestep)
        for episode, case_label in cases:
            case = case_label.lower().replace(" ", "_")
            for bundle, label in ((baseline, "baseline"), (final, "final")):
                destination = output / f"nanodrone_heldout_{case}_{label}.mp4"
                title = f"{label.title()} | {case_label.title()} | Held-out seed {HELDOUT_SEED}"
                config = bundle["config"]
                layout = dict(dof_per_entity=int(config["dof_per_entity"]),
                              qpos_dim_per_entity=int(config["qpos_dim_per_entity"]),
                              qvel_dim_per_entity=int(config["qvel_dim_per_entity"]))
                args = vis.build_review_record_args(
                    camera="orbit", record_width=1920, record_height=1080, record_fps_value=fps,
                    playback_speed=1.0, show_traces=True, record_distance=4.0,
                    trace_width=.004, trace_z=.012)
                dataset = vis.TrajectorySet(title, bundle["directory"] / "trajectories.npy",
                                            bundle["arrays"]["trajectories"], None)
                colors = [np.array([*color[:3], args.trace_alpha], dtype=np.float32) for color in drone_colors]
                print(f"Rendering {destination.name}: episode {episode}.", flush=True)
                with tempfile.NamedTemporaryFile(suffix=".mp4", prefix=".render_", dir=output, delete=False) as handle:
                    temporary_video = Path(handle.name)
                try:
                    with vis.make_renderer(model, args) as renderer:
                        with imageio.get_writer(str(temporary_video), fps=fps, codec="libx264",
                                                quality=8, macro_block_size=1, pixelformat="yuv420p",
                                                output_params=["-movflags", "+faststart"]) as writer:
                            vis.write_recorded_clip(
                                writer=writer, renderer=renderer, model=model, data=mujoco.MjData(model),
                                dataset=dataset, rollout_idx=episode, args=args,
                                agent_colors=colors, before_render=cull_walls, **layout)
                    temporary_video.replace(destination)
                finally:
                    temporary_video.unlink(missing_ok=True)
                print(f"Saved {destination}", flush=True)


# ============================================================================
# Command-line entry point
# ============================================================================

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=TASK / "artifacts/working",
                        help="Output root containing paper_figures/ and paper_videos/.")
    parser.add_argument("--skip-videos", action="store_true",
                        help="Evaluate or reuse bundles, write the plot PDFs and all tables; "
                             "skip MuJoCo rendering (scene still, hard-case stills and videos).")
    args = parser.parse_args(argv)
    started = time.monotonic()
    recipe = load_recipe(TASK)
    with tempfile.TemporaryDirectory(prefix="crazyflie_paper_") as temporary:
        workspace = Path(temporary)
        records = regenerate(TASK, workspace, recipe)
        reused = sum(record["reused"] for record in records)
        rows, bundles, cases, dt = collect_data(TASK)
        sensitivity = collect_sensitivity_data(bundles, task=TASK, dt=dt)
        staged = workspace / "finished"
        figures = staged / "paper_figures"
        figures.mkdir(parents=True)
        with plt.rc_context(PAPER_STYLE):
            campaign_trace(rows, figures, STEPS * dt)
        check_dialogue_quotes(TASK)
        with plt.rc_context(COMPACT_STYLE):
            dialogue_trace(rows, figures)
        heldout_figure(bundles[0], bundles[-1], figures, dt, cases)
        controller_table(rows, bundles, figures)
        sensitivity_table(sensitivity, figures)
        replicates = recipe.get("seed_replicates")
        if replicates:
            seeds = [101, *replicates["train_seeds"]]
            validation, heldout, conditions = collect_replicate_data(rows, bundles, sensitivity, replicates, TASK, dt)
            replicate_results_table(validation, heldout, seeds, figures)
            replicate_sensitivity_table(conditions, seeds, figures)
        if not args.skip_videos:
            xml_path = TASK / "assets/mjcf/crazyflies4_medium.xml"
            render_scene_still(figures, xml_path, bundles[-1]["config"])
            render_hard_case_stills(TASK, rows, figures, xml_path)
            render_videos(bundles[0], bundles[-1], cases, staged / "paper_videos", xml_path)
        validate_finished_outputs(staged, args.skip_videos, seed_tables=bool(replicates))
        publish_outputs(staged, args.output_dir)
    print(f"Reproduced paper outputs in {args.output_dir} from {len(records)} verified evaluations "
          f"({reused} reused, {len(records) - reused} recomputed and kept) "
          f"in {time.monotonic() - started:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
