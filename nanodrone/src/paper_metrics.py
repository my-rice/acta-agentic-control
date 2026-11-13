"""Frozen physical diagnostics; pool episodes before reduction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

METRIC_VERSION = "crazyflie-paper-v1"


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def episode_metrics(trajectories, controls, system, *, dt=0.025, radius=0.12):
    x, u = np.asarray(trajectories, dtype=float), np.asarray(controls, dtype=float)
    if x.ndim != 3 or u.ndim != 3 or x.shape[:2] != u.shape[:2]:
        raise ValueError("Expected matching (episode, time, coordinate) arrays.")
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("Nonfinite trajectories/commands invalidate paper metrics; never drop episodes.")
    n, steps = x.shape[:2]
    agents = int(system["n_agents"])
    positions = x.reshape(n, steps, agents, -1)[..., system["position_indices"]]
    goals = np.asarray(system["xbar"]).reshape(agents, -1)[:, system["position_indices"]]
    inside = np.all(np.linalg.norm(positions - goals, axis=-1) <= radius, axis=-1)
    suffix = np.logical_and.accumulate(inside[:, ::-1], axis=1)[:, ::-1]
    settled = suffix.any(axis=1)
    settling = np.where(settled, suffix.argmax(axis=1), steps) * dt
    violations = np.zeros(n, dtype=np.int64)
    for first in range(agents):
        for second in range(first + 1, agents):
            distances = np.linalg.norm(positions[:, :, first] - positions[:, :, second], axis=-1)
            violations += np.sum(distances < float(system["min_dist"]), axis=1)
    for obstacle in system.get("obstacles", []):
        normalized = (positions - np.asarray(obstacle["center"])) / np.asarray(obstacle["radii"])
        violations += np.sum(np.sum(normalized ** 2, axis=-1) < 1, axis=(1, 2))
    agent_radius = float(system.get("agent_radius", 0))
    for box in system.get("box_obstacles", []):
        extent = np.asarray(box["half_extents"]) + agent_radius + float(box.get("clearance", 0))
        penetration = np.all(np.abs(positions - np.asarray(box["center"])) < extent, axis=-1)
        violations += np.sum(penetration, axis=(1, 2))
    boundary_safe = np.ones(n, dtype=bool)
    if system.get("bounds") is not None:
        bounds = np.asarray(system["bounds"])
        boundary_safe = np.all((positions >= bounds[::2] + agent_radius) &
                               (positions <= bounds[1::2] - agent_radius), axis=(1, 2, 3))
    center = np.asarray(system["control_center"])
    if center.shape != (u.shape[-1],):
        raise ValueError("Missing or incompatible neutral policy commands.")
    return {
        "settled": settled.tolist(),
        "safe_success": (settled & (violations == 0) & boundary_safe).tolist(),
        "settling_time_seconds": settling.tolist(),
        "drone_obstacle_violations": violations.tolist(),
        "command_effort": np.sum((u - center) ** 2, axis=(1, 2)).tolist(),
    }


def rotor_metrics(actuator_controls, system, *, dt=0.025):
    """Per-episode RMS rotor-thrust deviation from hover (mN) and mean rotor-thrust rate (N/s)."""
    a = np.asarray(actuator_controls, dtype=float)
    if a.ndim != 3 or not np.isfinite(a).all():
        raise ValueError("Expected finite (episode, time, rotor) thrusts.")
    collective = np.asarray(system["control_center"])[::int(system["controls_per_entity"])]
    # The mixer splits the collective thrust equally over each drone's four rotors.
    hover = np.repeat(collective / 4, 4)
    if hover.shape != (a.shape[-1],):
        raise ValueError("Missing or incompatible hover rotor thrusts.")
    return {
        "rotor_effort": 1e3 * np.sqrt(np.mean((a - hover) ** 2, axis=(1, 2))),
        "rotor_variation": np.mean(np.abs(np.diff(a, axis=1)), axis=(1, 2)) / dt,
    }


def summarize(episodes):
    lengths = {len(values) for values in episodes.values()}
    if len(lengths) != 1 or not next(iter(lengths)):
        raise ValueError("Cannot summarize empty or inconsistent episode arrays.")
    return {
        "metric_version": METRIC_VERSION,
        "n_episodes": next(iter(lengths)),
        "settled_percent": 100 * float(np.mean(episodes["settled"])),
        "safe_success_percent": 100 * float(np.mean(episodes["safe_success"])),
        "median_settling_time_seconds": float(np.median(episodes["settling_time_seconds"])),
        "mean_drone_obstacle_violations": float(np.mean(episodes["drone_obstacle_violations"])),
        "median_command_effort": float(np.median(episodes["command_effort"])),
    }


def pool_evaluations(eval_dirs):
    records = [json.loads((Path(path) / "paper_metrics.json").read_text()) for path in eval_dirs]
    if not records or any(r["summary"]["metric_version"] != METRIC_VERSION for r in records):
        raise ValueError("Missing evaluations or incompatible metric version.")
    if len({r["checkpoint_sha256"] for r in records}) != 1:
        raise ValueError("Cannot pool different controllers as one controller result.")
    episodes = {key: sum((r["episodes"][key] for r in records), []) for key in records[0]["episodes"]}
    return {"summary": summarize(episodes), "episodes": episodes,
            "checkpoint_sha256": records[0]["checkpoint_sha256"]}
