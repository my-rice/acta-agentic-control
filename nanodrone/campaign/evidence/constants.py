from __future__ import annotations

BASELINE_RUN_ID = "run_000"
BASELINE_LABEL = "Baseline controller"


# ---------------------------------------------------------------------------
# Plot settings and labels
# ---------------------------------------------------------------------------

DEFAULT_PLOT_SETTINGS = {
    "enabled": True,
    "include_goal_distance": True,
    "include_pairwise_distance": True,
    "include_obstacle_clearance": True,
    "include_policy_controls": True,
    "include_control_delta": True,
    "include_fold_diagnostics": True,
}
PLOT_TITLE_BY_NAME = {
    "settling_time": "Settling time",
    "control_effort": "Control effort",
    "control_smoothness": "Control smoothness",
    "safety_clearance": "Safety clearance",
    "obstacle_clearance": "Obstacle clearance",
    "pairwise_distance": "Pairwise distance",
    "trajectory": "XY trajectory",
    "trajectory_3d": "3D trajectory",
    "settling_distance_aggregate": "Aggregate distance to target",
    "settling_time_per_drone": "Settling criterion by drone",
    "settling_time_distribution": "Settling-time distribution",
    "final_position_error": "Final position error",
    "success_rate": "Success rate",
    "robustness": "Robustness summary",
}
METRIC_TITLE_BY_NAME = {
    "success_rate": "Success rate",
    "settling_time": "Settling time",
    "final_position_error": "Final position error",
    "tracking_rmse": "Tracking RMSE",
    "min_inter_drone_clearance": "Minimum inter-drone clearance",
    "min_obstacle_clearance": "Minimum obstacle margin",
    "boundary_clearance": "Boundary clearance",
    "control_effort": "Control effort",
    "control_smoothness": "Control smoothness",
    "actuator_saturation": "Actuator saturation",
    "cost": "Cost",
    "control_rms": "Control RMS",
    "control_delta_rms": "Control-change RMS",
    "final_goal_distance": "Final goal distance",
    "time_to_goal": "Last drone arrival",
    "safety_margin": "Safety margin",
    "seconds_per_rollout": "Seconds per rollout",
    "validation_set_seconds": "Validation-set seconds",
    "rollouts_per_second": "Rollouts per second",
    "seconds_per_rollout_step": "Seconds per rollout step",
}


# ---------------------------------------------------------------------------
# Report metadata
# ---------------------------------------------------------------------------

METRIC_REPORT_METADATA = {
    "benchmark_score": {
        "label": "Benchmark score",
        "direction": "Lower is better",
        "description": "Validation benchmark objective used for run comparison.",
    },
    "mean_cost": {
        "label": "Mean rollout cost",
        "direction": "Lower is better",
        "description": "Average validation rollout cost.",
    },
    "mean_collisions": {
        "label": "Mean collisions",
        "direction": "Lower is better",
        "description": "Average inter-drone collision count per validation rollout.",
    },
    "mean_obstacle_violations": {
        "label": "Mean obstacle violations",
        "direction": "Lower is better",
        "description": "Average configured obstacle violation count per validation rollout.",
    },
    "mean_box_obstacle_violations": {
        "label": "Mean box-obstacle violations",
        "direction": "Lower is better",
        "description": "Average box-obstacle or workspace-box violation count per validation rollout.",
    },
    "negative_min_obstacle_margin": {
        "label": "Worst obstacle penetration",
        "direction": "Lower is better",
        "description": "Positive magnitude of the worst negative ellipsoid obstacle margin (unitless).",
    },
    "negative_min_box_obstacle_margin": {
        "label": "Worst box penetration",
        "direction": "Lower is better",
        "description": "Positive magnitude of the worst negative box-obstacle or workspace-box clearance.",
    },
    "success_rate": {
        "label": "Safe success rate",
        "direction": "Higher is better",
        "description": "Fraction of rollouts that settle while preserving safety clearances.",
    },
    "settling_time": {
        "label": "Settling time",
        "direction": "Lower is better",
        "description": "First time step after which every drone remains within the goal tolerance.",
    },
    "final_position_error": {
        "label": "Final position error",
        "direction": "Lower is better",
        "description": "Distance from each drone to its assigned goal at the last recorded state (start of the final step).",
    },
    "tracking_rmse": {
        "label": "Tracking RMSE",
        "direction": "Lower is better",
        "description": "Root-mean-square distance to assigned goals over the rollout.",
    },
    "min_inter_drone_clearance": {
        "label": "Minimum inter-drone clearance",
        "direction": "Higher is better",
        "description": "Smallest clearance between drones after applying the configured minimum distance.",
    },
    "boundary_clearance": {
        "label": "Boundary clearance",
        "direction": "Higher is better",
        "description": "Smallest distance to the configured workspace boundary; negative means outside bounds.",
    },
    "min_obstacle_clearance": {
        "label": "Obstacle margin",
        "direction": "Higher is better",
        "description": "Smallest obstacle margin: the unitless ellipsoid value sum(((p - c) / r)^2) - 1 for floating hazards, the signed distance in metres for pillars; negative means inside an obstacle.",
    },
    "control_effort": {
        "label": "Control effort",
        "direction": "Lower is better",
        "description": "Total squared deviation of policy commands from the configured neutral command.",
    },
    "control_smoothness": {
        "label": "Control smoothness cost",
        "direction": "Lower is better",
        "description": "Total size of step-to-step policy-command changes.",
    },
    "actuator_saturation": {
        "label": "Actuator saturation",
        "direction": "Lower is better",
        "description": "Fraction of policy or actuator commands close to a command limit.",
    },
    "cost": {
        "label": "Rollout cost",
        "direction": "Lower is better",
        "description": "Archived validation rollout cost distribution.",
    },
    "safety_margin": {
        "label": "Safety margin",
        "direction": "Higher is better",
        "description": "Minimum of the inter-drone clearance, obstacle margin, and boundary clearance; the ellipsoid part of the obstacle margin is unitless.",
    },
    "final_goal_distance": {
        "label": "Final goal distance",
        "direction": "Lower is better",
        "description": "Distance from assigned goals at the last recorded state (start of the final step).",
    },
    "time_to_goal": {
        "label": "Last drone arrival",
        "direction": "Lower is better",
        "description": "Time step at which the last drone first enters the goal tolerance; drones may leave it again.",
    },
    "control_delta_rms": {
        "label": "Control-change RMS",
        "direction": "Lower is better",
        "description": "Root-mean-square size of step-to-step command changes.",
    },
    "seconds_per_rollout": {
        "label": "Seconds per rollout",
        "direction": "Lower is better",
        "description": "Repeated closed-loop MJX validation sweep time divided by validation rollouts.",
    },
    "validation_set_seconds": {
        "label": "Validation-set seconds",
        "direction": "Lower is better",
        "description": "Wall-clock seconds for one full configured validation sweep.",
    },
    "rollouts_per_second": {
        "label": "Rollouts per second",
        "direction": "Higher is better",
        "description": "Validation rollout throughput for the repeated timing sweeps.",
    },
    "seconds_per_rollout_step": {
        "label": "Seconds per rollout step",
        "direction": "Lower is better",
        "description": "Wall-clock seconds normalized by rollouts times rollout horizon.",
    },
}


# ---------------------------------------------------------------------------
# Aggregate metric groups
# ---------------------------------------------------------------------------

AGGREGATE_REPORT_METRICS = (
    "success_rate",
    "safety_margin",
    "min_inter_drone_clearance",
    "min_obstacle_clearance",
    "boundary_clearance",
    "settling_time",
    "final_position_error",
    "tracking_rmse",
    "control_effort",
    "control_smoothness",
    "actuator_saturation",
    "cost",
)
AGGREGATE_QUANTILE_KEYS = ("p05", "p25", "p50", "p75", "p95")
VALIDATION_COMPONENT_METRICS = (
    "mean_collisions",
    "mean_obstacle_violations",
    "mean_box_obstacle_violations",
    "negative_min_obstacle_margin",
    "negative_min_box_obstacle_margin",
)
SUCCESS_CLASSES = ("safe_success", "unsafe_success", "failed")
ROBUSTNESS_ALPHA = 0.10
SATURATION_MARGIN_FRACTION = 0.05
AGGREGATE_SCOPE = "all_configured_validation_folds_and_seeds"
PACKAGE_VERSION = 10


# ---------------------------------------------------------------------------
# Inference timing metrics
# ---------------------------------------------------------------------------

INFERENCE_TIMING_METRICS = (
    "seconds_per_rollout",
    "validation_set_seconds",
    "rollouts_per_second",
    "seconds_per_rollout_step",
)
