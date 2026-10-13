# Baseline Controller Review

Goal version: 1
Guardrail status: pass
Timed-out folds: fold_1
Validation summary: artifacts/runs/run_000/seed_validation_summary.json

## Summary

Review the aggregate behavior first, then use the focused examples as concrete visual checks.

## Metric Legend

| Metric | Direction | Meaning |
| --- | --- | --- |
| Benchmark score | Lower is better | Validation benchmark objective used for run comparison. |
| Mean rollout cost | Lower is better | Average validation rollout cost. |
| Mean collisions | Lower is better | Average inter-drone collision count per validation rollout. |
| Mean obstacle violations | Lower is better | Average configured obstacle violation count per validation rollout. |
| Mean box-obstacle violations | Lower is better | Average box-obstacle or workspace-box violation count per validation rollout. |
| Worst obstacle penetration | Lower is better | Positive magnitude of the worst negative obstacle clearance. |
| Worst box penetration | Lower is better | Positive magnitude of the worst negative box-obstacle or workspace-box clearance. |
| Safe success rate | Higher is better | Fraction of rollouts that settle while preserving safety clearances. |
| Safety margin | Higher is better | Minimum clearance across inter-drone spacing, obstacles, and workspace boundaries. |
| Minimum inter-drone clearance | Higher is better | Smallest clearance between drones after applying the configured minimum distance. |
| Obstacle clearance | Higher is better | Smallest distance to configured obstacles; negative means obstacle overlap. |
| Boundary clearance | Higher is better | Smallest distance to the configured workspace boundary; negative means outside bounds. |
| Settling time | Lower is better | First time step after which every drone remains within the goal tolerance. |
| Final position error | Lower is better | Distance from each drone to its assigned goal at the end of the rollout. |
| Tracking RMSE | Lower is better | Root-mean-square distance to assigned goals over the rollout. |
| Control effort | Lower is better | Total squared deviation of policy commands from the configured neutral command. |
| Control smoothness cost | Lower is better | Total size of step-to-step policy-command changes. |
| Actuator saturation | Lower is better | Fraction of policy or actuator commands close to a command limit. |
| Rollout cost | Lower is better | Archived validation rollout cost distribution. |
| Seconds per rollout | Lower is better | Repeated closed-loop MJX validation sweep time divided by validation rollouts. |
| Validation-set seconds | Lower is better | Wall-clock seconds for one full configured validation sweep. |
| Rollouts per second | Higher is better | Validation rollout throughput for the repeated timing sweeps. |
| Seconds per rollout step | Lower is better | Wall-clock seconds normalized by rollouts times rollout horizon. |
| Final goal distance | Lower is better | Distance from assigned goals at the final time step. |
| Time to goal | Lower is better | First time step where all drones reach the goal tolerance. |
| Control-change RMS | Lower is better | Root-mean-square size of step-to-step command changes. |

## Validation Diagnostics

| Diagnostic | Baseline controller |
| --- | ---: |
| Benchmark score | 27957.9 |
| Mean rollout cost | 841.836 |
| Mean collisions | 0.220833 |
| Mean obstacle violations | 0.45 |
| Mean box-obstacle violations | 5.0375 |
| Worst obstacle penetration | 0.308224 |
| Worst box penetration | 0.161245 |

## Aggregate Behavior

| Metric | p05 | p25 | **median** | p75 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Safe success rate | NA | NA | 0.025 | NA | NA |
| Safety margin | -0.195949 | -0.11361 | -0.0566 | -0.0255316 | 0.00345462 |
| Minimum inter-drone clearance | -0.0128676 | 0.004831 | 0.0319309 | 0.0832432 | 0.183885 |
| Obstacle clearance | -0.148562 | -0.071251 | -0.0284019 | 0.00672535 | 0.057326 |
| Boundary clearance | -0.16797 | -0.0763098 | -0.0241328 | 0.00941931 | 0.0413431 |
| Settling time | 341.95 | 360 | 360 | 360 | 360 |
| Final position error | 0.0871118 | 0.122609 | 0.152857 | 0.182379 | 0.23947 |
| Tracking RMSE | 0.753677 | 0.76721 | 0.776375 | 0.786384 | 0.803335 |
| Control effort | 39.2072 | 39.5993 | 39.8862 | 40.2321 | 40.6615 |
| Control smoothness cost | 46.7597 | 47.2638 | 47.7139 | 48.0694 | 48.7539 |
| Actuator saturation | 0.00520833 | 0.00538194 | 0.00555556 | 0.00555556 | 0.00572917 |
| Rollout cost | 708.325 | 765.827 | 825.129 | 908.767 | 1007.35 |

## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

| Metric | p05 | p25 | **median** | p75 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seconds per rollout | 0.0234216 | 0.0249545 | 0.0252889 | 0.0268316 | 0.0277253 |
| Validation-set seconds | 5.62117 | 5.98907 | 6.06934 | 6.43959 | 6.65406 |
| Rollouts per second | 36.0691 | 37.276 | 39.5441 | 40.0732 | 42.6963 |
| Seconds per rollout step | 6.50599e-05 | 6.9318e-05 | 7.0247e-05 | 7.45323e-05 | 7.70146e-05 |

Aggregate plots:
- [settling_time_distribution](../../plots/aggregate/settling_time_distribution.png)
- [final_position_error](../../plots/aggregate/final_position_error.png)
- [min_inter_drone_clearance](../../plots/aggregate/min_inter_drone_clearance.png)
- [min_obstacle_clearance](../../plots/aggregate/min_obstacle_clearance.png)
- [boundary_clearance](../../plots/aggregate/boundary_clearance.png)
- [control_effort](../../plots/aggregate/control_effort.png)
- [control_smoothness](../../plots/aggregate/control_smoothness.png)
- [success_rate](../../plots/aggregate/success_rate.png)
- [robustness](../../plots/aggregate/robustness.png)

Learning curves:
- [learning_curves](../../plots/aggregate/learning_curves.png)

## Focused Examples

### Representative

Category: representative
Fold: fold_1
Validation seed: 202
Rollout index: 10
Video status: complete

| Metric | Baseline controller |
| --- | ---: |
| Safety margin | -0.0480031 |
| Boundary clearance | -0.0480031 |
| Final goal distance | 0.1747 |
| Time to goal | 259 |
| Control-change RMS | 0.0412746 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 000 | Fold 1 | Baseline review - Representative | Baseline controller](../../videos/fold_1/representative/Baseline.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 202
Rollout index: 22
Video status: complete

| Metric | Baseline controller |
| --- | ---: |
| Safety margin | -0.569375 |
| Boundary clearance | -0.129215 |
| Final goal distance | 0.121888 |
| Time to goal | 307 |
| Control-change RMS | 0.0416331 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 000 | Fold 1 | Baseline review - Hard case | Baseline controller](../../videos/fold_1/hard_case/Baseline.mp4)

### Best Case

Category: best_case
Fold: fold_1
Validation seed: 202
Rollout index: 69
Video status: skipped

| Metric | Baseline controller |
| --- | ---: |
| Safety margin | 0.00680015 |
| Boundary clearance | 0.0356299 |
| Final goal distance | 0.0582195 |
| Time to goal | 258 |
| Control-change RMS | 0.0404642 |

Plots:
- [trajectory_3d](../../plots/fold_1/best_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/best_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/best_case/settling_distance_aggregate.png)

### Worst Safety

Category: worst_safety
Fold: fold_1
Validation seed: 201
Rollout index: 14
Video status: complete

| Metric | Baseline controller |
| --- | ---: |
| Safety margin | -0.406629 |
| Boundary clearance | -0.406629 |
| Final goal distance | 0.17795 |
| Time to goal | 294 |
| Control-change RMS | 0.0411342 |

Plots:
- [trajectory_3d](../../plots/fold_1/worst_safety/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/worst_safety/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/worst_safety/settling_distance_aggregate.png)

Videos:
- [Run 000 | Fold 1 | Baseline review - Worst safety | Baseline controller](../../videos/fold_1/worst_safety/Baseline.mp4)

### Worst Goal Distance

Category: worst_goal_distance
Fold: fold_1
Validation seed: 203
Rollout index: 24
Video status: skipped

| Metric | Baseline controller |
| --- | ---: |
| Safety margin | -0.0410501 |
| Boundary clearance | -0.00955362 |
| Final goal distance | 0.286537 |
| Time to goal | 334 |
| Control-change RMS | 0.0405408 |

Plots:
- [trajectory_3d](../../plots/fold_1/worst_goal_distance/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/worst_goal_distance/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/worst_goal_distance/settling_distance_aggregate.png)


## Feedback Question

Review the baseline controller evidence and describe undesirable visible behavior, desirable visible behavior, important trade-offs, missing evidence, and initial behavior priorities.
