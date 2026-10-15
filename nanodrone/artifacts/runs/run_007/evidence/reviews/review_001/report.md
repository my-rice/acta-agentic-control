# Paired Controller Review

Goal version: 1
Pairing status: pass
Guardrail status: pass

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

| Diagnostic | Incumbent | Candidate |
| --- | ---: | ---: |
| Benchmark score | 716.949 | 1127.95 |
| Mean rollout cost | 647.371 | 623.601 |
| Mean collisions | 0 | 0.00833333 |
| Mean obstacle violations | 0.1125 | 0.025 |
| Mean box-obstacle violations | 0.425 | 0.104167 |
| Worst obstacle penetration | 0.345951 | 0.226957 |
| Worst box penetration | 0.0576797 | 0.0404397 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.820833 | 0.95 | 0.129167 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0360296 | 0.000171363 | 0.036201 |
| p25 | 0.00792426 | 0.0244924 | 0.0165682 |
| **median** | 0.0277061 | 0.0387177 | 0.0110116 |
| p75 | 0.0352131 | 0.051347 | 0.016134 |
| p95 | 0.041554 | 0.0655833 | 0.0240293 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0369952 | 0.0292034 | -0.00779182 |
| p25 | 0.0566153 | 0.0524541 | -0.00416126 |
| **median** | 0.0708563 | 0.0659584 | -0.0048979 |
| p75 | 0.0881315 | 0.0796267 | -0.00850486 |
| p95 | 0.109729 | 0.10141 | -0.00831873 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0360296 | 0.00211576 | 0.0381454 |
| p25 | 0.010911 | 0.0329948 | 0.0220838 |
| **median** | 0.0383036 | 0.052066 | 0.0137625 |
| p75 | 0.0579512 | 0.0680635 | 0.0101123 |
| p95 | 0.090617 | 0.0915553 | 0.000938365 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0134512 | 0.0228698 | 0.00941858 |
| p25 | 0.0299087 | 0.0407102 | 0.0108016 |
| **median** | 0.0353385 | 0.0536407 | 0.0183023 |
| p75 | 0.0394509 | 0.0658201 | 0.0263692 |
| p95 | 0.0450831 | 0.0726556 | 0.0275725 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 122 | 120 | -2 |
| p25 | 131 | 130 | -1 |
| **median** | 139 | 136 | -3 |
| p75 | 148 | 145.25 | -2.75 |
| p95 | 175.3 | 165 | -10.3 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0331384 | 0.0323991 | -0.000739352 |
| p25 | 0.0467799 | 0.0478077 | 0.00102775 |
| **median** | 0.0581366 | 0.0580381 | -9.84763e-05 |
| p75 | 0.0677467 | 0.0683619 | 0.000615238 |
| p95 | 0.0893036 | 0.0892897 | -1.39596e-05 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.663207 | 0.652371 | -0.0108358 |
| p25 | 0.670619 | 0.660302 | -0.0103178 |
| **median** | 0.676266 | 0.664834 | -0.011432 |
| p75 | 0.681995 | 0.669974 | -0.0120208 |
| p95 | 0.691333 | 0.677934 | -0.0133992 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 42.8091 | 46.212 | 3.40286 |
| p25 | 43.3817 | 46.7688 | 3.38718 |
| **median** | 43.7276 | 47.302 | 3.57445 |
| p75 | 44.0679 | 47.6497 | 3.58181 |
| p95 | 44.4756 | 48.2421 | 3.76655 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 72.185 | 64.7658 | -7.41919 |
| p25 | 73.0793 | 65.603 | -7.47637 |
| **median** | 73.4788 | 66.3515 | -7.12733 |
| p75 | 74.036 | 67.068 | -6.968 |
| p95 | 74.816 | 68.137 | -6.67902 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0151042 | 0.0194444 | 0.00434028 |
| p25 | 0.0159722 | 0.0206163 | 0.0046441 |
| **median** | 0.0170139 | 0.0215278 | 0.00451389 |
| p75 | 0.0182292 | 0.0223958 | 0.00416667 |
| p95 | 0.0199653 | 0.0241319 | 0.00416667 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 608.74 | 594.172 | -14.5685 |
| p25 | 625.585 | 607.906 | -17.6793 |
| **median** | 638.867 | 617.919 | -20.9486 |
| p75 | 659.701 | 634.097 | -25.6041 |
| p95 | 719.459 | 666.954 | -52.5047 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0241722 | 0.0227716 | -0.00140057 |
| p25 | 0.0251444 | 0.0236688 | -0.00147563 |
| **median** | 0.0260733 | 0.024317 | -0.00175627 |
| p75 | 0.0272426 | 0.0245512 | -0.00269134 |
| p95 | 0.0279622 | 0.0255401 | -0.00242206 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 5.80133 | 5.4652 | -0.336137 |
| p25 | 6.03466 | 5.68051 | -0.354151 |
| **median** | 6.25759 | 5.83609 | -0.421504 |
| p75 | 6.53822 | 5.8923 | -0.645922 |
| p95 | 6.71093 | 6.12963 | -0.581295 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 35.7627 | 39.182 | 3.41933 |
| p25 | 36.7186 | 40.7311 | 4.01256 |
| **median** | 38.3539 | 41.1259 | 2.77198 |
| p75 | 39.7752 | 42.2509 | 2.47573 |
| p95 | 41.3762 | 43.9242 | 2.54796 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 6.7145e-05 | 6.32546e-05 | -3.89047e-06 |
| p25 | 6.98456e-05 | 6.57466e-05 | -4.09897e-06 |
| **median** | 7.24259e-05 | 6.75474e-05 | -4.87852e-06 |
| p75 | 7.56738e-05 | 6.81979e-05 | -7.47595e-06 |
| p95 | 7.76728e-05 | 7.09448e-05 | -6.72795e-06 |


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
Validation seed: 203
Rollout index: 51
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0317119 | 0.0461055 |
| Boundary clearance | 0.0317119 | 0.0461055 |
| Final goal distance | 0.0790262 | 0.0631204 |
| Time to goal | 144 | 133 |
| Control-change RMS | 0.0537557 | 0.0488393 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 007 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 007 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 202
Rollout index: 1
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.00402216 | -0.68087 |
| Boundary clearance | 0.0346227 | 0.0725251 |
| Final goal distance | 0.0405133 | 0.0800957 |
| Time to goal | 136 | 152 |
| Control-change RMS | 0.0526977 | 0.0478456 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 007 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 007 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 58
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.527397 | 0.0128783 |
| Boundary clearance | 0.0418049 | 0.0529106 |
| Final goal distance | 0.0610977 | 0.0513899 |
| Time to goal | 155 | 148 |
| Control-change RMS | 0.0536916 | 0.0472277 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

Videos:
- [Run 007 | Fold 1 | Candidate advantage | Incumbent](../../videos/fold_1/candidate_advantage/Incumbent.mp4)
- [Run 007 | Fold 1 | Candidate advantage | Candidate](../../videos/fold_1/candidate_advantage/Candidate.mp4)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 201
Rollout index: 59
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.023805 | -0.0468117 |
| Boundary clearance | 0.0384217 | 0.0510971 |
| Final goal distance | 0.0636678 | 0.0672605 |
| Time to goal | 148 | 157 |
| Control-change RMS | 0.0530953 | 0.0480246 |

Plots:
- [trajectory_3d](../../plots/fold_1/incumbent_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/incumbent_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/incumbent_advantage/settling_distance_aggregate.png)

### Safety Or Feedback Focus

Category: safety_or_feedback_focus
Fold: fold_1
Validation seed: 202
Rollout index: 25
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.494671 | 0.0591551 |
| Boundary clearance | 0.0373398 | 0.0591551 |
| Final goal distance | 0.0556954 | 0.0699473 |
| Time to goal | 153 | 141 |
| Control-change RMS | 0.0533766 | 0.0474054 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
