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
| Benchmark score | 1127.95 | 2008.06 |
| Mean rollout cost | 623.601 | 629.988 |
| Mean collisions | 0.00833333 | 0.0166667 |
| Mean obstacle violations | 0.025 | 0.0208333 |
| Mean box-obstacle violations | 0.104167 | 0.1625 |
| Worst obstacle penetration | 0.226957 | 0.188869 |
| Worst box penetration | 0.0404397 | 0.0479794 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.95 | 0.891667 | -0.0583333 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.000171363 | -0.0127764 | -0.0129478 |
| p25 | 0.0244924 | 0.0204244 | -0.00406803 |
| **median** | 0.0387177 | 0.0353844 | -0.0033333 |
| p75 | 0.051347 | 0.0495001 | -0.0018469 |
| p95 | 0.0655833 | 0.0603442 | -0.00523916 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0292034 | 0.0301422 | 0.000938837 |
| p25 | 0.0524541 | 0.0677881 | 0.015334 |
| **median** | 0.0659584 | 0.0831063 | 0.0171478 |
| p75 | 0.0796267 | 0.0950804 | 0.0154537 |
| p95 | 0.10141 | 0.111218 | 0.00980765 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.00211576 | -0.00394977 | -0.00606553 |
| p25 | 0.0329948 | 0.025062 | -0.00793277 |
| **median** | 0.052066 | 0.0464027 | -0.00566336 |
| p75 | 0.0680635 | 0.0652126 | -0.00285094 |
| p95 | 0.0915553 | 0.0945519 | 0.00299659 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0228698 | 0.0113523 | -0.0115175 |
| p25 | 0.0407102 | 0.0381381 | -0.00257213 |
| **median** | 0.0536407 | 0.0500976 | -0.00354315 |
| p75 | 0.0658201 | 0.0577943 | -0.00802586 |
| p95 | 0.0726556 | 0.0649739 | -0.00768165 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 120 | 115.9 | -4.1 |
| p25 | 130 | 125 | -5 |
| **median** | 136 | 134 | -2 |
| p75 | 145.25 | 145 | -0.25 |
| p95 | 165 | 166.05 | 1.05 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0323991 | 0.0362492 | 0.00385009 |
| p25 | 0.0478077 | 0.0468516 | -0.000956061 |
| **median** | 0.0580381 | 0.0570299 | -0.00100821 |
| p75 | 0.0683619 | 0.0710494 | 0.00268746 |
| p95 | 0.0892897 | 0.0835688 | -0.00572084 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.652371 | 0.65479 | 0.00241962 |
| p25 | 0.660302 | 0.662471 | 0.00216898 |
| **median** | 0.664834 | 0.667303 | 0.00246901 |
| p75 | 0.669974 | 0.672683 | 0.00270858 |
| p95 | 0.677934 | 0.681805 | 0.00387099 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 46.212 | 43.4372 | -2.77483 |
| p25 | 46.7688 | 44.0629 | -2.70591 |
| **median** | 47.302 | 44.443 | -2.85904 |
| p75 | 47.6497 | 44.8997 | -2.74997 |
| p95 | 48.2421 | 45.5261 | -2.71604 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 64.7658 | 60.1911 | -4.57465 |
| p25 | 65.603 | 60.9127 | -4.69031 |
| **median** | 66.3515 | 61.3535 | -4.99796 |
| p75 | 67.068 | 61.9103 | -5.15763 |
| p95 | 68.137 | 62.6044 | -5.53258 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0194444 | 0.0194444 | 0 |
| p25 | 0.0206163 | 0.0206163 | 0 |
| **median** | 0.0215278 | 0.0215278 | 0 |
| p75 | 0.0223958 | 0.0222222 | -0.000173611 |
| p95 | 0.0241319 | 0.0237934 | -0.000338542 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 594.172 | 601.489 | 7.317 |
| p25 | 607.906 | 615.023 | 7.11732 |
| **median** | 617.919 | 624.573 | 6.65378 |
| p75 | 634.097 | 638.161 | 4.06404 |
| p95 | 666.954 | 675.187 | 8.23256 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0224771 | 0.0225693 | 9.22213e-05 |
| p25 | 0.0234042 | 0.0230545 | -0.000349756 |
| **median** | 0.0239384 | 0.024019 | 8.06061e-05 |
| p75 | 0.0244455 | 0.0249349 | 0.0004894 |
| p95 | 0.0258049 | 0.0255524 | -0.000252476 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 5.3945 | 5.41663 | 0.0221331 |
| p25 | 5.61701 | 5.53307 | -0.0839415 |
| **median** | 5.74521 | 5.76456 | 0.0193455 |
| p75 | 5.86691 | 5.98437 | 0.117456 |
| p95 | 6.19318 | 6.13258 | -0.0605942 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 38.7526 | 39.1354 | 0.382737 |
| p25 | 40.9081 | 40.1045 | -0.803564 |
| **median** | 41.7742 | 41.6379 | -0.136272 |
| p75 | 42.7283 | 43.3756 | 0.647267 |
| p95 | 44.5315 | 44.3128 | -0.218742 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 6.24363e-05 | 6.26925e-05 | 2.5617e-07 |
| p25 | 6.50117e-05 | 6.40402e-05 | -9.71545e-07 |
| **median** | 6.64955e-05 | 6.67194e-05 | 2.23906e-07 |
| p75 | 6.79041e-05 | 6.92635e-05 | 1.35944e-06 |
| p95 | 7.16803e-05 | 7.0979e-05 | -7.01322e-07 |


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
Rollout index: 22
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0226282 | 0.0274666 |
| Boundary clearance | 0.0702479 | 0.0652244 |
| Final goal distance | 0.090981 | 0.0754248 |
| Time to goal | 140 | 139 |
| Control-change RMS | 0.0480656 | 0.0494956 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 009 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 009 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 202
Rollout index: 1
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.68087 | 0.0360669 |
| Boundary clearance | 0.0725251 | 0.0619679 |
| Final goal distance | 0.0800957 | 0.0489999 |
| Time to goal | 152 | 145 |
| Control-change RMS | 0.0478456 | 0.049103 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 009 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 009 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 201
Rollout index: 59
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0468117 | -0.0209935 |
| Boundary clearance | 0.0510971 | 0.0637512 |
| Final goal distance | 0.0672605 | 0.0783808 |
| Time to goal | 157 | 167 |
| Control-change RMS | 0.0480246 | 0.0492523 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

Videos:
- [Run 009 | Fold 1 | Candidate advantage | Incumbent](../../videos/fold_1/candidate_advantage/Incumbent.mp4)
- [Run 009 | Fold 1 | Candidate advantage | Candidate](../../videos/fold_1/candidate_advantage/Candidate.mp4)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 201
Rollout index: 50
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0257322 | -0.566608 |
| Boundary clearance | 0.0474356 | 0.0370243 |
| Final goal distance | 0.0673047 | 0.0265159 |
| Time to goal | 152 | 161 |
| Control-change RMS | 0.0491367 | 0.0506726 |

Plots:
- [trajectory_3d](../../plots/fold_1/incumbent_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/incumbent_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/incumbent_advantage/settling_distance_aggregate.png)

### Safety Or Feedback Focus

Category: safety_or_feedback_focus
Fold: fold_1
Validation seed: 202
Rollout index: 27
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0412766 | -0.0681794 |
| Boundary clearance | 0.0199281 | 0.0244498 |
| Final goal distance | 0.0728342 | 0.0434631 |
| Time to goal | 152 | 151 |
| Control-change RMS | 0.0490401 | 0.0499215 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
