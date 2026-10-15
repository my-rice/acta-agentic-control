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
| Benchmark score | 614.747 | 716.949 |
| Mean rollout cost | 514.27 | 647.371 |
| Mean collisions | 0 | 0 |
| Mean obstacle violations | 0.0208333 | 0.1125 |
| Mean box-obstacle violations | 0.420833 | 0.425 |
| Worst obstacle penetration | 0.23576 | 0.345951 |
| Worst box penetration | 0.0556821 | 0.0576797 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.766667 | 0.820833 | 0.0541667 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0447327 | -0.0360296 | 0.00870305 |
| p25 | 0.000759956 | 0.00792426 | 0.0071643 |
| **median** | 0.0227537 | 0.0277061 | 0.00495241 |
| p75 | 0.0384712 | 0.0352131 | -0.00325816 |
| p95 | 0.0470946 | 0.041554 | -0.00554053 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0340746 | 0.0369952 | 0.00292061 |
| p25 | 0.0573495 | 0.0566153 | -0.000734171 |
| **median** | 0.0746079 | 0.0708563 | -0.00375157 |
| p75 | 0.0923498 | 0.0881315 | -0.00421826 |
| p95 | 0.1284 | 0.109729 | -0.0186711 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0296488 | -0.0360296 | -0.00638084 |
| p25 | 0.00923667 | 0.010911 | 0.00167432 |
| **median** | 0.0334537 | 0.0383036 | 0.00484982 |
| p75 | 0.0542544 | 0.0579512 | 0.00369688 |
| p95 | 0.079802 | 0.090617 | 0.010815 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0194321 | 0.0134512 | 0.0328833 |
| p25 | 0.0280176 | 0.0299087 | 0.00189102 |
| **median** | 0.0386014 | 0.0353385 | -0.00326297 |
| p75 | 0.0445892 | 0.0394509 | -0.0051383 |
| p95 | 0.050885 | 0.0450831 | -0.00580193 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 120 | 122 | 2 |
| p25 | 137 | 131 | -6 |
| **median** | 144 | 139 | -5 |
| p75 | 152 | 148 | -4 |
| p95 | 169 | 175.3 | 6.3 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0325946 | 0.0331384 | 0.000543791 |
| p25 | 0.0427544 | 0.0467799 | 0.00402557 |
| **median** | 0.0524637 | 0.0581366 | 0.00567285 |
| p75 | 0.0622949 | 0.0677467 | 0.00545182 |
| p95 | 0.0774524 | 0.0893036 | 0.0118512 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.640484 | 0.663207 | 0.0227231 |
| p25 | 0.646638 | 0.670619 | 0.0239818 |
| **median** | 0.65259 | 0.676266 | 0.0236761 |
| p75 | 0.657837 | 0.681995 | 0.0241579 |
| p95 | 0.667342 | 0.691333 | 0.0239907 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 60.5653 | 42.8091 | -17.7562 |
| p25 | 60.9975 | 43.3817 | -17.6159 |
| **median** | 61.3376 | 43.7276 | -17.61 |
| p75 | 61.6172 | 44.0679 | -17.5493 |
| p95 | 62.0213 | 44.4756 | -17.5458 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 71.1927 | 72.185 | 0.992279 |
| p25 | 72.1329 | 73.0793 | 0.94646 |
| **median** | 72.6924 | 73.4788 | 0.786443 |
| p75 | 73.3234 | 74.036 | 0.712592 |
| p95 | 74.2417 | 74.816 | 0.574351 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0269097 | 0.0151042 | -0.0118056 |
| p25 | 0.0274306 | 0.0159722 | -0.0114583 |
| **median** | 0.0277778 | 0.0170139 | -0.0107639 |
| p75 | 0.028125 | 0.0182292 | -0.00989583 |
| p95 | 0.0288194 | 0.0199653 | -0.00885417 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 482.455 | 608.74 | 126.285 |
| p25 | 495.106 | 625.585 | 130.479 |
| **median** | 507.77 | 638.867 | 131.097 |
| p75 | 524.203 | 659.701 | 135.498 |
| p95 | 572.965 | 719.459 | 146.494 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0303077 | 0.0305112 | 0.000203457 |
| p25 | 0.0306955 | 0.0306121 | -8.33245e-05 |
| **median** | 0.0308196 | 0.0309593 | 0.000139684 |
| p75 | 0.0309647 | 0.0313032 | 0.000338477 |
| p95 | 0.0314904 | 0.0317643 | 0.000273927 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 7.27386 | 7.32269 | 0.0488296 |
| p25 | 7.36691 | 7.34691 | -0.0199979 |
| **median** | 7.3967 | 7.43022 | 0.0335241 |
| p75 | 7.43154 | 7.51277 | 0.0812344 |
| p95 | 7.55769 | 7.62343 | 0.0657425 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 31.7569 | 31.4832 | -0.273692 |
| p25 | 32.2948 | 31.9458 | -0.348996 |
| **median** | 32.4469 | 32.3006 | -0.146288 |
| p75 | 32.5782 | 32.6669 | 0.0886557 |
| p95 | 32.9965 | 32.7749 | -0.22163 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 8.41882e-05 | 8.47533e-05 | 5.65157e-07 |
| p25 | 8.52652e-05 | 8.50337e-05 | -2.31457e-07 |
| **median** | 8.56099e-05 | 8.59979e-05 | 3.88011e-07 |
| p75 | 8.60132e-05 | 8.69534e-05 | 9.40213e-07 |
| p95 | 8.74732e-05 | 8.82341e-05 | 7.60908e-07 |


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

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0396725 | 0.0308951 |
| Boundary clearance | 0.0396725 | 0.0308951 |
| Final goal distance | 0.0469451 | 0.0609824 |
| Time to goal | 152 | 133 |
| Control-change RMS | 0.0538407 | 0.0536372 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 006 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 006 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 202
Rollout index: 67
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.543904 | -0.4485 |
| Boundary clearance | 0.0206997 | 0.0371618 |
| Final goal distance | 0.0401231 | 0.0507671 |
| Time to goal | 149 | 135 |
| Control-change RMS | 0.0537901 | 0.0526493 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 006 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 006 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 203
Rollout index: 65
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.11374 | -0.00368412 |
| Boundary clearance | -0.11374 | 0.0287676 |
| Final goal distance | 0.0381479 | 0.0498046 |
| Time to goal | 159 | 125 |
| Control-change RMS | 0.0547142 | 0.0544433 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 58
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0161589 | -0.527397 |
| Boundary clearance | 0.0480293 | 0.0418049 |
| Final goal distance | 0.0359146 | 0.0610977 |
| Time to goal | 159 | 155 |
| Control-change RMS | 0.0539088 | 0.0536916 |

Plots:
- [trajectory_3d](../../plots/fold_1/incumbent_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/incumbent_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/incumbent_advantage/settling_distance_aggregate.png)

Videos:
- [Run 006 | Fold 1 | Incumbent advantage | Incumbent](../../videos/fold_1/incumbent_advantage/Incumbent.mp4)
- [Run 006 | Fold 1 | Incumbent advantage | Candidate](../../videos/fold_1/incumbent_advantage/Candidate.mp4)

### Safety Or Feedback Focus

Category: safety_or_feedback_focus
Fold: fold_1
Validation seed: 202
Rollout index: 25
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0433443 | -0.494671 |
| Boundary clearance | 0.0444827 | 0.0373398 |
| Final goal distance | 0.0502545 | 0.0556954 |
| Time to goal | 160 | 153 |
| Control-change RMS | 0.0533485 | 0.0533766 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
