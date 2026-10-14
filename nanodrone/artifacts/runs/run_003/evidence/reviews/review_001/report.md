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
| Benchmark score | 614.747 | 749.115 |
| Mean rollout cost | 514.27 | 553.347 |
| Mean collisions | 0 | 0 |
| Mean obstacle violations | 0.0208333 | 0.0541667 |
| Mean box-obstacle violations | 0.420833 | 0.491667 |
| Worst obstacle penetration | 0.23576 | 0.468037 |
| Worst box penetration | 0.0556821 | 0.0611189 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.766667 | 0.683333 | -0.0833333 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0447327 | -0.0680762 | -0.0233435 |
| p25 | 0.000759956 | -0.00411998 | -0.00487994 |
| **median** | 0.0227537 | 0.00814999 | -0.0146037 |
| p75 | 0.0384712 | 0.0152086 | -0.0232626 |
| p95 | 0.0470946 | 0.0224065 | -0.0246881 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0340746 | 0.0367743 | 0.00269964 |
| p25 | 0.0573495 | 0.0531307 | -0.00421879 |
| **median** | 0.0746079 | 0.0749857 | 0.000377777 |
| p75 | 0.0923498 | 0.100603 | 0.00825314 |
| p95 | 0.1284 | 0.144102 | 0.0157022 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0296488 | -0.0305587 | -0.000909931 |
| p25 | 0.00923667 | 0.0122931 | 0.00305643 |
| **median** | 0.0334537 | 0.038533 | 0.00507924 |
| p75 | 0.0542544 | 0.0600804 | 0.00582604 |
| p95 | 0.079802 | 0.084169 | 0.00436701 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0194321 | -0.0521066 | -0.0326745 |
| p25 | 0.0280176 | 0.00277553 | -0.0252421 |
| **median** | 0.0386014 | 0.0114242 | -0.0271773 |
| p75 | 0.0445892 | 0.0165194 | -0.0280698 |
| p95 | 0.050885 | 0.023725 | -0.02716 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 120 | 124 | 4 |
| p25 | 137 | 143 | 6 |
| **median** | 144 | 152 | 8 |
| p75 | 152 | 161 | 9 |
| p95 | 169 | 179.2 | 10.2 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0325946 | 0.0356092 | 0.00301462 |
| p25 | 0.0427544 | 0.0446097 | 0.00185531 |
| **median** | 0.0524637 | 0.0541534 | 0.00168974 |
| p75 | 0.0622949 | 0.0665156 | 0.00422067 |
| p95 | 0.0774524 | 0.0837815 | 0.00632913 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.640484 | 0.65829 | 0.0178062 |
| p25 | 0.646638 | 0.66528 | 0.0186424 |
| **median** | 0.65259 | 0.671688 | 0.019098 |
| p75 | 0.657837 | 0.677213 | 0.0193766 |
| p95 | 0.667342 | 0.684449 | 0.017107 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 60.5653 | 55.3984 | -5.16691 |
| p25 | 60.9975 | 55.8204 | -5.17706 |
| **median** | 61.3376 | 56.1803 | -5.15729 |
| p75 | 61.6172 | 56.4812 | -5.13603 |
| p95 | 62.0213 | 56.9636 | -5.05769 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 71.1927 | 65.983 | -5.20965 |
| p25 | 72.1329 | 66.7216 | -5.41125 |
| **median** | 72.6924 | 67.2322 | -5.46018 |
| p75 | 73.3234 | 67.7299 | -5.59345 |
| p95 | 74.2417 | 68.5113 | -5.73039 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0269097 | 0.017526 | -0.00938368 |
| p25 | 0.0274306 | 0.0180556 | -0.009375 |
| **median** | 0.0277778 | 0.0184028 | -0.009375 |
| p75 | 0.028125 | 0.01875 | -0.009375 |
| p95 | 0.0288194 | 0.0199653 | -0.00885417 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 482.455 | 512.648 | 30.1928 |
| p25 | 495.106 | 523.436 | 28.33 |
| **median** | 507.77 | 539.676 | 31.9052 |
| p75 | 524.203 | 564.893 | 40.6905 |
| p95 | 572.965 | 664.122 | 91.1574 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0233429 | 0.0234652 | 0.000122285 |
| p25 | 0.0238982 | 0.0239038 | 5.59498e-06 |
| **median** | 0.0241543 | 0.0243491 | 0.000194843 |
| p75 | 0.0245356 | 0.0261579 | 0.0016223 |
| p95 | 0.0265445 | 0.0267784 | 0.000233923 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 5.6023 | 5.63165 | 0.0293485 |
| p25 | 5.73557 | 5.73691 | 0.00134279 |
| **median** | 5.79702 | 5.84379 | 0.0467622 |
| p75 | 5.88855 | 6.2779 | 0.389352 |
| p95 | 6.37068 | 6.42682 | 0.0561415 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 37.7086 | 37.3445 | -0.364162 |
| p25 | 40.7586 | 38.2294 | -2.52918 |
| **median** | 41.4006 | 41.08 | -0.320556 |
| p75 | 41.8446 | 41.8344 | -0.0102468 |
| p95 | 42.8395 | 42.6163 | -0.223195 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 6.48415e-05 | 6.51811e-05 | 3.39682e-07 |
| p25 | 6.63839e-05 | 6.63995e-05 | 1.55416e-08 |
| **median** | 6.70952e-05 | 6.76364e-05 | 5.41229e-07 |
| p75 | 6.81545e-05 | 7.26609e-05 | 4.50639e-06 |
| p95 | 7.37347e-05 | 7.43845e-05 | 6.49786e-07 |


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
Rollout index: 54
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0160992 | 0.0184271 |
| Boundary clearance | 0.0289622 | 0.0184271 |
| Final goal distance | 0.0562752 | 0.0572788 |
| Time to goal | 148 | 161 |
| Control-change RMS | 0.053104 | 0.0494434 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 003 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 003 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 202
Rollout index: 67
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.543904 | -0.609933 |
| Boundary clearance | 0.0206997 | 0.0187901 |
| Final goal distance | 0.0401231 | 0.0459242 |
| Time to goal | 149 | 148 |
| Control-change RMS | 0.0537901 | 0.0487077 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 003 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 003 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 35
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.074053 | -0.0304089 |
| Boundary clearance | -0.074053 | -0.0304089 |
| Final goal distance | 0.0680323 | 0.0660047 |
| Time to goal | 165 | 163 |
| Control-change RMS | 0.0549005 | 0.0497329 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 203
Rollout index: 71
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0283299 | -0.521535 |
| Boundary clearance | 0.0418516 | 0.012262 |
| Final goal distance | 0.0731769 | 0.0473646 |
| Time to goal | 163 | 153 |
| Control-change RMS | 0.0544903 | 0.0499318 |

Plots:
- [trajectory_3d](../../plots/fold_1/incumbent_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/incumbent_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/incumbent_advantage/settling_distance_aggregate.png)

Videos:
- [Run 003 | Fold 1 | Incumbent advantage | Incumbent](../../videos/fold_1/incumbent_advantage/Incumbent.mp4)
- [Run 003 | Fold 1 | Incumbent advantage | Candidate](../../videos/fold_1/incumbent_advantage/Candidate.mp4)

### Safety Or Feedback Focus

Category: safety_or_feedback_focus
Fold: fold_1
Validation seed: 202
Rollout index: 58
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0161589 | -0.409663 |
| Boundary clearance | 0.0480293 | 0.016088 |
| Final goal distance | 0.0359146 | 0.0442437 |
| Time to goal | 159 | 159 |
| Control-change RMS | 0.0539088 | 0.0502896 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
