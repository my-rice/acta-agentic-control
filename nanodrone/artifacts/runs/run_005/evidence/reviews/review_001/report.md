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
| Benchmark score | 614.747 | 924.279 |
| Mean rollout cost | 514.27 | 535.424 |
| Mean collisions | 0 | 0 |
| Mean obstacle violations | 0.0208333 | 0.1125 |
| Mean box-obstacle violations | 0.420833 | 0.5875 |
| Worst obstacle penetration | 0.23576 | 0.650686 |
| Worst box penetration | 0.0556821 | 0.0508991 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.766667 | 0.6125 | -0.154167 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0447327 | -0.122857 | -0.0781241 |
| p25 | 0.000759956 | -0.014635 | -0.015395 |
| **median** | 0.0227537 | 0.0133696 | -0.00938408 |
| p75 | 0.0384712 | 0.0303202 | -0.008151 |
| p95 | 0.0470946 | 0.0463073 | -0.000787284 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0340746 | 0.0466678 | 0.0125932 |
| p25 | 0.0573495 | 0.071478 | 0.0141285 |
| **median** | 0.0746079 | 0.0858722 | 0.0112643 |
| p75 | 0.0923498 | 0.100391 | 0.00804122 |
| p95 | 0.1284 | 0.130236 | 0.00183556 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0296488 | -0.0435083 | -0.0138596 |
| p25 | 0.00923667 | 0.00107899 | -0.00815768 |
| **median** | 0.0334537 | 0.026455 | -0.00699878 |
| p75 | 0.0542544 | 0.0436628 | -0.0105916 |
| p95 | 0.079802 | 0.0725196 | -0.00728232 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0194321 | -0.0736433 | -0.0542112 |
| p25 | 0.0280176 | 0.00445137 | -0.0235663 |
| **median** | 0.0386014 | 0.0302908 | -0.00831062 |
| p75 | 0.0445892 | 0.0441808 | -0.000408415 |
| p95 | 0.050885 | 0.0518471 | 0.000962122 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 120 | 130.95 | 10.95 |
| p25 | 137 | 148 | 11 |
| **median** | 144 | 162.5 | 18.5 |
| p75 | 152 | 252.25 | 100.25 |
| p95 | 169 | 338.2 | 169.2 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0325946 | 0.0435872 | 0.0109925 |
| p25 | 0.0427544 | 0.0588719 | 0.0161176 |
| **median** | 0.0524637 | 0.0727597 | 0.020296 |
| p75 | 0.0622949 | 0.0844149 | 0.02212 |
| p95 | 0.0774524 | 0.110689 | 0.0332365 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.640484 | 0.639578 | -0.000906001 |
| p25 | 0.646638 | 0.646369 | -0.000268991 |
| **median** | 0.65259 | 0.651828 | -0.000762742 |
| p75 | 0.657837 | 0.658012 | 0.000175098 |
| p95 | 0.667342 | 0.668493 | 0.00115067 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 60.5653 | 68.3633 | 7.798 |
| p25 | 60.9975 | 68.9474 | 7.94993 |
| **median** | 61.3376 | 69.4462 | 8.10859 |
| p75 | 61.6172 | 69.8651 | 8.24785 |
| p95 | 62.0213 | 70.5479 | 8.52661 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 71.1927 | 110.265 | 39.0726 |
| p25 | 72.1329 | 111.986 | 39.853 |
| **median** | 72.6924 | 113.238 | 40.5451 |
| p75 | 73.3234 | 114.232 | 40.9082 |
| p95 | 74.2417 | 115.675 | 41.4328 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0269097 | 0.0288194 | 0.00190972 |
| p25 | 0.0274306 | 0.0300347 | 0.00260417 |
| **median** | 0.0277778 | 0.0307292 | 0.00295139 |
| p75 | 0.028125 | 0.0314236 | 0.00329861 |
| p95 | 0.0288194 | 0.0329861 | 0.00416667 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 482.455 | 493.927 | 11.4715 |
| p25 | 495.106 | 507.965 | 12.859 |
| **median** | 507.77 | 525.871 | 18.1008 |
| p75 | 524.203 | 553.522 | 29.319 |
| p95 | 572.965 | 601.085 | 28.1199 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0269474 | 0.027371 | 0.000423618 |
| p25 | 0.0278919 | 0.0284422 | 0.000550229 |
| **median** | 0.028313 | 0.0288307 | 0.000517761 |
| p75 | 0.0287036 | 0.0292698 | 0.000566241 |
| p95 | 0.0292419 | 0.0297271 | 0.000485201 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 6.46737 | 6.56904 | 0.101668 |
| p25 | 6.69407 | 6.82612 | 0.132055 |
| **median** | 6.79511 | 6.91937 | 0.124263 |
| p75 | 6.88886 | 7.02475 | 0.135898 |
| p95 | 7.01807 | 7.13452 | 0.116448 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 34.1995 | 33.6405 | -0.55897 |
| p25 | 34.8394 | 34.1652 | -0.674193 |
| **median** | 35.3196 | 34.6856 | -0.63405 |
| p75 | 35.8532 | 35.16 | -0.693162 |
| p95 | 37.1214 | 36.5352 | -0.586229 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 7.48539e-05 | 7.60306e-05 | 1.17672e-06 |
| p25 | 7.74776e-05 | 7.9006e-05 | 1.52842e-06 |
| **median** | 7.86471e-05 | 8.00853e-05 | 1.43822e-06 |
| p75 | 7.97321e-05 | 8.1305e-05 | 1.57289e-06 |
| p95 | 8.12276e-05 | 8.25754e-05 | 1.34778e-06 |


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
Validation seed: 201
Rollout index: 60
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0480053 | 0.0422537 |
| Boundary clearance | 0.0480053 | 0.050581 |
| Final goal distance | 0.0633683 | 0.0735272 |
| Time to goal | 144 | 128 |
| Control-change RMS | 0.0549782 | 0.0822768 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 005 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 005 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 202
Rollout index: 67
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.543904 | -0.9293 |
| Boundary clearance | 0.0206997 | 0.012234 |
| Final goal distance | 0.0401231 | 0.0673069 |
| Time to goal | 149 | 152 |
| Control-change RMS | 0.0537901 | 0.0831477 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 005 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 005 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 74
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0471566 | 0.0206786 |
| Boundary clearance | -0.0471566 | 0.0206786 |
| Final goal distance | 0.0500872 | 0.0972028 |
| Time to goal | 150 | 151 |
| Control-change RMS | 0.0537418 | 0.0848802 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 201
Rollout index: 38
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0507928 | -0.549569 |
| Boundary clearance | 0.0507928 | 0.0528544 |
| Final goal distance | 0.0409963 | 0.0387738 |
| Time to goal | 154 | 161 |
| Control-change RMS | 0.0539162 | 0.0848422 |

Plots:
- [trajectory_3d](../../plots/fold_1/incumbent_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/incumbent_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/incumbent_advantage/settling_distance_aggregate.png)

Videos:
- [Run 005 | Fold 1 | Incumbent advantage | Incumbent](../../videos/fold_1/incumbent_advantage/Incumbent.mp4)
- [Run 005 | Fold 1 | Incumbent advantage | Candidate](../../videos/fold_1/incumbent_advantage/Candidate.mp4)

### Safety Or Feedback Focus

Category: safety_or_feedback_focus
Fold: fold_1
Validation seed: 202
Rollout index: 58
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0161589 | -0.544934 |
| Boundary clearance | 0.0480293 | 0.0498394 |
| Final goal distance | 0.0359146 | 0.0840726 |
| Time to goal | 159 | 162 |
| Control-change RMS | 0.0539088 | 0.0849196 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
