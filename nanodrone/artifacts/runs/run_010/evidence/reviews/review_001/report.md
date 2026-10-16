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
| Benchmark score | 1127.95 | 4469.12 |
| Mean rollout cost | 623.601 | 633.249 |
| Mean collisions | 0.00833333 | 0.0416667 |
| Mean obstacle violations | 0.025 | 0.0416667 |
| Mean box-obstacle violations | 0.104167 | 0.0875 |
| Worst obstacle penetration | 0.226957 | 0.341271 |
| Worst box penetration | 0.0404397 | 0.0253727 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.95 | 0.95 | 0 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.000171363 | -8.78741e-05 | -0.000259237 |
| p25 | 0.0244924 | 0.0284536 | 0.00396117 |
| **median** | 0.0387177 | 0.0440659 | 0.00534826 |
| p75 | 0.051347 | 0.052586 | 0.00123891 |
| p95 | 0.0655833 | 0.0647135 | -0.000869872 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0292034 | 0.0283866 | -0.000816846 |
| p25 | 0.0524541 | 0.0576167 | 0.00516261 |
| **median** | 0.0659584 | 0.0758127 | 0.00985431 |
| p75 | 0.0796267 | 0.092182 | 0.0125553 |
| p95 | 0.10141 | 0.109995 | 0.00858483 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.00211576 | 0.0024988 | 0.000383047 |
| p25 | 0.0329948 | 0.0403 | 0.0073052 |
| **median** | 0.052066 | 0.0601387 | 0.00807271 |
| p75 | 0.0680635 | 0.0815295 | 0.013466 |
| p95 | 0.0915553 | 0.103714 | 0.012159 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0228698 | 0.0259592 | 0.0030894 |
| p25 | 0.0407102 | 0.0418211 | 0.00111091 |
| **median** | 0.0536407 | 0.05144 | -0.00220069 |
| p75 | 0.0658201 | 0.0617841 | -0.00403604 |
| p95 | 0.0726556 | 0.072727 | 7.14744e-05 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 120 | 119 | -1 |
| p25 | 130 | 127 | -3 |
| **median** | 136 | 135 | -1 |
| p75 | 145.25 | 145 | -0.25 |
| p95 | 165 | 170 | 5 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0323991 | 0.0345248 | 0.00212574 |
| p25 | 0.0478077 | 0.0453221 | -0.00248561 |
| **median** | 0.0580381 | 0.0577708 | -0.000267328 |
| p75 | 0.0683619 | 0.0676144 | -0.000747586 |
| p95 | 0.0892897 | 0.0901854 | 0.000895736 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.652371 | 0.65795 | 0.00557925 |
| p25 | 0.660302 | 0.664751 | 0.00444969 |
| **median** | 0.664834 | 0.670703 | 0.00586863 |
| p75 | 0.669974 | 0.67469 | 0.0047156 |
| p95 | 0.677934 | 0.682173 | 0.00423904 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 46.212 | 43.7679 | -2.44409 |
| p25 | 46.7688 | 44.426 | -2.34282 |
| **median** | 47.302 | 44.8165 | -2.48555 |
| p75 | 47.6497 | 45.2011 | -2.44858 |
| p95 | 48.2421 | 45.8813 | -2.36081 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 64.7658 | 61.2214 | -3.54438 |
| p25 | 65.603 | 62.1203 | -3.48263 |
| **median** | 66.3515 | 62.672 | -3.67946 |
| p75 | 67.068 | 63.3361 | -3.73184 |
| p95 | 68.137 | 64.3918 | -3.74523 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0194444 | 0.0184028 | -0.00104167 |
| p25 | 0.0206163 | 0.0192708 | -0.00134549 |
| **median** | 0.0215278 | 0.0201389 | -0.00138889 |
| p75 | 0.0223958 | 0.0211806 | -0.00121528 |
| p95 | 0.0241319 | 0.0227431 | -0.00138889 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 594.172 | 600.056 | 5.88439 |
| p25 | 607.906 | 612.466 | 4.56044 |
| **median** | 617.919 | 625.162 | 7.24289 |
| p75 | 634.097 | 641.97 | 7.87343 |
| p95 | 666.954 | 693.636 | 26.6815 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0224527 | 0.0214302 | -0.00102248 |
| p25 | 0.0227277 | 0.0219905 | -0.000737178 |
| **median** | 0.0231891 | 0.0225704 | -0.000618778 |
| p75 | 0.024414 | 0.0232768 | -0.0011372 |
| p95 | 0.0252704 | 0.0243088 | -0.00096156 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 5.38864 | 5.14324 | -0.245395 |
| p25 | 5.45464 | 5.27772 | -0.176923 |
| **median** | 5.56539 | 5.41689 | -0.148507 |
| p75 | 5.85936 | 5.58643 | -0.272927 |
| p95 | 6.06489 | 5.83411 | -0.230774 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 39.5967 | 41.1479 | 1.55114 |
| p25 | 40.9653 | 42.969 | 2.00364 |
| **median** | 43.1285 | 44.306 | 1.17746 |
| p75 | 43.9992 | 45.4801 | 1.48088 |
| p95 | 44.5431 | 46.6765 | 2.13342 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 6.23685e-05 | 5.95283e-05 | -2.84022e-06 |
| p25 | 6.31324e-05 | 6.10847e-05 | -2.04772e-06 |
| **median** | 6.44143e-05 | 6.26954e-05 | -1.71883e-06 |
| p75 | 6.78166e-05 | 6.46577e-05 | -3.15888e-06 |
| p95 | 7.01955e-05 | 6.75245e-05 | -2.671e-06 |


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
Rollout index: 78
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0241328 | 0.0437509 |
| Boundary clearance | 0.0335781 | 0.0483026 |
| Final goal distance | 0.0479438 | 0.0433373 |
| Time to goal | 144 | 128 |
| Control-change RMS | 0.0485366 | 0.0485815 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 010 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 010 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 201
Rollout index: 12
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0464784 | -0.802382 |
| Boundary clearance | 0.0464784 | 0.0382143 |
| Final goal distance | 0.0518384 | 0.060813 |
| Time to goal | 126 | 167 |
| Control-change RMS | 0.048366 | 0.0454832 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 010 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 010 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 1
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.68087 | 0.0601991 |
| Boundary clearance | 0.0725251 | 0.0706878 |
| Final goal distance | 0.0800957 | 0.0425457 |
| Time to goal | 152 | 138 |
| Control-change RMS | 0.0478456 | 0.0469386 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

Videos:
- [Run 010 | Fold 1 | Candidate advantage | Incumbent](../../videos/fold_1/candidate_advantage/Incumbent.mp4)
- [Run 010 | Fold 1 | Candidate advantage | Candidate](../../videos/fold_1/candidate_advantage/Candidate.mp4)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 48
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0365694 | -0.22143 |
| Boundary clearance | 0.0365694 | 0.036527 |
| Final goal distance | 0.0733057 | 0.0850609 |
| Time to goal | 151 | 163 |
| Control-change RMS | 0.048808 | 0.0460255 |

Plots:
- [trajectory_3d](../../plots/fold_1/incumbent_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/incumbent_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/incumbent_advantage/settling_distance_aggregate.png)

### Safety Or Feedback Focus

Category: safety_or_feedback_focus
Fold: fold_1
Validation seed: 203
Rollout index: 49
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.033231 | -0.0568614 |
| Boundary clearance | 0.040375 | -0.0568614 |
| Final goal distance | 0.0650891 | 0.0774631 |
| Time to goal | 156 | 148 |
| Control-change RMS | 0.0493698 | 0.0462325 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
