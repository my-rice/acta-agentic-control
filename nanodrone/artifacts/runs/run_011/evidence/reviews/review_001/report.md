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
| Benchmark score | 4469.12 | 368.265 |
| Mean rollout cost | 633.249 | 631.161 |
| Mean collisions | 0.0416667 | 0 |
| Mean obstacle violations | 0.0416667 | 0.0708333 |
| Mean box-obstacle violations | 0.0875 | 0.120833 |
| Worst obstacle penetration | 0.341271 | 0.366376 |
| Worst box penetration | 0.0253727 | 0.0300858 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.95 | 0.945833 | -0.00416667 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -8.78741e-05 | -0.00310276 | -0.00301488 |
| p25 | 0.0284536 | 0.0307967 | 0.00234309 |
| **median** | 0.0440659 | 0.0434186 | -0.000647348 |
| p75 | 0.052586 | 0.0540548 | 0.00146881 |
| p95 | 0.0647135 | 0.0659297 | 0.00121624 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0283866 | 0.0386092 | 0.0102227 |
| p25 | 0.0576167 | 0.0638176 | 0.00620089 |
| **median** | 0.0758127 | 0.0783433 | 0.00253059 |
| p75 | 0.092182 | 0.0920032 | -0.000178754 |
| p95 | 0.109995 | 0.110466 | 0.000470826 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0024988 | 0.00358973 | 0.00109093 |
| p25 | 0.0403 | 0.0443815 | 0.00408148 |
| **median** | 0.0601387 | 0.0641389 | 0.00400016 |
| p75 | 0.0815295 | 0.0833204 | 0.00179086 |
| p95 | 0.103714 | 0.10508 | 0.00136567 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0259592 | 0.0162868 | -0.00967245 |
| p25 | 0.0418211 | 0.0384269 | -0.00339424 |
| **median** | 0.05144 | 0.050298 | -0.00114203 |
| p75 | 0.0617841 | 0.0605433 | -0.00124077 |
| p95 | 0.072727 | 0.0708278 | -0.00189927 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 119 | 119 | 0 |
| p25 | 127 | 128 | 1 |
| **median** | 135 | 135.5 | 0.5 |
| p75 | 145 | 145 | 0 |
| p95 | 170 | 158.1 | -11.9 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0345248 | 0.034376 | -0.000148844 |
| p25 | 0.0453221 | 0.0479095 | 0.00258738 |
| **median** | 0.0577708 | 0.0577793 | 8.55956e-06 |
| p75 | 0.0676144 | 0.0687302 | 0.00111587 |
| p95 | 0.0901854 | 0.0841553 | -0.00603006 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.65795 | 0.658327 | 0.000377067 |
| p25 | 0.664751 | 0.666954 | 0.00220284 |
| **median** | 0.670703 | 0.672263 | 0.00156007 |
| p75 | 0.67469 | 0.677234 | 0.00254449 |
| p95 | 0.682173 | 0.684104 | 0.00193124 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 43.7679 | 43.6085 | -0.159429 |
| p25 | 44.426 | 44.1985 | -0.227498 |
| **median** | 44.8165 | 44.6399 | -0.176555 |
| p75 | 45.2011 | 44.9647 | -0.23646 |
| p95 | 45.8813 | 45.5534 | -0.327854 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 61.2214 | 59.3297 | -1.89173 |
| p25 | 62.1203 | 60.0762 | -2.04411 |
| **median** | 62.672 | 60.6828 | -1.98927 |
| p75 | 63.3361 | 61.2821 | -2.05401 |
| p95 | 64.3918 | 61.9995 | -2.3923 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0184028 | 0.0177083 | -0.000694444 |
| p25 | 0.0192708 | 0.01875 | -0.000520833 |
| **median** | 0.0201389 | 0.0196181 | -0.000520833 |
| p75 | 0.0211806 | 0.0208333 | -0.000347222 |
| p95 | 0.0227431 | 0.0224045 | -0.000338542 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 600.056 | 597.25 | -2.80657 |
| p25 | 612.466 | 612.704 | 0.23732 |
| **median** | 625.162 | 622.241 | -2.92026 |
| p75 | 641.97 | 638.807 | -3.16327 |
| p95 | 693.636 | 682.636 | -10.9992 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0213048 | 0.0213422 | 3.73334e-05 |
| p25 | 0.0219596 | 0.0217334 | -0.000226176 |
| **median** | 0.02268 | 0.0230666 | 0.000386618 |
| p75 | 0.0243475 | 0.0238742 | -0.000473327 |
| p95 | 0.0255932 | 0.024913 | -0.000680104 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 5.11316 | 5.12212 | 0.00896001 |
| p25 | 5.27029 | 5.21601 | -0.0542823 |
| **median** | 5.44321 | 5.53599 | 0.0927882 |
| p75 | 5.8434 | 5.7298 | -0.113598 |
| p95 | 6.14236 | 5.97913 | -0.163225 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 39.088 | 40.1704 | 1.08248 |
| p25 | 41.0759 | 41.8903 | 0.814386 |
| **median** | 44.0969 | 43.354 | -0.742929 |
| p75 | 45.5412 | 46.0153 | 0.474092 |
| p95 | 46.9392 | 46.8582 | -0.0810191 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 5.91801e-05 | 5.92838e-05 | 1.03704e-07 |
| p25 | 6.09988e-05 | 6.03705e-05 | -6.28268e-07 |
| **median** | 6.30001e-05 | 6.4074e-05 | 1.07394e-06 |
| p75 | 6.76319e-05 | 6.63171e-05 | -1.3148e-06 |
| p95 | 7.10921e-05 | 6.92029e-05 | -1.88918e-06 |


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
Rollout index: 3
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.058877 | 0.0492275 |
| Boundary clearance | 0.0596757 | 0.0492275 |
| Final goal distance | 0.0559951 | 0.0343788 |
| Time to goal | 132 | 145 |
| Control-change RMS | 0.0461283 | 0.0450622 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 011 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 011 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 201
Rollout index: 12
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.802382 | 0.0256483 |
| Boundary clearance | 0.0382143 | 0.0256483 |
| Final goal distance | 0.060813 | 0.04571 |
| Time to goal | 167 | 125 |
| Control-change RMS | 0.0454832 | 0.0445662 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 011 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 011 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 48
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.22143 | 0.0318319 |
| Boundary clearance | 0.036527 | 0.0318319 |
| Final goal distance | 0.0850609 | 0.116958 |
| Time to goal | 163 | 156 |
| Control-change RMS | 0.0460255 | 0.0452962 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

Videos:
- [Run 011 | Fold 1 | Candidate advantage | Incumbent](../../videos/fold_1/candidate_advantage/Incumbent.mp4)
- [Run 011 | Fold 1 | Candidate advantage | Candidate](../../videos/fold_1/candidate_advantage/Candidate.mp4)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 67
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0250441 | -0.570225 |
| Boundary clearance | 0.0517039 | 0.0293854 |
| Final goal distance | 0.0620159 | 0.0488597 |
| Time to goal | 130 | 136 |
| Control-change RMS | 0.0459845 | 0.0436594 |

Plots:
- [trajectory_3d](../../plots/fold_1/incumbent_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/incumbent_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/incumbent_advantage/settling_distance_aggregate.png)

### Safety Or Feedback Focus

Category: safety_or_feedback_focus
Fold: fold_1
Validation seed: 201
Rollout index: 50
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.01718 | -0.409557 |
| Boundary clearance | 0.0447663 | 0.0349672 |
| Final goal distance | 0.0913482 | 0.05549 |
| Time to goal | 155 | 141 |
| Control-change RMS | 0.0464737 | 0.0449427 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
