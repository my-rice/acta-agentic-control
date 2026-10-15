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
| Benchmark score | 1127.95 | 2020.41 |
| Mean rollout cost | 623.601 | 625.396 |
| Mean collisions | 0.00833333 | 0.0166667 |
| Mean obstacle violations | 0.025 | 0 |
| Mean box-obstacle violations | 0.104167 | 0.216667 |
| Worst obstacle penetration | 0.226957 | 0 |
| Worst box penetration | 0.0404397 | 0.032777 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.95 | 0.933333 | -0.0166667 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.000171363 | -0.00425035 | -0.00442171 |
| p25 | 0.0244924 | 0.0273286 | 0.00283623 |
| **median** | 0.0387177 | 0.0396665 | 0.000948843 |
| p75 | 0.051347 | 0.0506848 | -0.000662276 |
| p95 | 0.0655833 | 0.061779 | -0.00380431 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0292034 | 0.0235663 | -0.00563706 |
| p25 | 0.0524541 | 0.0439326 | -0.00852151 |
| **median** | 0.0659584 | 0.0558988 | -0.0100596 |
| p75 | 0.0796267 | 0.0745044 | -0.00512227 |
| p95 | 0.10141 | 0.102381 | 0.000970243 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.00211576 | 0.00376539 | 0.00164963 |
| p25 | 0.0329948 | 0.0363375 | 0.00334274 |
| **median** | 0.052066 | 0.0565042 | 0.00443819 |
| p75 | 0.0680635 | 0.074812 | 0.00674846 |
| p95 | 0.0915553 | 0.0991213 | 0.00756596 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0228698 | 0.0194314 | -0.00343844 |
| p25 | 0.0407102 | 0.0431841 | 0.00247385 |
| **median** | 0.0536407 | 0.0528497 | -0.000791034 |
| p75 | 0.0658201 | 0.0638791 | -0.00194101 |
| p95 | 0.0726556 | 0.0731656 | 0.000510008 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 120 | 116 | -4 |
| p25 | 130 | 126 | -4 |
| **median** | 136 | 132.5 | -3.5 |
| p75 | 145.25 | 141.25 | -4 |
| p95 | 165 | 159.05 | -5.95 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0323991 | 0.034607 | 0.00220796 |
| p25 | 0.0478077 | 0.0471088 | -0.000698865 |
| **median** | 0.0580381 | 0.0572961 | -0.000742026 |
| p75 | 0.0683619 | 0.0684933 | 0.000131398 |
| p95 | 0.0892897 | 0.08636 | -0.00292967 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.652371 | 0.654615 | 0.0022438 |
| p25 | 0.660302 | 0.661164 | 0.000862482 |
| **median** | 0.664834 | 0.66549 | 0.000656018 |
| p75 | 0.669974 | 0.670249 | 0.000275193 |
| p95 | 0.677934 | 0.677931 | -3.36304e-06 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 46.212 | 44.7822 | -1.4298 |
| p25 | 46.7688 | 45.4619 | -1.30689 |
| **median** | 47.302 | 45.8268 | -1.47524 |
| p75 | 47.6497 | 46.2525 | -1.39725 |
| p95 | 48.2421 | 46.7834 | -1.45869 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 64.7658 | 59.0167 | -5.74905 |
| p25 | 65.603 | 59.5968 | -6.00614 |
| **median** | 66.3515 | 60.2262 | -6.12531 |
| p75 | 67.068 | 60.7371 | -6.33085 |
| p95 | 68.137 | 61.4802 | -6.6568 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0194444 | 0.0192708 | -0.000173611 |
| p25 | 0.0206163 | 0.0201389 | -0.000477431 |
| **median** | 0.0215278 | 0.0208333 | -0.000694444 |
| p75 | 0.0223958 | 0.021875 | -0.000520833 |
| p95 | 0.0241319 | 0.0230903 | -0.00104167 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 594.172 | 595.616 | 1.44417 |
| p25 | 607.906 | 609.767 | 1.86087 |
| **median** | 617.919 | 619.384 | 1.46481 |
| p75 | 634.097 | 634.203 | 0.10675 |
| p95 | 666.954 | 667.656 | 0.70238 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.031812 | 0.0327563 | 0.000944342 |
| p25 | 0.0325974 | 0.0331814 | 0.000583966 |
| **median** | 0.0337459 | 0.0336223 | -0.000123581 |
| p75 | 0.0352904 | 0.0340225 | -0.00126785 |
| p95 | 0.036161 | 0.0346219 | -0.0015391 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 7.63488 | 7.86152 | 0.226642 |
| p25 | 7.82338 | 7.96354 | 0.140152 |
| **median** | 8.09901 | 8.06935 | -0.0296595 |
| p75 | 8.4697 | 8.16541 | -0.304285 |
| p95 | 8.67864 | 8.30926 | -0.369384 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 27.6559 | 28.8841 | 1.22817 |
| p25 | 28.3472 | 29.393 | 1.04582 |
| **median** | 29.634 | 29.7424 | 0.108486 |
| p75 | 30.6832 | 30.1374 | -0.545814 |
| p95 | 31.4355 | 30.5322 | -0.903309 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 8.83667e-05 | 9.09898e-05 | 2.62317e-06 |
| p25 | 9.05484e-05 | 9.21706e-05 | 1.62213e-06 |
| **median** | 9.37385e-05 | 9.33952e-05 | -3.43281e-07 |
| p75 | 9.80289e-05 | 9.45071e-05 | -3.52182e-06 |
| p95 | 0.000100447 | 9.61719e-05 | -4.27528e-06 |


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
Rollout index: 2
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0286285 | 0.0178035 |
| Boundary clearance | 0.0286285 | 0.0463952 |
| Final goal distance | 0.0465939 | 0.0667373 |
| Time to goal | 143 | 140 |
| Control-change RMS | 0.047691 | 0.0449299 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 008 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 008 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 202
Rollout index: 1
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.68087 | 0.0280054 |
| Boundary clearance | 0.0725251 | 0.0725251 |
| Final goal distance | 0.0800957 | 0.0775683 |
| Time to goal | 152 | 135 |
| Control-change RMS | 0.0478456 | 0.0442471 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 008 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 008 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 201
Rollout index: 59
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0468117 | -0.00421324 |
| Boundary clearance | 0.0510971 | 0.0689393 |
| Final goal distance | 0.0672605 | 0.0891457 |
| Time to goal | 157 | 130 |
| Control-change RMS | 0.0480246 | 0.0461537 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

Videos:
- [Run 008 | Fold 1 | Candidate advantage | Incumbent](../../videos/fold_1/candidate_advantage/Incumbent.mp4)
- [Run 008 | Fold 1 | Candidate advantage | Candidate](../../videos/fold_1/candidate_advantage/Candidate.mp4)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 62
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0123521 | -0.0505833 |
| Boundary clearance | 0.0630802 | 0.0343254 |
| Final goal distance | 0.053127 | 0.0549818 |
| Time to goal | 147 | 147 |
| Control-change RMS | 0.0493186 | 0.0466548 |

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
| Safety margin | -0.0412766 | -0.0383998 |
| Boundary clearance | 0.0199281 | 0.0408206 |
| Final goal distance | 0.0728342 | 0.0411759 |
| Time to goal | 152 | 154 |
| Control-change RMS | 0.0490401 | 0.0461128 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
