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
| Benchmark score | 29565.9 | 614.747 |
| Mean rollout cost | 519.529 | 514.27 |
| Mean collisions | 0.2875 | 0 |
| Mean obstacle violations | 0.15 | 0.0208333 |
| Mean box-obstacle violations | 0.458333 | 0.420833 |
| Worst obstacle penetration | 0.57858 | 0.23576 |
| Worst box penetration | 0.0582601 | 0.0556821 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.616667 | 0.766667 | 0.15 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0853059 | -0.0447327 | 0.0405732 |
| p25 | -0.0168602 | 0.000759956 | 0.0176202 |
| **median** | 0.00859578 | 0.0227537 | 0.0141579 |
| p75 | 0.0282884 | 0.0384712 | 0.0101828 |
| p95 | 0.0424128 | 0.0470946 | 0.00468177 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0215142 | 0.0340746 | 0.0555888 |
| p25 | 0.00780579 | 0.0573495 | 0.0495437 |
| **median** | 0.0291176 | 0.0746079 | 0.0454903 |
| p75 | 0.0534582 | 0.0923498 | 0.0388915 |
| p95 | 0.104201 | 0.1284 | 0.0241991 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0422698 | -0.0296488 | 0.012621 |
| p25 | 0.00874824 | 0.00923667 | 0.000488424 |
| **median** | 0.0321363 | 0.0334537 | 0.00131747 |
| p75 | 0.0545694 | 0.0542544 | -0.000315 |
| p95 | 0.0814951 | 0.079802 | -0.00169311 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0510668 | -0.0194321 | 0.0316347 |
| p25 | 0.0260628 | 0.0280176 | 0.00195487 |
| **median** | 0.0379177 | 0.0386014 | 0.000683772 |
| p75 | 0.0446059 | 0.0445892 | -1.66973e-05 |
| p95 | 0.0508724 | 0.050885 | 1.25758e-05 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 121 | 120 | -1 |
| p25 | 134 | 137 | 3 |
| **median** | 143.5 | 144 | 0.5 |
| p75 | 153.25 | 152 | -1.25 |
| p95 | 171 | 169 | -2 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0311752 | 0.0325946 | 0.00141944 |
| p25 | 0.04261 | 0.0427544 | 0.000144373 |
| **median** | 0.051236 | 0.0524637 | 0.00122772 |
| p75 | 0.0619217 | 0.0622949 | 0.000373152 |
| p95 | 0.082869 | 0.0774524 | -0.00541664 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.640264 | 0.640484 | 0.00021983 |
| p25 | 0.647512 | 0.646638 | -0.000874748 |
| **median** | 0.653043 | 0.65259 | -0.000453128 |
| p75 | 0.657995 | 0.657837 | -0.000157836 |
| p95 | 0.667511 | 0.667342 | -0.000168637 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 61.6672 | 60.5653 | -1.10183 |
| p25 | 62.0489 | 60.9975 | -1.05136 |
| **median** | 62.375 | 61.3376 | -1.03737 |
| p75 | 62.6535 | 61.6172 | -1.03624 |
| p95 | 62.9798 | 62.0213 | -0.958493 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 70.934 | 71.1927 | 0.258664 |
| p25 | 71.7305 | 72.1329 | 0.402355 |
| **median** | 72.3476 | 72.6924 | 0.344752 |
| p75 | 72.9568 | 73.3234 | 0.36659 |
| p95 | 73.885 | 74.2417 | 0.356708 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0289931 | 0.0269097 | -0.00208333 |
| p25 | 0.0296875 | 0.0274306 | -0.00225694 |
| **median** | 0.0302083 | 0.0277778 | -0.00243056 |
| p75 | 0.0307292 | 0.028125 | -0.00260417 |
| p95 | 0.0314323 | 0.0288194 | -0.00261285 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 486.705 | 482.455 | -4.24909 |
| p25 | 498.486 | 495.106 | -3.38025 |
| **median** | 508.746 | 507.77 | -0.975769 |
| p75 | 530.072 | 524.203 | -5.86864 |
| p95 | 593.496 | 572.965 | -20.5314 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0297574 | 0.0296751 | -8.22881e-05 |
| p25 | 0.0303099 | 0.0304541 | 0.000144188 |
| **median** | 0.0306638 | 0.0308141 | 0.000150272 |
| p75 | 0.0308057 | 0.0315729 | 0.000767185 |
| p95 | 0.0314413 | 0.0321786 | 0.000737263 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 7.14178 | 7.12203 | -0.0197491 |
| p25 | 7.27438 | 7.30898 | 0.0346051 |
| **median** | 7.35932 | 7.39538 | 0.0360652 |
| p75 | 7.39337 | 7.5775 | 0.184124 |
| p95 | 7.54591 | 7.72285 | 0.176943 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 31.8128 | 31.0769 | -0.735872 |
| p25 | 32.4616 | 31.6752 | -0.786417 |
| **median** | 32.6118 | 32.4528 | -0.158979 |
| p75 | 32.993 | 32.8366 | -0.156485 |
| p95 | 33.6059 | 33.7096 | 0.103706 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 8.26595e-05 | 8.24309e-05 | -2.28578e-07 |
| p25 | 8.41942e-05 | 8.45947e-05 | 4.00522e-07 |
| **median** | 8.51773e-05 | 8.55947e-05 | 4.17421e-07 |
| p75 | 8.55714e-05 | 8.77025e-05 | 2.13107e-06 |
| p95 | 8.73369e-05 | 8.93849e-05 | 2.04795e-06 |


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
Rollout index: 12
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0341959 | 0.0447527 |
| Boundary clearance | 0.0451399 | 0.0447527 |
| Final goal distance | 0.0796652 | 0.0561538 |
| Time to goal | 155 | 141 |
| Control-change RMS | 0.0537712 | 0.053194 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 002 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 002 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 201
Rollout index: 70
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.81182 | 0.0432849 |
| Boundary clearance | 0.0427243 | 0.0432849 |
| Final goal distance | 0.0436837 | 0.0399222 |
| Time to goal | 179 | 179 |
| Control-change RMS | 0.0548777 | 0.0550933 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 002 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 002 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 201
Rollout index: 50
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.739333 | -0.163377 |
| Boundary clearance | 0.0431932 | 0.0424394 |
| Final goal distance | 0.0550746 | 0.0456556 |
| Time to goal | 163 | 151 |
| Control-change RMS | 0.0538899 | 0.0549764 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

Videos:
- [Run 002 | Fold 1 | Candidate advantage | Incumbent](../../videos/fold_1/candidate_advantage/Incumbent.mp4)
- [Run 002 | Fold 1 | Candidate advantage | Candidate](../../videos/fold_1/candidate_advantage/Candidate.mp4)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 67
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.320649 | -0.543904 |
| Boundary clearance | 0.00665842 | 0.0206997 |
| Final goal distance | 0.0590547 | 0.0401231 |
| Time to goal | 146 | 149 |
| Control-change RMS | 0.0536808 | 0.0537901 |

Plots:
- [trajectory_3d](../../plots/fold_1/incumbent_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/incumbent_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/incumbent_advantage/settling_distance_aggregate.png)

### Safety Or Feedback Focus

Category: safety_or_feedback_focus
Fold: fold_1
Validation seed: 202
Rollout index: 58
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.503967 | -0.0161589 |
| Boundary clearance | 0.0469653 | 0.0480293 |
| Final goal distance | 0.032689 | 0.0359146 |
| Time to goal | 156 | 159 |
| Control-change RMS | 0.0540084 | 0.0539088 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
