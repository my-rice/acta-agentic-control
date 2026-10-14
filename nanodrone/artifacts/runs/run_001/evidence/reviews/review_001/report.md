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
| Benchmark score | 27957.9 | 29565.9 |
| Mean rollout cost | 841.836 | 519.529 |
| Mean collisions | 0.220833 | 0.2875 |
| Mean obstacle violations | 0.45 | 0.15 |
| Mean box-obstacle violations | 5.0375 | 0.458333 |
| Worst obstacle penetration | 0.308224 | 0.57858 |
| Worst box penetration | 0.161245 | 0.0582601 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.025 | 0.616667 | 0.591667 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.195949 | -0.0853059 | 0.110643 |
| p25 | -0.11361 | -0.0168602 | 0.0967497 |
| **median** | -0.0566 | 0.00859578 | 0.0651958 |
| p75 | -0.0255316 | 0.0282884 | 0.05382 |
| p95 | 0.00345462 | 0.0424128 | 0.0389582 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0128676 | -0.0215142 | -0.00864657 |
| p25 | 0.004831 | 0.00780579 | 0.00297478 |
| **median** | 0.0319309 | 0.0291176 | -0.00281336 |
| p75 | 0.0832432 | 0.0534582 | -0.029785 |
| p95 | 0.183885 | 0.104201 | -0.0796836 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.148562 | -0.0422698 | 0.106293 |
| p25 | -0.071251 | 0.00874824 | 0.0799992 |
| **median** | -0.0284019 | 0.0321363 | 0.0605382 |
| p75 | 0.00672535 | 0.0545694 | 0.047844 |
| p95 | 0.057326 | 0.0814951 | 0.0241691 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.16797 | -0.0510668 | 0.116903 |
| p25 | -0.0763098 | 0.0260628 | 0.102373 |
| **median** | -0.0241328 | 0.0379177 | 0.0620505 |
| p75 | 0.00941931 | 0.0446059 | 0.0351866 |
| p95 | 0.0413431 | 0.0508724 | 0.00952932 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 341.95 | 121 | -220.95 |
| p25 | 360 | 134 | -226 |
| **median** | 360 | 143.5 | -216.5 |
| p75 | 360 | 153.25 | -206.75 |
| p95 | 360 | 171 | -189 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0871118 | 0.0311752 | -0.0559366 |
| p25 | 0.122609 | 0.04261 | -0.0799995 |
| **median** | 0.152857 | 0.051236 | -0.101621 |
| p75 | 0.182379 | 0.0619217 | -0.120458 |
| p95 | 0.23947 | 0.082869 | -0.156601 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.753677 | 0.640264 | -0.113413 |
| p25 | 0.76721 | 0.647512 | -0.119697 |
| **median** | 0.776375 | 0.653043 | -0.123332 |
| p75 | 0.786384 | 0.657995 | -0.128389 |
| p95 | 0.803335 | 0.667511 | -0.135824 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 39.2072 | 61.6672 | 22.4599 |
| p25 | 39.5993 | 62.0489 | 22.4496 |
| **median** | 39.8862 | 62.375 | 22.4888 |
| p75 | 40.2321 | 62.6535 | 22.4214 |
| p95 | 40.6615 | 62.9798 | 22.3183 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 46.7597 | 70.934 | 24.1744 |
| p25 | 47.2638 | 71.7305 | 24.4667 |
| **median** | 47.7139 | 72.3476 | 24.6337 |
| p75 | 48.0694 | 72.9568 | 24.8874 |
| p95 | 48.7539 | 73.885 | 25.1311 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.00520833 | 0.0289931 | 0.0237847 |
| p25 | 0.00538194 | 0.0296875 | 0.0243056 |
| **median** | 0.00555556 | 0.0302083 | 0.0246528 |
| p75 | 0.00555556 | 0.0307292 | 0.0251736 |
| p95 | 0.00572917 | 0.0314323 | 0.0257031 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 708.325 | 486.705 | -221.62 |
| p25 | 765.827 | 498.486 | -267.341 |
| **median** | 825.129 | 508.746 | -316.383 |
| p75 | 908.767 | 530.072 | -378.696 |
| p95 | 1007.35 | 593.496 | -413.854 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0262908 | 0.0268914 | 0.000600557 |
| p25 | 0.0270827 | 0.0273719 | 0.000289159 |
| **median** | 0.0274479 | 0.0278095 | 0.000361557 |
| p75 | 0.0286317 | 0.0284017 | -0.000230024 |
| p95 | 0.0291383 | 0.0293907 | 0.000252394 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 6.30979 | 6.45392 | 0.144134 |
| p25 | 6.49985 | 6.56925 | 0.0693982 |
| **median** | 6.58751 | 6.67428 | 0.0867736 |
| p75 | 6.87161 | 6.8164 | -0.0552057 |
| p95 | 6.99319 | 7.05376 | 0.0605745 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 34.3228 | 34.0268 | -0.296055 |
| p25 | 34.9264 | 35.212 | 0.285656 |
| **median** | 36.4329 | 35.9597 | -0.473212 |
| p75 | 36.9245 | 36.5339 | -0.390636 |
| p95 | 38.0372 | 37.1934 | -0.843847 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 7.303e-05 | 7.46982e-05 | 1.66821e-06 |
| p25 | 7.52297e-05 | 7.6033e-05 | 8.0322e-07 |
| **median** | 7.62443e-05 | 7.72486e-05 | 1.00432e-06 |
| p75 | 7.95325e-05 | 7.88936e-05 | -6.38955e-07 |
| p95 | 8.09397e-05 | 8.16408e-05 | 7.01094e-07 |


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
Rollout index: 36
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0487319 | -0.0359582 |
| Boundary clearance | -0.0487319 | -0.0359582 |
| Final goal distance | 0.164377 | 0.0482359 |
| Time to goal | 267 | 149 |
| Control-change RMS | 0.041184 | 0.0538331 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 001 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 001 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 201
Rollout index: 70
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.00196096 | -0.81182 |
| Boundary clearance | 0.00705005 | 0.0427243 |
| Final goal distance | 0.139101 | 0.0436837 |
| Time to goal | 360 | 179 |
| Control-change RMS | 0.0414622 | 0.0548777 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 001 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 001 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 22
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.569375 | -0.15677 |
| Boundary clearance | -0.129215 | 0.0483057 |
| Final goal distance | 0.121888 | 0.0645726 |
| Time to goal | 307 | 163 |
| Control-change RMS | 0.0416331 | 0.0548685 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

Videos:
- [Run 001 | Fold 1 | Candidate advantage | Incumbent](../../videos/fold_1/candidate_advantage/Incumbent.mp4)
- [Run 001 | Fold 1 | Candidate advantage | Candidate](../../videos/fold_1/candidate_advantage/Candidate.mp4)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 201
Rollout index: 50
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0544083 | -0.739333 |
| Boundary clearance | 0.00309824 | 0.0431932 |
| Final goal distance | 0.123024 | 0.0550746 |
| Time to goal | 242 | 163 |
| Control-change RMS | 0.0409405 | 0.0538899 |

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
| Safety margin | -0.0621719 | -0.503967 |
| Boundary clearance | 0.0191587 | 0.0469653 |
| Final goal distance | 0.165488 | 0.032689 |
| Time to goal | 312 | 156 |
| Control-change RMS | 0.0415635 | 0.0540084 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
