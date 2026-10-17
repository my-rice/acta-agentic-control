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
| Benchmark score | 4469.12 | 267.741 |
| Mean rollout cost | 633.249 | 677.444 |
| Mean collisions | 0.0416667 | 0 |
| Mean obstacle violations | 0.0416667 | 0 |
| Mean box-obstacle violations | 0.0875 | 0.125 |
| Worst obstacle penetration | 0.341271 | 0 |
| Worst box penetration | 0.0253727 | 0.0325703 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.95 | 0.954167 | 0.00416667 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -8.78741e-05 | 0.000549741 | 0.000637615 |
| p25 | 0.0284536 | 0.0267731 | -0.00168048 |
| **median** | 0.0440659 | 0.040021 | -0.00404487 |
| p75 | 0.052586 | 0.0486801 | -0.00390587 |
| p95 | 0.0647135 | 0.0571584 | -0.00755502 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0283866 | 0.0395875 | 0.011201 |
| p25 | 0.0576167 | 0.0654925 | 0.00787583 |
| **median** | 0.0758127 | 0.0854408 | 0.00962806 |
| p75 | 0.092182 | 0.106407 | 0.014225 |
| p95 | 0.109995 | 0.128653 | 0.0186577 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0024988 | 0.000549741 | -0.00194906 |
| p25 | 0.0403 | 0.0339823 | -0.00631764 |
| **median** | 0.0601387 | 0.0589923 | -0.00114649 |
| p75 | 0.0815295 | 0.0749686 | -0.00656099 |
| p95 | 0.103714 | 0.097701 | -0.00601328 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0259592 | 0.0238245 | -0.00213473 |
| p25 | 0.0418211 | 0.0370112 | -0.0048099 |
| **median** | 0.05144 | 0.0453953 | -0.00604478 |
| p75 | 0.0617841 | 0.0523214 | -0.00946274 |
| p95 | 0.072727 | 0.059686 | -0.013041 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 119 | 120.95 | 1.95 |
| p25 | 127 | 131 | 4 |
| **median** | 135 | 138 | 3 |
| p75 | 145 | 149 | 4 |
| p95 | 170 | 178.05 | 8.05 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0345248 | 0.0356169 | 0.00109211 |
| p25 | 0.0453221 | 0.049293 | 0.0039709 |
| **median** | 0.0577708 | 0.0597945 | 0.00202378 |
| p75 | 0.0676144 | 0.0711495 | 0.00353511 |
| p95 | 0.0901854 | 0.0847562 | -0.00542919 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.65795 | 0.700945 | 0.0429948 |
| p25 | 0.664751 | 0.708159 | 0.043408 |
| **median** | 0.670703 | 0.713425 | 0.0427222 |
| p75 | 0.67469 | 0.718856 | 0.0441666 |
| p95 | 0.682173 | 0.725526 | 0.0433526 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 43.7679 | 27.8426 | -15.9253 |
| p25 | 44.426 | 28.4532 | -15.9728 |
| **median** | 44.8165 | 28.8458 | -15.9707 |
| p75 | 45.2011 | 29.3419 | -15.8592 |
| p95 | 45.8813 | 29.9254 | -15.9559 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 61.2214 | 61.9032 | 0.681819 |
| p25 | 62.1203 | 62.8084 | 0.688022 |
| **median** | 62.672 | 63.4353 | 0.76324 |
| p75 | 63.3361 | 64.2912 | 0.955074 |
| p95 | 64.3918 | 65.1571 | 0.765343 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0184028 | 0.00451389 | -0.0138889 |
| p25 | 0.0192708 | 0.00503472 | -0.0142361 |
| **median** | 0.0201389 | 0.00520833 | -0.0149306 |
| p75 | 0.0211806 | 0.00555556 | -0.015625 |
| p95 | 0.0227431 | 0.00607639 | -0.0166667 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 600.056 | 646.871 | 46.8147 |
| p25 | 612.466 | 659.581 | 47.1145 |
| **median** | 625.162 | 669.886 | 44.7238 |
| p75 | 641.97 | 684.354 | 42.384 |
| p95 | 693.636 | 740.036 | 46.4009 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0218591 | 0.021592 | -0.000267038 |
| p25 | 0.0225535 | 0.0220859 | -0.000467632 |
| **median** | 0.0241152 | 0.0234622 | -0.000652933 |
| p75 | 0.0247707 | 0.0245775 | -0.000193246 |
| p95 | 0.0255271 | 0.025582 | 5.49306e-05 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 5.24618 | 5.18209 | -0.0640892 |
| p25 | 5.41284 | 5.30061 | -0.112232 |
| **median** | 5.78764 | 5.63093 | -0.156704 |
| p75 | 5.94497 | 5.89859 | -0.0463791 |
| p95 | 6.1265 | 6.13968 | 0.0131833 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 39.1906 | 39.1051 | -0.0854359 |
| p25 | 40.3705 | 40.6895 | 0.319059 |
| **median** | 41.4788 | 42.6217 | 1.14287 |
| p75 | 44.3485 | 45.2952 | 0.946721 |
| p95 | 45.7581 | 46.3176 | 0.559547 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 6.07197e-05 | 5.99779e-05 | -7.41773e-07 |
| p25 | 6.26486e-05 | 6.13496e-05 | -1.29898e-06 |
| **median** | 6.69866e-05 | 6.51728e-05 | -1.8137e-06 |
| p75 | 6.88075e-05 | 6.82707e-05 | -5.36796e-07 |
| p95 | 7.09086e-05 | 7.10612e-05 | 1.52585e-07 |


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
Rollout index: 78
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0444232 | 0.0270213 |
| Boundary clearance | 0.0444232 | 0.0270213 |
| Final goal distance | 0.0549127 | 0.0664734 |
| Time to goal | 121 | 145 |
| Control-change RMS | 0.0480838 | 0.0468061 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 012 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 012 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 201
Rollout index: 12
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.802382 | 0.0422585 |
| Boundary clearance | 0.0382143 | 0.0422585 |
| Final goal distance | 0.060813 | 0.0449227 |
| Time to goal | 167 | 158 |
| Control-change RMS | 0.0454832 | 0.0465762 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 012 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 012 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 48
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.22143 | 0.0410907 |
| Boundary clearance | 0.036527 | 0.0451653 |
| Final goal distance | 0.0850609 | 0.0860062 |
| Time to goal | 163 | 154 |
| Control-change RMS | 0.0460255 | 0.0478316 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

Videos:
- [Run 012 | Fold 1 | Candidate advantage | Incumbent](../../videos/fold_1/candidate_advantage/Incumbent.mp4)
- [Run 012 | Fold 1 | Candidate advantage | Candidate](../../videos/fold_1/candidate_advantage/Candidate.mp4)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 201
Rollout index: 72
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0279198 | -0.0229138 |
| Boundary clearance | 0.0333646 | 0.028199 |
| Final goal distance | 0.0604621 | 0.0585269 |
| Time to goal | 151 | 140 |
| Control-change RMS | 0.047487 | 0.0479261 |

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
| Safety margin | -0.0568614 | -0.0149422 |
| Boundary clearance | -0.0568614 | 0.0398258 |
| Final goal distance | 0.0774631 | 0.0451276 |
| Time to goal | 148 | 144 |
| Control-change RMS | 0.0462325 | 0.0483917 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
