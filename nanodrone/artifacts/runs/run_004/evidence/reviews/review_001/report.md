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
| Benchmark score | 614.747 | 961.749 |
| Mean rollout cost | 514.27 | 776.305 |
| Mean collisions | 0 | 0 |
| Mean obstacle violations | 0.0208333 | 0.0333333 |
| Mean box-obstacle violations | 0.420833 | 0.695833 |
| Worst obstacle penetration | 0.23576 | 0.156447 |
| Worst box penetration | 0.0556821 | 0.0764414 |

## Aggregate Behavior

### Safe success rate

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | NA | NA | NA |
| p25 | NA | NA | NA |
| **median** | 0.766667 | 0.491667 | -0.275 |
| p75 | NA | NA | NA |
| p95 | NA | NA | NA |

### Safety margin

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0447327 | -0.0453736 | -0.000640919 |
| p25 | 0.000759956 | -0.0105675 | -0.0113275 |
| **median** | 0.0227537 | 0.0156955 | -0.00705815 |
| p75 | 0.0384712 | 0.0284919 | -0.00997932 |
| p95 | 0.0470946 | 0.0382776 | -0.008817 |

### Minimum inter-drone clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0340746 | 0.0434783 | 0.00940372 |
| p25 | 0.0573495 | 0.0679139 | 0.0105644 |
| **median** | 0.0746079 | 0.104642 | 0.0300337 |
| p75 | 0.0923498 | 0.13291 | 0.0405597 |
| p95 | 0.1284 | 0.163783 | 0.0353831 |

### Obstacle clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0296488 | -0.0359846 | -0.00633586 |
| p25 | 0.00923667 | 0.0199286 | 0.0106919 |
| **median** | 0.0334537 | 0.0501469 | 0.0166932 |
| p75 | 0.0542544 | 0.0783056 | 0.0240513 |
| p95 | 0.079802 | 0.106838 | 0.0270362 |

### Boundary clearance

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | -0.0194321 | -0.0368773 | -0.0174453 |
| p25 | 0.0280176 | 0.00512026 | -0.0228974 |
| **median** | 0.0386014 | 0.0219604 | -0.016641 |
| p75 | 0.0445892 | 0.0316893 | -0.0129 |
| p95 | 0.050885 | 0.0391946 | -0.0116904 |

### Settling time

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 120 | 188.95 | 68.95 |
| p25 | 137 | 273.75 | 136.75 |
| **median** | 144 | 324.5 | 180.5 |
| p75 | 152 | 360 | 208 |
| p95 | 169 | 360 | 191 |

### Final position error

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0325946 | 0.0584014 | 0.0258068 |
| p25 | 0.0427544 | 0.0820204 | 0.039266 |
| **median** | 0.0524637 | 0.10051 | 0.048046 |
| p75 | 0.0622949 | 0.120356 | 0.0580612 |
| p95 | 0.0774524 | 0.158586 | 0.0811338 |

### Tracking RMSE

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.640484 | 0.80257 | 0.162086 |
| p25 | 0.646638 | 0.815451 | 0.168813 |
| **median** | 0.65259 | 0.825061 | 0.172471 |
| p75 | 0.657837 | 0.833005 | 0.175168 |
| p95 | 0.667342 | 0.844866 | 0.177524 |

### Control effort

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 60.5653 | 6.77078 | -53.7946 |
| p25 | 60.9975 | 7.04284 | -53.9547 |
| **median** | 61.3376 | 7.21529 | -54.1223 |
| p75 | 61.6172 | 7.38112 | -54.2361 |
| p95 | 62.0213 | 7.74708 | -54.2742 |

### Control smoothness cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 71.1927 | 6.98428 | -64.2084 |
| p25 | 72.1329 | 7.10962 | -65.0233 |
| **median** | 72.6924 | 7.21353 | -65.4789 |
| p75 | 73.3234 | 7.33074 | -65.9926 |
| p95 | 74.2417 | 7.50998 | -66.7317 |

### Actuator saturation

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0269097 | 0 | -0.0269097 |
| p25 | 0.0274306 | 0 | -0.0274306 |
| **median** | 0.0277778 | 0 | -0.0277778 |
| p75 | 0.028125 | 0.000173611 | -0.0279514 |
| p95 | 0.0288194 | 0.000868056 | -0.0279514 |

### Rollout cost

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 482.455 | 716.6 | 234.145 |
| p25 | 495.106 | 742.915 | 247.809 |
| **median** | 507.77 | 762.906 | 255.136 |
| p75 | 524.203 | 795.041 | 270.838 |
| p95 | 572.965 | 872.669 | 299.705 |


## Inference Timing Appendix

Timing mode: closed-loop MJX rollout; warm-up excluded.
Timing repeats: 10

### Seconds per rollout

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 0.0223387 | 0.0220279 | -0.000310792 |
| p25 | 0.0232174 | 0.0226476 | -0.000569785 |
| **median** | 0.0239057 | 0.0234032 | -0.000502482 |
| p75 | 0.0246345 | 0.0237436 | -0.000890844 |
| p95 | 0.0247956 | 0.024144 | -0.000651555 |

### Validation-set seconds

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 5.36129 | 5.2867 | -0.0745901 |
| p25 | 5.57217 | 5.43542 | -0.136748 |
| **median** | 5.73736 | 5.61677 | -0.120596 |
| p75 | 5.91228 | 5.69847 | -0.213803 |
| p95 | 5.95094 | 5.79457 | -0.156373 |

### Rollouts per second

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 40.3298 | 41.4216 | 1.09175 |
| p25 | 40.5953 | 42.1166 | 1.52129 |
| **median** | 41.8373 | 42.7333 | 0.895951 |
| p75 | 43.0739 | 44.1554 | 1.08155 |
| p95 | 44.7993 | 45.4127 | 0.613471 |

### Seconds per rollout step

| Quantile | Incumbent | Candidate | Change |
| --- | ---: | ---: | ---: |
| p05 | 6.20519e-05 | 6.11886e-05 | -8.63312e-07 |
| p25 | 6.44927e-05 | 6.29099e-05 | -1.58274e-06 |
| **median** | 6.64046e-05 | 6.50089e-05 | -1.39578e-06 |
| p75 | 6.84291e-05 | 6.59545e-05 | -2.47457e-06 |
| p95 | 6.88767e-05 | 6.70668e-05 | -1.80988e-06 |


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
Rollout index: 64
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | 0.0369095 | 0.0112594 |
| Boundary clearance | 0.0369095 | 0.0112594 |
| Final goal distance | 0.0371254 | 0.1169 |
| Time to goal | 141 | 221 |
| Control-change RMS | 0.0552665 | 0.00984755 |

Plots:
- [trajectory_3d](../../plots/fold_1/representative/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/representative/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/representative/settling_distance_aggregate.png)

Videos:
- [Run 004 | Fold 1 | Representative | Incumbent](../../videos/fold_1/representative/Incumbent.mp4)
- [Run 004 | Fold 1 | Representative | Candidate](../../videos/fold_1/representative/Candidate.mp4)

### Hard Case

Category: hard_case
Fold: fold_1
Validation seed: 202
Rollout index: 67
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.543904 | -0.00105926 |
| Boundary clearance | 0.0206997 | 0.00709211 |
| Final goal distance | 0.0401231 | 0.126351 |
| Time to goal | 149 | 179 |
| Control-change RMS | 0.0537901 | 0.00976533 |

Plots:
- [trajectory_3d](../../plots/fold_1/hard_case/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/hard_case/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/hard_case/settling_distance_aggregate.png)

Videos:
- [Run 004 | Fold 1 | Hard case | Incumbent](../../videos/fold_1/hard_case/Incumbent.mp4)
- [Run 004 | Fold 1 | Hard case | Candidate](../../videos/fold_1/hard_case/Candidate.mp4)

### Candidate Advantage

Category: candidate_advantage
Fold: fold_1
Validation seed: 201
Rollout index: 50
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.163377 | 0.0334976 |
| Boundary clearance | 0.0424394 | 0.0334976 |
| Final goal distance | 0.0456556 | 0.10581 |
| Time to goal | 151 | 196 |
| Control-change RMS | 0.0549764 | 0.00987125 |

Plots:
- [trajectory_3d](../../plots/fold_1/candidate_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/candidate_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/candidate_advantage/settling_distance_aggregate.png)

### Incumbent Advantage

Category: incumbent_advantage
Fold: fold_1
Validation seed: 202
Rollout index: 22
Video status: complete

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.0103002 | -0.366592 |
| Boundary clearance | 0.0480878 | 0.0124605 |
| Final goal distance | 0.0540928 | 0.145556 |
| Time to goal | 159 | 198 |
| Control-change RMS | 0.0542522 | 0.00980937 |

Plots:
- [trajectory_3d](../../plots/fold_1/incumbent_advantage/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/incumbent_advantage/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/incumbent_advantage/settling_distance_aggregate.png)

Videos:
- [Run 004 | Fold 1 | Incumbent advantage | Incumbent](../../videos/fold_1/incumbent_advantage/Incumbent.mp4)
- [Run 004 | Fold 1 | Incumbent advantage | Candidate](../../videos/fold_1/incumbent_advantage/Candidate.mp4)

### Safety Or Feedback Focus

Category: safety_or_feedback_focus
Fold: fold_1
Validation seed: 203
Rollout index: 65
Video status: skipped

| Metric | Incumbent | Candidate |
| --- | ---: | ---: |
| Safety margin | -0.11374 | 0.0154987 |
| Boundary clearance | -0.11374 | 0.0262411 |
| Final goal distance | 0.0381479 | 0.134457 |
| Time to goal | 159 | 209 |
| Control-change RMS | 0.0547142 | 0.00978218 |

Plots:
- [trajectory_3d](../../plots/fold_1/safety_or_feedback_focus/trajectory_3d.png)
- [settling_time_per_drone](../../plots/fold_1/safety_or_feedback_focus/settling_time_per_drone.png)
- [settling_distance_aggregate](../../plots/fold_1/safety_or_feedback_focus/settling_distance_aggregate.png)


## Feedback Question

Candidate and Incumbent were evaluated under the same goal version using paired validation examples with matching initial states and disturbances.

Which option do you prefer: candidate, incumbent, mixed, similar, or difficult to judge?

Describe visible behavior and preferences in natural language; include evidence IDs or times only if useful. Say which controller you prefer on relevant behavioral axes, whether priorities or trade-offs should change, and whether additional evidence is needed.
