# Pending Candidate Proposal

- intended_run_id: run_006
- goal_version: 1
- incumbent_run: run_002
- created_at: 2026-10-15T15:19:51+02:00
# Candidate proposal: run_006 — penalize horizontal speed in the tracking loss to stop REN-driven rushing

## Reassessment (requested in feedback_0005)
Analysis of the archived validation rollouts (seeds 201-203, 240 rollouts per run) and training curves; scripts were read-only over archived validation data.

### What previous runs established (supported by evidence)
- Settling is solved structurally. Since run_001's stiffer stabilizing layer every mean-objective run settles 97-100% of rollouts (run_000: 21.7%); median settling 3.6 s (run_002).
- Inter-drone separation is solved by the pairwise weight 40 (run_002: zero collisions; maintained in run_003-run_005).
- The incumbent's remaining unsafe rollouts are 56/240, and their causes are concentrated: 30 rollouts clip the central pillar (box1; plus 5 box0, 8 box2), 23 cross the room boundary, only 2 involve floating obstacles. Pillar contacts are shallow (max 6 cm into the expanded box) and occur early in transit (median first violation at step 47, ~1.2 s). Boundary crossings occur at steps 81-93 (~2.1-2.3 s) while the drone is still 0.15-0.24 m from its goal, mostly on the high-y wall: they are arrival overshoots into the wall behind the targets, which sit only 0.10-0.14 m inside the y limit.
- The high transit speed is produced by the learned REN, not the stabilizer. Peak horizontal speed is 1.79 m/s median (run_002) and drones enter the last 0.30 m before their goal at 0.69 m/s median, 1.10 m/s p95. The prestabilizer alone would limit speed to roughly (kp_xy*e - max_tilt)/kd_xy, i.e. below 0.4 m/s at 2 m error; at 1.8 m/s its command is full braking, so the REN is overriding it. With ~1 m/s^2 of braking at 0.10 rad tilt, stopping from 1.1 m/s needs ~0.6 m, more than the 0.30 m left, consistent with the overshoots.
- Command roughness also tracks this: roll/pitch command-change RMS rose from 0.047 (run_000) to 0.073 (run_001/run_002), and roll/pitch commands are near their limits ~5.7% of the time (run_000: 1.3%).
- Previous levers did not change the rushing: run_003 (tilt cap 0.07 + 1.5x obstacle weights) kept peak speed (1.73 m/s) but weakened stabilizer braking, raising arrival speed (0.76 m/s) and doubling boundary-violating rollouts (23 -> 49). run_005 (lr 1e-4) plateaued early at a worse internal validation loss (538 vs 514) with rougher commands (0.117), so "under-optimization" is not supported. run_004 (exact CVaR) was clearly worse within the budget.

### Hypotheses (not yet established)
- The loss rewards rushing: the running state cost is dominated by position error (Q 222/240/311) while horizontal velocity is weighted 45, so getting close fast is cheap relative to arriving gently.
- Lower transit speed would give the REN more time and distance to bend around pillar corners and would reduce arrival overshoot into the walls.

## Behavioral issue
Remaining unsafe rollouts in the incumbent are pillar corner-clipping during fast transit and arrival overshoot into the room boundary; motion is less smooth than the baseline.

## Relevant feedback
feedback_0005: reassess; priorities remain reliable settling, safe clearance and smooth trajectories. feedback_0002: prefers smooth trajectories and comfortable margins over shorter settling; "happy to accept slightly slower arrivals if the drones follow smooth, well-separated arcs and still settle reliably." feedback_0003/0004: safe settling and obstacle safety still need improvement; floating-obstacle pass-through seen in hard case.

## Hypothesis
Tripling the horizontal-velocity weights in the state-tracking loss makes high transit speed costly, so the REN learns to stop overriding the stabilizer's braking. Expected chain: lower peak and arrival speed -> less overshoot past the goals into the walls (boundary violations) and more lateral room/time to route through the gate centers instead of clipping the central pillar -> smoother commands. The stabilizing layer and safety weights that made settling reliable and separation good are unchanged.

## Candidate change
config/candidate_config.yaml only, parent = run_002 (incumbent; configuration of commit f4ed65f). run_003/004/005 changes are not carried over.
- q_diag_per_entity vx, vy (indices 7, 8): 45 -> 135 (loss shaping only)
Unchanged: vz weight 70, position/attitude/rate weights, all loss-term weights, stabilizing gains, REN, mean objective, lr 3e-5, 7,200 s cap, early stopping disabled.

## Expected visible effect
Drones fly calmer, less rushed arcs through the gates, keep more distance from the central pillar, and brake into their targets without swinging past them toward the walls; arrivals slightly slower but settling still reliable.

## Expected diagnostics
Lower peak and arrival horizontal speed; fewer boundary-violating and box1-violating rollouts; higher safe-success rate; lower control-change RMS and smoothness cost; settling still ~100% with somewhat later median settling time; inter-drone clearance maintained.

## Possible regressions
- Settling may become too slow for the human's taste or some drones may not settle within 9 s.
- Slower drones spend longer near each other in the gates, which could reduce inter-drone clearance.
- The velocity penalty also acts during avoidance manoeuvres and could make detours less decisive, leaving pillar clipping unchanged.
- The loss definition changes, so mean_cost is not comparable with the incumbent.
