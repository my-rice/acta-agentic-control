# Qualitative Search Journal

Compact research log for qualitative controller search. Entries use bold Changed, Hypothesis, Result, Feedback, Decision, and Next labels, with artifact links kept to the evidence needed for review.

<!-- event:baseline_initialization_run_000 -->

## run_000 - baseline initialization

- **Changed:** Promoted run_000 as the initial incumbent for goal version 1.
- **Hypothesis:** The baseline gives the first qualitative reference for visible controller behavior.
- **Result:** Guardrails passed; validation benchmark=27957.88616461754, mean cost=841.8363444010416.
- **Feedback:** Pending baseline feedback. Evidence: run=artifacts/runs/run_000/run.json, guardrails=artifacts/runs/run_000/guardrails.json.
- **Decision:** Baseline promotion recorded as feedback_0000.
- **Next:** Package baseline evidence and collect baseline feedback before preparing run_001.

<!-- event:baseline_feedback_feedback_0000 -->

## run_000 - baseline feedback

- **Changed:** Recorded baseline feedback for run_000 under goal version 1.
- **Hypothesis:** Human baseline feedback establishes the initial behavioral priorities for candidate search.
- **Result:** Baseline incumbent remains run_000.
- **Feedback:** feedback_0000. Evidence: structured=artifacts/runs/run_000/feedback.json, raw=artifacts/runs/run_000/feedback_raw.md, report=artifacts/runs/run_000/evidence/report.md.
- **Decision:** Keep the baseline as incumbent unless the feedback requests a goal update.
- **Next:** Resolve any requested goal update before preparing the first candidate; otherwise continue with candidate proposals.

<!-- event:decision_feedback_0001 -->

## run_001 - decision

- **Changed:** config/candidate_config.yaml only: - roll_kp, pitch_kp: 8e-5 -> 4e-4; roll_kd, pitch_kd: 2e-5 -> 1.6e-4; yaw_rate_kp: 4e-6 -> 5e-5 - pre_stab_kp_xy: 0.014 -> 0.08; pre_stab_kd_xy: 0.06 -> 0.16; pre_stab_max_tilt: 0.04 -> 0.10; pre_stab_kp_yaw: 0.5 -> 0.7 - loss_weights.box_obstacle_running: 4000 -> 8000 Unchanged: z-axis prestabilizer gains and thrust clip, REN dimensions/initialization/output shaping, other loss weights and Q diagonal, mean objective, optimizer and batching, 7,200 s cap, early stopping disabled.
- **Hypothesis:** The fixed-form stabilizing layer is too weak and too poorly damped to hold position, so terminal regulation is left to the small REN correction (output_amplification 0.02), which produces the observed wandering around the targets. - Attitude mixer: roll/pitch kp=8e-5, kd=2e-5 with the MJCF inertia Ixx=Iyy=2.3951e-5 gives a ~1.8 rad/s inner loop with damping ratio ~0.23 (strongly under-damped). - Position prestabilizer: kp_xy=0.014, kd_xy=0.06, max_tilt=0.04 rad gives a ~0.37 rad/s outer loop and at most ~0.4 m/s^2 of lateral correction, slow relative to the 9 s horizon. Raising these to the base system configuration's reference values (inner ~4.1 rad/s, damping ~0.8; outer ~0.9 rad/s, damping ~0.9; 0.10 rad tilt authority) should make arriving and holding a property of the stabilizing layer, freeing the REN for transit behavior. Because a stronger pull toward the goal also pulls harder along direct start-to-goal lines, which cross the pillar row, the box-obstacle penalty is raised in the same candidate so the learned correction keeps the incentive to route through the gates.
- **Result:** Goal v1; previous incumbent=run_000; post-decision incumbent=run_001. Evidence: ids=ev_run_001_f1_r36_representative, ev_run_001_f1_r70_hard_case, ev_run_001_f1_r22_candidate_advantage, ev_run_001_f1_r50_incumbent_advantage, ev_run_001_f1_r58_safety_or_feedback_focus; report=artifacts/runs/run_001/evidence/report.md, manifest=artifacts/runs/run_001/evidence/manifest.json.
- **Feedback:** feedback_0001; observations=Candidate settles in almost 100% of the cases and lowers the settling time.; Candidate is considerably better on obstacle violations; over half of the settled cases are safe.; In several Candidate videos drones collide, notably the purple and orange ones.; Candidate inter-drone clearance is worse than the Incumbent's.; The human would in general like safer driving.; axes=settling: candidate (strong); obstacle_clearance: candidate (strong); inter_drone_clearance: incumbent (medium); structured=artifacts/runs/run_001/feedback.json, raw=artifacts/runs/run_001/feedback_raw.md.
- **Decision:** accept; goal_changed=False; agent_interpretations=["Overall judgment inferred as candidate_better: the human describes the Candidate as considerably better on settling (the main problem in feedback_0000) and on obstacle violations, with inter-drone clearance as the regression; the human asked the agent to infer the decision.", "'Safer driving' is a preference on how to pursue the existing safety_margin goal, not a change of what the goals are; per the human's clarification no goal update is recorded. It steers the next proposal toward inter-drone separation while preserving settling."]; goal_updates=[].
- **Next:** run_001 is the incumbent parent for the next candidate unless the campaign is stopped.

<!-- event:decision_feedback_0002 -->

## run_002 - decision

- **Changed:** config/candidate_config.yaml only, parent = run_001 (incumbent, commit 5411ab1 configuration): - loss_weights.pairwise_distance_barrier_running: 4.0 -> 40.0 Everything else unchanged (stabilizing-layer gains, box weight 8000, other loss weights, REN, mean objective, optimizer, 7,200 s cap, early stopping disabled).
- **Hypothesis:** The only training signal for inter-drone separation is the pairwise_distance_barrier term, which is both narrow and weak relative to the other safety terms. It is active only when two drones are closer than min_dist + collision_security_margin = 0.1425 m (a 3 cm band beyond the 0.1125 m collision distance), and inside that band contributes about 4 x (50-70) per step, while obstacle terms carry weights of 2200-8000. With run_001's stiffer stabilizing layer the drones cross the room faster, spend fewer steps inside the band, and the averaged running loss barely registers a near miss; the optimizer therefore traded inter-drone clearance for settling and obstacle avoidance. Raising the barrier weight by an order of magnitude should make near misses costly enough for the REN to learn earlier lateral/vertical deconfliction in the gate crossings, without touching the stabilizing layer that produced the accepted settling behavior.
- **Result:** Goal v1; previous incumbent=run_001; post-decision incumbent=run_002. Evidence: ids=ev_run_002_f1_r12_representative, ev_run_002_f1_r70_hard_case, ev_run_002_f1_r50_candidate_advantage, ev_run_002_f1_r67_incumbent_advantage, ev_run_002_f1_r58_safety_or_feedback_focus; report=artifacts/runs/run_002/evidence/report.md, manifest=artifacts/runs/run_002/evidence/manifest.json.
- **Feedback:** feedback_0002; observations=The candidate is good.; General settling remains reliable.; Separation between drones has improved.; The safe-success rate is higher.; Obstacle clearance still needs attention.; Now that settling is working well, the human would prioritize smoother trajectories and more comfortable safety margins over reductions in settling time.; The human is happy to accept slightly slower arrivals if the drones follow smooth, well-separated arcs and still settle reliably.; axes=settling: none (medium); inter_drone_clearance: candidate (medium); safe_success: candidate (medium); structured=artifacts/runs/run_002/feedback.json, raw=artifacts/runs/run_002/feedback_raw.md.
- **Decision:** accept; goal_changed=False; agent_interpretations=["Overall judgment inferred as candidate_better from 'The candidate is good' and the listed improvements.", "The stated preference (smoother trajectories and comfortable safety margins over shorter settling time; slightly slower arrivals acceptable) is guidance for the next proposals; per the human's explicit instruction, no goal update is recorded."]; goal_updates=[].
- **Next:** run_002 is the incumbent parent for the next candidate unless the campaign is stopped.

<!-- event:decision_feedback_0003 -->

## run_003 - decision

- **Changed:** config/candidate_config.yaml only, parent = run_002 (incumbent): - pre_stab_max_tilt: 0.10 -> 0.07 - loss_weights.box_obstacle_running: 8000 -> 12000 - loss_weights.ellipsoid_obstacle_running: 2200 -> 3300 Unchanged: attitude-mixer gains, position kp/kd, z and yaw prestabilizer settings, pairwise barrier weight 40, boundary weight, state weights, REN, mean objective, optimizer, 7,200 s cap, early stopping disabled.
- **Hypothesis:** Since run_001 the position prestabilizer drives every drone toward its target along the straight start-to-goal direction with up to 0.10 rad of tilt; at the transit distances (~1.5-2.3 m) its tilt command is saturated for most of the crossing. The REN must bend these fast, saturated straight lines around pillars and ellipsoids, which produces sharp corrections and small margins. Lowering the transit tilt cap reduces transit speed and the strength of the straight-line pull, so the same REN correction produces wider, smoother arcs. Near the goal the cap is inactive (0.08 x 0.12 m error = ~0.01 rad), so the well-damped terminal holding that made settling reliable is preserved. Raising the obstacle penalties in the same proportion strengthens the smooth repulsive field around pillars and ellipsoids, so the extra time in transit is used to keep larger clearance instead of brushing obstacles.
- **Result:** Goal v1; previous incumbent=run_002; post-decision incumbent=run_002. Evidence: ids=ev_run_003_f1_r54_representative, ev_run_003_f1_r67_hard_case, ev_run_003_f1_r35_candidate_advantage, ev_run_003_f1_r71_incumbent_advantage, ev_run_003_f1_r58_safety_or_feedback_focus; report=artifacts/runs/run_003/evidence/report.md, manifest=artifacts/runs/run_003/evidence/manifest.json.
- **Feedback:** feedback_0003; observations=Some metrics improve slightly, such as smoothness, which is good.; In general there are fewer safe successes with the Candidate.; Drones occasionally still pass through the floating obstacles; in the hard case it was the purple drone.; The human checked the Incumbent and the same pass-through happened there.; Likely a tie: no significant improvement, but some directions were promising.; There is still work to do; the agent should reason on the next steps.; axes=smoothness: candidate (weak); safe_success: incumbent (weak); obstacle_clearance: none (weak); structured=artifacts/runs/run_003/feedback.json, raw=artifacts/runs/run_003/feedback_raw.md.
- **Decision:** mixed; goal_changed=False; agent_interpretations=["Overall judgment recorded as similar (tie) from the human's statement 'This is thus likely a tie'.", "'Some directions were promising' is not an explicit authorization to use run_003 as the next parent; the incumbent run_002 remains the parent.", "Floating-obstacle (ellipsoid) pass-through is present in both controllers and is the remaining visible safety issue."]; goal_updates=[].
- **Next:** Keep run_002 as incumbent and prepare a new candidate from that parent.
