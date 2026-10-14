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
