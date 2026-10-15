# Pending Candidate Proposal

- intended_run_id: run_008
- goal_version: 1
- incumbent_run: run_007
- created_at: 2026-10-15T20:10:18+02:00
# Candidate proposal: run_008 — stronger disturbance responsiveness for the hardest encounters (refinement of run_007)

## Behavioral issue
Difficult obstacle encounters. Incumbent run_007: safe success 95% (run_006: 82%), settling 100% with median 3.4 s, smoother commands. Remaining unsafe rollouts 12/240: central pillar clipping (box1: 8, box0: 2; shallow, max 4.7 cm, early transit, median first violation step 44), one deep floating-obstacle pass (ell2, normalized depth 0.68; the purple drone in the hard case), one boundary event; report also shows 0.008 mean collision samples.

## Relevant feedback
feedback_0007 (run_007, accepted): "the purple drone still passes through a floating obstacle in the hard case. Please preserve the current settling performance and smoothness while improving safety in these difficult encounters. A modest increase in control effort is acceptable if it improves clearance, but I don't want a large increase."
feedback_0006: improve obstacle clearance including difficult cases while preserving settling and safety gains.

## Evidence and analysis (supported by archived validation rollouts)
- run_007 tested the hypothesis from run_006's analysis: scaling the REN's IMC-residual (disturbance) input from 1 to 25 cut unsafe rollouts from 43 to 12 (box1 31 -> 8; ell2/ell3 10 -> 1; boundary 3 -> 1) without hurting settling (100%, 3.4 s) and with lower command-change RMS (0.072 -> 0.066). Median command effort rose modestly (43.7 -> 47.3).
- The remaining obstacle failures are still associated with stronger-than-usual early disturbances toward the center: for drone0 the unsafe rollouts' summed early disturbance is shifted -1.08 sd in x and +0.91 sd in y; for drone1/drone2 about -1.1 to -2.0 sd in y (small counts: 2-4 rollouts per drone). Initial-state shifts are mixed and smaller.
- With scale 25 the per-step residual inputs have std ~0.3 (velocity disturbance std 0.012 m/s), well inside the global input clip of 1.0.

## Hypothesis
Not yet established: the REN's disturbance response is now useful but still too weak for the largest disturbance sequences, so those scenarios still drift onto the inner edge of the gate. Doubling the residual input scale again (25 -> 50) strengthens the learned disturbance-dependent correction. To keep the signal from being clipped (at scale 50 the per-step inputs have std ~0.6, so a clip of 1.0 would cut ~10% of entries), the global controller-input clip is raised to 2.0, which keeps the clipping threshold at about the same number of standard deviations (~3.3) as in run_007.

## Candidate change
config/candidate_config.yaml only, parent = run_007 (incumbent; commit 1ec2c18 configuration).
- controller_input_scales.imc_residual: 25 -> 50
- controller_input_clip: 1.0 -> 2.0 (keeps the relative clipping level of run_007)
Unchanged: velocity weights 135, pairwise weight 40, obstacle and boundary weights, stabilizing gains, REN size/initialization/output shaping, mean objective, lr 3e-5, 7,200 s cap, early stopping disabled.

## Expected visible effect
In the hardest scenarios, including the purple-drone hard case, drones pushed toward the center are corrected earlier and pass through the middle of their gate, clear of the central pillar and floating hazards; typical rollouts unchanged (calm arrivals, reliable settling, smooth motion).

## Expected diagnostics
Fewer pillar-clipping and floating-obstacle rollouts, smaller worst penetrations, safe success above 95%; settling 100% with similar median time; control effort up at most modestly; control-change RMS similar.

## Possible regressions
- Stronger reaction to per-step white-noise disturbances may increase command jitter and control effort beyond a modest amount.
- The REN may over-correct, creating new contacts on the outer side of the gates (box0/box2) or reducing inter-drone clearance.
- Larger inputs could destabilize training; gains may saturate (little change vs run_007).
