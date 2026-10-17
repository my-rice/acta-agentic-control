# Pending Candidate Proposal

- intended_run_id: run_011
- goal_version: 1
- incumbent_run: run_010
- created_at: 2026-10-16T15:58:08+02:00
# Candidate proposal: run_011 — make vertical layering cheaper so crossing drones and hazards are passed with real altitude margin (from run_010)

## Behavioral issue
Remaining failures in the incumbent run_010 (12/240 unsafe; safe success 95%): drone-drone contacts (5 rollouts), floating-obstacle encounters (ell3: 2), shallow pillar entries (box0 3, box1 4) and 2 boundary events. The human asks to fix what remains rather than trade one metric for another.

## Relevant feedback
feedback_0010 (run_010, accepted): "the increased drone contacts and worse floating-obstacle encounters elsewhere remain concerning ... we keep trading metrics for another ... We should try to instead fix what remains. Please use this candidate as the new starting point and focus on those remaining failures, preserving the gains already achieved." A modest increase in effort is acceptable if it improves overall safety.
feedback_0009: reassess why improving one side creates failures elsewhere; safety before effort reductions.

## Evidence and analysis (supported by archived validation rollouts, code and configuration)
- Every drone-contact case in run_010 (5/5) and in run_007 (1/1) is the same event: drones 0 and 1 (same start side, opposite gates) crossing over at ~0.8 s near (-0.2, -0.5, 0.3), at a closing speed of ~2.7 m/s, with only 0.04-0.10 m vertical offset.
- At that closing speed the drones move ~6.8 cm per 25 ms step, while the pairwise barrier is active only in a 3 cm band (0.1125-0.1425 m); contact cases spend just 3-4 steps in the band. The barrier is barely sampled, which explains why raising its weight (run_009, run_010) did not remove contacts.
- The learned controller already separates crossing drones and hazards vertically: in run_010 drone1 dives to ~0.22 m (target 0.34) and passes under ell2 (z-span 0.38-0.56) in all 4 footprint passes; drone2 climbs to ~0.62 m (target 0.56) and passes over ell3 (z-span 0.27-0.45) in all 34; pairs 0/1 and 2/3 pass with median vertical offsets 0.20 and 0.22 m. Contacts are the low tail of this layering (pair 0/1 vertical offset p05 0.11 m).
- The ell3 encounters are drone0 at z ~0.39 (target 0.50) at ~1.8 s: it stays low under drone2 in the shared right gate and thereby sits inside ell3's altitude band.
- In the state-tracking loss, vertical position carries the largest weight (Q_z 311 vs Q_x 222, Q_y 240); a 0.13 m layering offset costs as much per step as a 0.15 m lateral offset, so the optimizer keeps vertical offsets as small as it can.
- Excluded explanations: overfitting (train/validation gap 3-4%, flat across runs), gate-partner lateral conflicts (partners farther apart at hit time), command saturation (confined to the first 0.5 s and not elevated before failures), and lack of REN authority (pre-squash corrections reach the bounds).

## Hypothesis
Not yet established: halving the vertical-position tracking weight (Q_z 311 -> 155) makes vertical layering cheap relative to lateral tracking, so the optimizer can widen the altitude separation it already uses: drones 0 and 1 cross with clearly more than the 0.14 m barrier distance between them, and drone0 can pick an altitude outside ell3's band instead of a compromise inside it. Final altitude remains held by the fixed z prestabilizer, the terminal tracking term and the settling behaviour, so settling should be preserved.

## Candidate change
config/candidate_config.yaml only, parent = run_010 (incumbent; commit e30217c configuration).
- q_diag_per_entity z (index 2): 311.11 -> 155.0 (loss shaping only; applies to running and terminal state tracking)
Unchanged: residual input scale 35 / clip 1.4, safety weights (pairwise 60, box 12000, ellipsoid 3300, bounds 3600), velocity weights, stabilizing gains, REN, mean objective, lr 3e-5, 7,200 s cap, early stopping disabled.

## Expected visible effect
In the crossover just after launch, drones 0 and 1 pass with a clear height difference instead of nearly touching; drones fly over or under the floating hazards with visible vertical clearance; pillar passage, settling and smoothness as in run_010.

## Expected diagnostics
Zero or fewer drone contacts and higher p05 inter-drone clearance (larger pair 0/1 vertical offset at crossover); fewer floating-obstacle encounters and smaller worst penetration; safe success >= 95%; settling 100% with similar median time; command effort similar or modestly higher.

## Possible regressions
- Weaker vertical tracking may slow or loosen final altitude convergence (later settling, small z offsets at the goal).
- Larger altitude excursions could approach the floor/ceiling bounds (z 0.106-0.769 for the drone centre) or other hazards at different heights.
- Extra climbing/descending may increase thrust effort and change pillar-passage timing.
