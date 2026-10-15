# Pending Candidate Proposal

- intended_run_id: run_007
- goal_version: 1
- incumbent_run: run_006
- created_at: 2026-10-15T17:54:33+02:00
# Candidate proposal: run_007 — amplify the REN's disturbance (IMC residual) input so it can correct scenario-driven drift toward obstacles

## Behavioral issue
Obstacle clearance in difficult scenarios. Incumbent run_006: 43/240 unsafe rollouts; boundary crossings are nearly gone (3), but central-pillar clipping persists (box1: 31 rollouts, shallow, early transit, median first violation step 48) and floating-obstacle encounters occur at the two central hazards (ell2 at (-0.18,-0.08,0.47): 4 rollouts; ell3 at (0.18,0.20,0.36): 6 rollouts; worst penetration 0.35-0.53 normalized), e.g. the purple drone in the hard case. Unsafe obstacle events concentrate on drone0 (blue, 23 rollouts) and drone3 (purple, 13).

## Relevant feedback
feedback_0006 (run_006, accepted): settles reliably, safe successes improved, lower effort welcome; "I still see a floating-obstacle collision in the hard-case video (purple vehicle) ... Please focus next on improving obstacle clearance, including the difficult cases, while preserving reliable settling and the safety gains already achieved."
feedback_0005: priorities remain reliable settling, safe clearance, smooth trajectories.

## Evidence and analysis (supported by archived validation rollouts and code)
- Every start-to-goal straight line crosses the pillar row near x = 0, between the central pillar and the two central hazards; drones pass the row through the gates (median |x| ~0.42) and fail on the inner, center-facing side.
- Failures are scenario-dependent and driven by early disturbances, not initial offsets: for obstacle-unsafe vs safe rollouts, the summed early (first 1.5 s) velocity disturbance is shifted toward the center (drone0: -0.64 sd in x, +0.45 sd in y; drone3: +0.85 sd in x, -0.68 sd in y), while initial-position shifts are below 0.25 sd.
- The REN's only feedback input is the IMC residual x_real - x_prediction (src/jax_rollout.py controller_feedback_signal). Because the prediction is a one-step MJX step from the same real state, after t=0 this residual equals the injected qvel disturbance (std 0.012 m/s in x/y, 0.006 in z), and at t=0 the initial-state offset (position std ~0.01 m). With imc_residual scale 1.0 these inputs are ~0.01 in magnitude, against a REN initialized with std_ini_param 0.003 and trained at lr 3e-5.
- The prestabilizer pulls each drone toward its goal along the straight line, i.e. toward the center, so it does not undo a disturbance-induced drift toward the central obstacles.

## Hypothesis
Not yet established: because the gradient on the REN's input weights scales with input magnitude, the REN has learned mostly a scenario-independent feedforward route (via its sp(t) signal and internal state) and responds only weakly to the disturbances that make a scenario hard. Scaling the residual input makes disturbance information enter the REN at O(0.1-1) magnitude, allowing it to learn disturbance-dependent lateral corrections that keep drifting drones on the safe side of the gate.

## Candidate change
config/candidate_config.yaml only, parent = run_006 (incumbent; commit 88215d6 configuration).
- controller_input_scales.imc_residual: 1.0 -> 25.0 (residual velocity inputs ~0.3 std, mostly inside the unchanged controller_input_clip of 1.0)
Unchanged: controller_input_clip 1.0, block clips, REN size/initialization/output shaping, all loss weights including the velocity weights from run_006, stabilizing gains, mean objective, lr 3e-5, 7,200 s cap, early stopping disabled.

## Expected visible effect
In difficult scenarios drones that get pushed toward the center are steered back to the middle of their gate, so fewer clip the central pillar or pass through the central floating hazards; typical rollouts look like the incumbent (calm arrivals, reliable settling, good separation).

## Expected diagnostics
Fewer box1 and ell2/ell3 violating rollouts and smaller worst penetrations; higher safe-success rate; weaker association between early disturbances and obstacle failures; settling ~100% and inter-drone clearance maintained.

## Possible regressions
- Stronger reaction to per-step white-noise disturbances could make commands jittery (higher control-change RMS, less smooth motion).
- Larger REN inputs could destabilize training or the learned closed loop, or saturate the input clip on rare large disturbances.
- If the REN mainly needs position awareness rather than disturbance awareness (which this controller family does not provide), obstacle failures may be unchanged.
