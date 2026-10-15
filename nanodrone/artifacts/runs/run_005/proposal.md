# Pending Candidate Proposal

- intended_run_id: run_005
- goal_version: 1
- incumbent_run: run_002
- created_at: 2026-10-15T13:00:34+02:00
# Candidate proposal: run_005 — faster optimization of the run_002 incumbent within the fixed budget

## Behavioral issue
Safe settling and overall obstacle safety. With run_002 (incumbent) settling is reliable and collisions are zero, but safe success is 0.77: box-obstacle violations 0.42 samples per rollout, occasional deep floating-obstacle pass-throughs (worst ellipsoid penetration 0.24; the purple drone in the hard case).

## Relevant feedback
feedback_0004 (run_004, rejected): within the budget CVaR was clearly worse (slower, less reliable settling, fewer safe successes); "Perhaps this approach needs more training time to work well, but that's only a hypothesis"; "we need to improve safe settling and overall obstacle safety."
feedback_0003 (run_003, tie): floating-obstacle pass-through present for both controllers; smoothness gains welcome.
feedback_0002 (run_002, accepted): obstacle clearance still needs attention; smooth trajectories and comfortable margins preferred over shorter settling.

## Hypothesis
The incumbent is under-optimized rather than limited by its loss design. Its internal validation loss was still falling when the 7,200 s budget ended (531.7 at epoch 200, 517.5 at epoch 325, 516.2 at the final epoch 332), with no plateau, at a learning rate of 3e-5. The remaining safety failures are rollouts where the REN has not yet learned the detour around a pillar or floating obstacle; this is exactly the slow tail of optimization progress. run_003 (larger obstacle weights) and run_004 (CVaR, one update per full pass) both changed what is optimized without increasing how far optimization gets in the budget, and run_004 visibly suffered from fewer updates. Raising the Adam step size to 1e-4 (about 3.3x) should let the same objective converge further in the same fixed time, reducing obstacle violations and improving safe success while keeping the run_002 behaviour that the human accepted. Global-norm gradient clipping at 1.0 is retained to guard against unstable steps.

## Candidate change
config/candidate_config.yaml only, parent = run_002 (incumbent; configuration of commit f4ed65f). run_003 and run_004 changes are not carried over (tie and reject).
- learning_rate: 3e-5 -> 1e-4
Everything else unchanged: mean objective, stabilizing-layer gains, loss weights (pairwise 40, box 8000, ellipsoid 2200), REN, batching, grad_clip_norm 1.0, 7,200 s cap, early stopping disabled.

## Expected visible effect
Same reliable arrival and holding and drone separation as the incumbent, with fewer drones clipping pillars or passing through floating obstacles.

## Expected diagnostics
Lower internal validation loss at the selected checkpoint; fewer box-obstacle and ellipsoid violations, smaller worst penetrations, higher safe-success rate; settled fraction and settling time similar to run_002; inter-drone clearance maintained.

## Possible regressions
- A larger step size may make training noisier or unstable (loss spikes), so the best checkpoint could be worse than the incumbent.
- Faster optimization of the same loss could also trade settling time or smoothness for obstacle terms in ways the human dislikes.
- Results remain from a single training seed, so part of any difference may be optimization noise.
