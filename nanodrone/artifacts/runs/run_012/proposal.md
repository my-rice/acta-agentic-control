# Pending Candidate Proposal

- intended_run_id: run_012
- goal_version: 1
- incumbent_run: run_010
- created_at: 2026-10-17T10:43:56+02:00
# Candidate proposal: run_012 — train the incumbent design on its failure tail: exact CVaR (alpha 0.4) with a learning rate sized for full-design updates

## Behavioral issue
The incumbent run_010 is unsafe in 12/240 validation rollouts (pair 5, pillars 7, floating obstacle 2, boundary 2; safe success 95%). Over the last five candidates (run_007-run_011) the unsafe count stayed between 12 and 26 while the failures moved between causes. The human asks for a substantive, coherent change that improves overall safety instead of relocating failures, while preserving reliable settling and reasonably smooth trajectories; a modest effort increase is acceptable.

## Relevant feedback
feedback_0011 (run_011, rejected): contacts eliminated but safe success not improved and obstacle encounters remain; "The recent candidates keep exchanging one safety problem for another ... propose a more substantive, bold, coherent change within the tuning policy, rather than another small adjustment of the same weights."
feedback_0010: fix what remains; preserve gains; modest effort increase acceptable.
feedback_0004 (run_004, rejected CVaR): worse settling and safe success within the budget; "Perhaps this approach needs more training time to work well, but that's only a hypothesis."

## Evidence and analysis
Supported by archived validation rollouts and training records:
1. Failures are tail events of the training objective. In run_010 and run_011 the unsafe rollouts sit at the 97th percentile of rollout cost (median) and none below the 60th-66th percentile; in run_010, 92% are in the costliest quarter. In earlier runs (run_002, run_006) unsafe rollouts reached down to the 2nd-25th percentile; tuning has moved them into the tail.
2. Under the mean objective each of these ~5% failing scenarios carries 1/512 of the gradient, and the costs of unsafe vs safe rollouts differ by only ~7-17%. Reweighting safety terms changes the trade-off for the 95% typical rollouts and shifts which tail cases fail: unsafe counts 12 (run_007), 16 (run_008), 26 (run_009), 12 (run_010), 13 (run_011), with causes moving between boundary, central pillar, pair contacts and floating obstacles.
3. Excluded mechanisms (previous reassessments): overfitting (train/validation gap 3-4%, flat), command saturation (confined to the first 0.5 s), insufficient REN authority, and lack of training progress in mean runs (internal validation flattens by the final quarter: run_010 633 -> 631).
4. run_004's CVaR result is explained by its training budget, not by the objective. The exact CVaR performs one controller update per full 512-scenario pass: run_004 completed 233 optimizer updates against 9,400-11,300 for every mean-objective run (40-50x fewer) at the same learning rate of 3e-5. Its best checkpoint was its last epoch, and its internal validation loss was still falling steeply (2777 -> 1545 -> 872 -> 829 by quarters), with 61 rollouts unsettled.

Remains hypothetical:
- That a learning rate scaled to the exact full-design gradient lets CVaR converge within the 7,200 s budget. With Adam, parameter movement per update is roughly the learning rate; 233 x 1e-3 ~ 0.23 is comparable to ~10,500 x 3e-5 ~ 0.32 for the mean runs, and full-design CVaR gradients are noise-free, which tolerates larger steps than the 16-rollout microbatch gradients that made run_005 (lr 1e-4) worse.
- That optimizing the worst 40% concentrates learning on the failing scenarios without degrading the typical case enough to hurt settling.

## Hypothesis
The persistent ~5% failures are not a weight-balance problem but a weighting-of-scenarios problem: the mean objective is nearly indifferent to a handful of tail rollouts, so any safety-weight change re-optimizes the typical case and moves the tail around. Training the same, already-good design (run_010's stabilizer, disturbance input scaling, safety and velocity weights) on the conditional mean of the costliest 40% of design scenarios puts the full gradient on the scenarios that contain the failures, so the controller must make them safe rather than trade them; alpha = 0.4 is chosen so the tail covers every failure percentile observed in run_010/run_011 (>= 60th) while still including a large share of ordinary rollouts, which carry the settling behaviour. Raising the learning rate from 3e-5 to 1e-3 sizes the step for one exact update per full pass, addressing the documented cause of run_004's under-training.

## Candidate change
config/candidate_config.yaml only, parent = run_010 (incumbent; commit e30217c configuration). run_011 (rejected) is not carried over.
- objective: mean -> cvar (exact full-design CVaR, existing implementation)
- cvar_alpha: 0.25 -> 0.40
- learning_rate: 3e-5 -> 1e-3
Unchanged: all controller gains, REN, residual input scale 35 / clip 1.4, all loss weights and state weights, batching (memory only for exact CVaR), grad_clip_norm 1.0, 7,200 s cap, early stopping disabled.

## Expected visible effect
The difficult scenarios (pre-gate crossovers, central pillar corners, central floating hazards, arrivals near the walls) are flown with margin, while typical rollouts look like run_010: reliable arrival and holding, smooth paths.

## Expected diagnostics
Fewer unsafe rollouts across all causes simultaneously (target: below run_010's 12) and higher safe success; improved lower-tail (p05) safety margins; upper cost quantiles reduced; settling 100% with median time similar to run_010; effort similar or modestly higher. Training record: internal validation (CVaR) flattening well before the budget ends.

## Possible regressions
- If 1e-3 is too large for the REN parameters, training may be unstable or oscillate; if too small, CVaR may again be under-trained (as run_004), with unsettled rollouts.
- Tail focus can let the cheapest 60% of rollouts drift (later settling, less precise holding, rougher motion).
- Effort may rise more than modestly if the tail is made safe by more aggressive corrections.
- Single training seed: a failure of this candidate would not fully separate learning-rate effects from objective effects.
