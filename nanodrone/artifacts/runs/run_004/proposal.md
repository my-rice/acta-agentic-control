# Pending Candidate Proposal

- intended_run_id: run_004
- goal_version: 1
- incumbent_run: run_002
- created_at: 2026-10-15T10:43:23+02:00
# Candidate proposal: run_004 — tail-focused CVaR objective on the run_002 incumbent

## Behavioral issue
Residual safety failures are occasional, tail events: drones still sometimes pass through floating (ellipsoid) obstacles, e.g. the purple drone in the hard case, for both run_002 (incumbent) and run_003. Incumbent diagnostics: mean ellipsoid violations 0.02 samples per rollout but worst penetration 0.24 (normalized ellipsoid units); box-obstacle violations 0.42 samples per rollout; safe success 0.77, i.e. roughly a quarter of validation rollouts still fail on safety while settling and inter-drone separation are good.

## Relevant feedback
feedback_0003 (run_003, tie): smoothness improved slightly, but fewer safe successes; "the drones occasionally (here it was the purple one) still pass through the floating obstacles ... Then i went back and checked the incumbent and the same happened." "There is still work to do."
feedback_0002 (run_002, accepted): obstacle clearance still needs attention; prefers smooth trajectories and comfortable safety margins over shorter settling; accepts slightly slower arrivals.

## Hypothesis
Under the mean objective each rollout contributes equally to the gradient, so the few training scenarios in which a drone cuts through an obstacle are averaged with hundreds of benign ones. run_003 tested the local lever of scaling obstacle weights by 1.5x (together with a lower tilt cap) and did not remove the pass-throughs (ellipsoid violations 0.054, worst penetration 0.47; safe success 0.68), suggesting the issue is how rare failures are weighted across scenarios rather than the weight of the term itself. Since obstacle penalties carry large weights (box 8000, ellipsoid 2200), rollouts with a pass-through land in the upper tail of the rollout-cost distribution. A CVaR objective at alpha = 0.25 optimizes the mean cost of the worst 25% of rollouts over the design set, concentrating the gradient on exactly these scenarios, which should teach the REN to route around obstacles in the hard initial conditions and disturbances. This is a different mechanism from the previous local weight changes, as the search strategy recommends when nudging the same lever stalls.

## Candidate change
config/candidate_config.yaml only, parent = run_002 (incumbent; configuration of commit f4ed65f). The run_003 changes (tilt cap 0.07, higher obstacle weights) are not carried over because run_003 was a tie and was not authorized as parent.
- objective: mean -> cvar (existing cvar_alpha = 0.25, unchanged; exact full-design CVaR as corrected in commit 4cd40b5)
Everything else unchanged.

## Expected visible effect
Fewer drones cutting through floating obstacles or pillars in the difficult scenarios (including hard-case-type rollouts), with typical rollouts looking similar to the incumbent: reliable settling and good drone separation.

## Expected diagnostics
Fewer ellipsoid and box-obstacle violations and smaller worst penetrations; higher safe-success rate; better lower-tail (p05) obstacle and overall safety margins; upper quantiles of rollout cost reduced. Median settling time may rise slightly.

## Possible regressions
- Focusing on the worst rollouts can degrade typical-case settling precision or speed.
- With the exact full-design CVaR (commit 4cd40b5), tail weights are computed over the whole 512-rollout design set and the controller is updated once per full design-set pass instead of once per 16-rollout microbatch, so far fewer optimizer updates fit in the 7,200 s budget and training may make less progress.
- Tail-driven avoidance could produce larger or sharper detours (smoothness) or reduce clearance to room bounds.
- The selected checkpoint is chosen on the CVaR internal-validation objective, so its typical-case behaviour may differ from the mean-trained incumbent.

## CVaR implementation correction for the rerun

The hypothesis and candidate configuration above are retained. Per the human's instruction on 2026-10-15, the previous run_004 training, evaluation, and review outputs are withdrawn before rerunning the same proposal. The earlier references above to trainable tau and a tail computed independently in each 16-rollout batch describe the superseded implementation. The rerun uses exact empirical CVaR over the complete fixed 512-scenario design set (alpha = 0.25), with 16-scenario microbatches controlling memory only and one controller update per full pass. Boundary ties and fractional tail mass are handled exactly; validation uses global empirical CVaR as well. The run_002 incumbent, physical task, candidate gains/weights, fixed seeds, 7,200-second fold budget, and disabled early stopping are unchanged. No training is launched as part of this correction.
