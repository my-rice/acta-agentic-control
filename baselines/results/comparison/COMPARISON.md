# Agent vs. baseline comparison

Figures from `plot_comparison.py`. Each task's two panels are separate PNGs, each sized for one subfloat of a two-up LaTeX figure, and carry no title, no (a)/(b) tag and no prose — the subcaptions and main caption below hold everything descriptive, and the table view holds every plotted number.

## `cartpole`

![cartpole search trace](cartpole_search_trace.png)

**(a)** Incumbent `success_rate` (higher is better) against iteration, one candidate each, linear. Dotted line is the untuned baseline, the config every arm starts from. Only candidates an arm could actually adopt enter its incumbent: for the agent that is the rows it kept, since its protocol resets to the best kept commit after a discard.

![cartpole held-out champion](cartpole_heldout_champion.png)

**(b)** Each arm's champion -- the single config it would ship -- measured twice. The open marker is `success_rate` on the **validation** batch, the data every arm selected on, and is the same number the search trace ends at. The filled marker is the same config re-scored on the **held-out** batch, which the selection never saw. The line between them is the screening's optimistic bias: picking the best of 60 noisy candidates flatters the winner, so the held-out marker is the honest result and the gap length is how much of each arm's apparent win was selection luck.

**Agentic tuning versus parametric search on `cartpole`.** The agent arm is `archive/cartpole_tuning-exp01` (15 candidates, 15 training runs, final incumbent 13); the two sampler arms each draw 60 candidates from the same declared 6-D distributions of `PREREGISTRATION.md`, so the sampler is the only difference between them. A candidate costs one deterministic evaluation; the iteration rather than the run is plotted so the arms are comparable. Each sampler arm is three independent searches (design seeds 0/1/2 for random, sampler seeds 0/1/2 for BO): the bold trace is the first, the two faint ones the others, and the held-out bar is their mean with the three values as dots. The agent arm is a single search. Candidates whose mean plan time exceeds the 20 ms control period are infeasible and cannot enter the incumbent however high they score.

### Secondary metrics

![cartpole mean_cost](cartpole_secondary_mean_cost.png)

**(a)** Integrated frozen quadratic cost of the incumbent, tie-break 1 (minimize). This is where the three arms actually differ: they tie at `success_rate` 1.000 but not here.

![cartpole time_to_upright](cartpole_secondary_time_to_upright.png)

**(b)** Mean seconds for the incumbent to settle upright, tie-break 2 (minimize). Only consulted when `mean_cost` ties, so it is reported rather than decisive.

![cartpole plan_time_ms](cartpole_secondary_plan_time_ms.png)

**(c)** Mean per-step planning time of the incumbent against the 20 ms control period (dotted). This is not an objective -- it is the feasibility constraint, and a candidate over the line is excluded however well it scores. Headroom below the line matters because the gate is wall-clock and can flip under machine load.

**Secondary metrics on `cartpole`.** `success_rate` saturates at 1.000 for almost every arm, so what each arm actually ships is decided by the tie-breaks: `mean_cost` first, then `time_to_upright` (`cartpole/PROGRAM.md`). Each series is that metric **on whichever config the selection rule held at that iteration** -- not an independent running minimum, which would describe a config no arm ever chose. A series can therefore rise: an arm that finds a higher `success_rate` adopts it even if the new config is costlier. BO does this at iteration 8 (success 0.10 -> 0.90, cost 8.66 -> 12.76) and recovers over iterations 30-47 once success saturates and cost becomes the active criterion; random does it at iteration 9 (success 0.65 -> 1.00, cost 10.37 -> 11.18) and never recovers, which is why its champion is the costliest of the three. Same arms, colours and 60-candidate budgets as the primary comparison; bold trace is each sampler's first of three independent searches, faint ones the other two.

### Table view — metric `success_rate` (maximize)

Untuned baseline: `0.450000` (agent branch iteration 0).

| arm | source | iterations | training runs | final incumbent | `mean_cost` | `time_to_upright` | `plan_time_ms` | `test_success_rate` |
|---|---|---|---|---|---|---|---|---|
| agent | `archive/cartpole_tuning-exp01` | 15 | 15 | `1.000000` | `7.88` | `2.43` | `2.7` | `1.000000` |
| random | `baselines/exp01` | 60 | 60 | `1.000000` | `11.18` | `2.94` | `5.2` | `1.000000` (n=3) |
| random1 | `baselines/exp01` | 60 | 60 | `1.000000` | `8.84` | `3.43` | `12.0` | `1.000000` (n=3) |
| random2 | `baselines/exp01` | 60 | 60 | `1.000000` | `9.67` | `5.09` | `3.6` | `0.950000` (n=3) |
| bo | `baselines/exp01` | 60 | 60 | `1.000000` | `8.41` | `2.43` | `8.5` | `1.000000` (n=3) |
| bo1 | `baselines/exp01` | 60 | 60 | `1.000000` | `8.58` | `2.48` | `3.5` | `1.000000` (n=3) |
| bo2 | `baselines/exp01` | 60 | 60 | `1.000000` | `8.52` | `2.84` | `3.4` | `1.000000` (n=3) |

## `orca`

![orca search trace](orca_search_trace.png)

**(a)** Incumbent `track_score` (lower is better) against iteration, one candidate each, linear. Dotted line is the untuned baseline, the config every arm starts from. Only candidates an arm could actually adopt enter its incumbent: for the agent that is the rows it kept, since its protocol resets to the best kept commit after a discard.

![orca held-out champion](orca_heldout_champion.png)

**(b)** Each arm's champion -- the single config it would ship -- measured twice. The open marker is `track_rmse` on the **validation** batch, the data every arm selected on, and is the same number the search trace ends at. The filled marker is the same config re-scored on the **held-out** batch, which the selection never saw. The line between them is the screening's optimistic bias: picking the best of 60 noisy candidates flatters the winner, so the held-out marker is the honest result and the gap length is how much of each arm's apparent win was selection luck. Both markers are `track_rmse`, the RMSE component of `track_score`, not the score: `orca/test.py` has been extended to print `test_track_score` but the agent's champion has not yet been re-scored on gea, so the composite is not yet available for all three arms. Using the component keeps the two markers one quantity on two batches, which is what this panel compares.

**Agentic tuning versus parametric search on `orca`.** The agent arm is `orca_tracking_tuning/exp02` (12 candidates, 14 training runs, final incumbent f034b85); the two sampler arms each draw 60 candidates from the same declared 6-D distributions of `PREREGISTRATION.md`, so the sampler is the only difference between them. A candidate costs 3 training runs (seeds 3742/101/202) and is scored as their mean; the iteration rather than the run is plotted so the arms are comparable. The two arms do not use the same score estimator. `exp02` scores each candidate at one seed and pays for the 3-seed confirm only when promoting one, so its search-trace y values are the noisier single-seed estimate, while both sampler arms average 3 seeds throughout; the iteration axis is unaffected and so is the held-out panel. `exp03` is the 3-seed sibling of this branch if a like-for-like y axis is wanted.

### Table view — metric `track_score` (minimize)

Untuned baseline: `0.661181` (agent branch iteration 0).

| arm | source | iterations | training runs | final incumbent | `test_track_rmse` |
|---|---|---|---|---|---|
| agent | `orca_tracking_tuning/exp02` | 12 | 14 | `0.111090` | `0.086814` |
| random | `baselines/exp01` | 60 | 180 | `0.111737` | `0.087529` |
| bo | `baselines/exp01` | 60 | 180 | `0.107924` | `0.084397` |

## `orca_inhand`

![orca_inhand search trace](orca_inhand_search_trace.png)

**(a)** Incumbent `reorient_score` (lower is better) against iteration, one candidate each, linear. Dotted line is the untuned baseline, the config every arm starts from. Only candidates an arm could actually adopt enter its incumbent: for the agent that is the rows it kept, since its protocol resets to the best kept commit after a discard.

![orca_inhand held-out champion](orca_inhand_heldout_champion.png)

**(b)** Each arm's champion -- the single config it would ship -- measured twice. The open marker is `reorient_score` on the **validation** batch, the data every arm selected on, and is the same number the search trace ends at. The filled marker is the same config re-scored on the **held-out** batch, which the selection never saw. The line between them is the screening's optimistic bias: picking the best of 60 noisy candidates flatters the winner, so the held-out marker is the honest result and the gap length is how much of each arm's apparent win was selection luck.

**Agentic tuning versus parametric search on `orca_inhand`.** The agent arm is `orca_inhand_tuning/exp04` (21 candidates, 63 training runs, final incumbent 12); the two sampler arms each draw 60 candidates from the same declared 6-D distributions of `PREREGISTRATION.md`, so the sampler is the only difference between them. A candidate costs 3 training runs (seeds 3742/101/202) and is scored as their mean; the iteration rather than the run is plotted so the arms are comparable. `exp04` is the human-in-the-loop arm: its `search_journal.md` records user feedback before every iteration, including the delta-action interface that produced most of the gain, so it measures the framework with a human in the loop and is not an autonomous-agent result. `HAND_KP`, `HAND_KD` and `HAND_ACTION_SCALE` are frozen for this task and deliberately outside the declared space.

### Table view — metric `reorient_score` (minimize)

Untuned baseline: `0.311938` (agent branch iteration 0).

| arm | source | iterations | training runs | final incumbent | `test_orient_rmse` |
|---|---|---|---|---|---|
| agent | `orca_inhand_tuning/exp04` | 21 | 63 | `0.171839` | `0.189516` |
| random | `baselines/exp01` | 60 | 180 | `0.233131` | `0.270739` |
| bo | `baselines/exp01` | 60 | 180 | `0.214842` | `0.304682` |
