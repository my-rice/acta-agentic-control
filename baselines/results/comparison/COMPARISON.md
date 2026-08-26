# Agent vs. baseline comparison

Figures from `plot_comparison.py`. Each task's two panels are separate PNGs, each sized for one subfloat of a two-up LaTeX figure, and carry no title, no (a)/(b) tag and no prose — the subcaptions and main caption below hold everything descriptive, and the table view holds every plotted number.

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
