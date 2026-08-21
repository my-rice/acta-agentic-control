# Agent vs. baseline comparison

Figures from `plot_comparison.py`. Each task's two panels are separate PNGs, each sized for one subfloat of a two-up LaTeX figure, and carry no title, no (a)/(b) tag and no prose — the subcaptions and main caption below hold everything descriptive, and the table view holds every plotted number.

## `cartpole`

![cartpole search trace](cartpole_search_trace.png)

**(a)** Incumbent `success_rate` (higher is better) against iteration, one candidate each, linear. Dotted line is the untuned baseline, the config every arm starts from. Only candidates an arm could actually adopt enter its incumbent: for the agent that is the rows it kept, since its protocol resets to the best kept commit after a discard.

![cartpole held-out champion](cartpole_heldout_champion.png)

**(b)** Each arm's champion re-evaluated on the held-out batch (`test_success_rate`). This is the reported result: a screening argmin over 60 noisy candidates is optimistically biased by the max-order statistic, so the search-trace endpoints are not comparable across arms of different budgets and these are.

**Agentic tuning versus parametric search on `cartpole`.** The agent arm is `cartpole_tuning/exp01` (15 candidates, 15 training runs, final incumbent 13); the two sampler arms each draw 60 candidates from the same declared 6-D distributions of `PREREGISTRATION.md`, so the sampler is the only difference between them. A candidate costs one deterministic evaluation; the iteration rather than the run is plotted so the arms are comparable. Each sampler arm is three independent searches (design seeds 0/1/2 for random, sampler seeds 0/1/2 for BO): the bold trace is the first, the two faint ones the others, and the held-out bar is their mean with the three values as dots. The agent arm is a single search. Candidates whose mean plan time exceeds the 20 ms control period are infeasible and cannot enter the incumbent however high they score.

### Table view — metric `success_rate` (maximize)

Untuned baseline: `0.450000` (agent branch iteration 0).

| arm | source | iterations | training runs | final incumbent | `test_success_rate` |
|---|---|---|---|---|---|
| agent | `cartpole_tuning/exp01` | 15 | 15 | `1.000000` | `1.000000` |
| random | `baselines/exp01` | 60 | 60 | `1.000000` | `1.000000` (n=3) |
| random1 | `baselines/exp01` | 60 | 60 | `1.000000` | `1.000000` (n=3) |
| random2 | `baselines/exp01` | 60 | 60 | `1.000000` | `0.950000` (n=3) |
| bo | `baselines/exp01` | 60 | 60 | `1.000000` | `1.000000` (n=3) |
| bo1 | `baselines/exp01` | 60 | 60 | `1.000000` | `1.000000` (n=3) |
| bo2 | `baselines/exp01` | 60 | 60 | `1.000000` | `1.000000` (n=3) |

## `orca`

![orca search trace](orca_search_trace.png)

**(a)** Incumbent `track_score` (lower is better) against iteration, one candidate each, linear. Dotted line is the untuned baseline, the config every arm starts from. Only candidates an arm could actually adopt enter its incumbent: for the agent that is the rows it kept, since its protocol resets to the best kept commit after a discard.

![orca held-out champion](orca_heldout_champion.png)

**(b)** Each arm's champion re-evaluated on the held-out batch (`test_track_rmse`). This is the reported result: a screening argmin over 60 noisy candidates is optimistically biased by the max-order statistic, so the search-trace endpoints are not comparable across arms of different budgets and these are.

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

**(b)** Each arm's champion re-evaluated on the held-out batch (`test_orient_rmse`). This is the reported result: a screening argmin over 60 noisy candidates is optimistically biased by the max-order statistic, so the search-trace endpoints are not comparable across arms of different budgets and these are.

**Agentic tuning versus parametric search on `orca_inhand`.** The agent arm is `orca_inhand_tuning/exp04` (21 candidates, 63 training runs, final incumbent 12); the two sampler arms each draw 60 candidates from the same declared 6-D distributions of `PREREGISTRATION.md`, so the sampler is the only difference between them. A candidate costs 3 training runs (seeds 3742/101/202) and is scored as their mean; the iteration rather than the run is plotted so the arms are comparable. `exp04` is the human-in-the-loop arm: its `search_journal.md` records user feedback before every iteration, including the delta-action interface that produced most of the gain, so it measures the framework with a human in the loop and is not an autonomous-agent result. `HAND_KP`, `HAND_KD` and `HAND_ACTION_SCALE` are frozen for this task and deliberately outside the declared space.

### Table view — metric `reorient_score` (minimize)

Untuned baseline: `0.311938` (agent branch iteration 0).

| arm | source | iterations | training runs | final incumbent | `test_orient_rmse` |
|---|---|---|---|---|---|
| agent | `orca_inhand_tuning/exp04` | 21 | 63 | `0.171839` | `0.162172` |
| random | `baselines/exp01` | 60 | 180 | `0.233131` | `0.252963` |
| bo | `baselines/exp01` | 60 | 180 | `0.214842` | `0.239593` |
