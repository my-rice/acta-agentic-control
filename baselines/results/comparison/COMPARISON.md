# Agent vs. baseline comparison

Figures from `plot_comparison.py`. Each task's two panels are separate PNGs, each sized for one subfloat of a two-up LaTeX figure, and carry no title, no (a)/(b) tag and no prose — the subcaptions and main caption below hold everything descriptive, and the table view holds every plotted number.

## `cartpole`

![cartpole search trace](cartpole_search_trace.png)

**(a)** Incumbent `cartpole_score` (lower is better) against iteration, one candidate each, linear. Dotted line is the untuned baseline, the config every arm starts from, though each trace begins only at that arm's first adoptable candidate. Only candidates an arm could actually adopt enter its incumbent: for the agent that is the rows it kept, since its protocol resets to the best kept commit after a discard.

![cartpole held-out champion](cartpole_heldout_champion.png)

**(b)** Each arm's champion -- the single config it would ship -- measured twice. The open marker is `cartpole_score` on the **validation** batch, the data every arm selected on: for the agent it is the number its trace ends at, and for a sampler arm the mean over its repeats' trace ends. The filled marker is the same config re-scored on the **held-out** batch, which the selection never saw. The line between them is the screening's optimistic bias: picking the best of 60 noisy candidates flatters the winner, so the held-out marker is the honest result and the gap length is how much of each arm's apparent win was selection luck.

**Agentic tuning versus parametric search on `cartpole`.** The agent arm is `cartpole_tuning/exp02` (17 candidates, 17 training runs, final incumbent 13); the two sampler arms each draw 60 candidates from the same declared 6-D distributions of `PREREGISTRATION.md`, so the sampler is the only difference between them. A candidate costs one deterministic evaluation; the iteration rather than the run is plotted so the arms are comparable. Each sampler arm is three independent searches (design seeds 0/1/2 for random, sampler seeds 0/1/2 for BO), all three drawn at equal weight; the label at their ends is the arm's range over the three, and panel (b) plots the mean over the three. The agent arm is a single search. Candidates whose mean plan time exceeds the 20 ms control period are infeasible and cannot enter the incumbent however low they score, so an arm whose opening draws all miss that gate starts partway along the axis (random at 1, BO at 4) rather than at 0. The evaluation is deterministic, so panel (b)'s gap is the change of IC batch (20 validation ICs to 40 held-out) rather than run-to-run noise, and the 3 repeats behind each held-out marker re-measure the wall-clock feasibility gate, not the score.

### Table view — metric `cartpole_score` (minimize)

Untuned baseline: `7.652000` (agent branch iteration 0).

| arm | source | iterations | training runs | final incumbent | held-out `test_cartpole_score` |
|---|---|---|---|---|---|
| agent | `cartpole_tuning/exp02` | 17 | 17 | `1.842000` | `1.809000` |
| random | `baselines/exp01` | 60 | 60 | `2.761000` | `3.155500` (n=3) |
| random1 | `baselines/exp01` | 60 | 60 | `3.077000` | `3.011000` (n=3) |
| random2 | `baselines/exp01` | 60 | 60 | `3.024000` | `3.038500` (n=3) |
| bo | `baselines/exp01` | 60 | 60 | `2.272000` | `2.194500` (n=3) |
| bo1 | `baselines/exp01` | 60 | 60 | `1.940000` | `1.980000` (n=3) |
| bo2 | `baselines/exp01` | 60 | 60 | `2.144000` | `2.084000` (n=3) |

## `orca`

![orca search trace](orca_search_trace.png)

**(a)** Incumbent `track_score` (lower is better) against iteration, one candidate each, linear. Dotted line is the untuned baseline, the config every arm starts from, though each trace begins only at that arm's first adoptable candidate. Only candidates an arm could actually adopt enter its incumbent: for the agent that is the rows it kept, since its protocol resets to the best kept commit after a discard.

![orca held-out champion](orca_heldout_champion.png)

**(b)** Each arm's champion -- the single config it would ship -- measured twice. The open marker is `track_score` on the **validation** batch, the data every arm selected on: for the agent it is the number its trace ends at, and for a sampler arm the mean over its repeats' trace ends. The filled marker is the same config re-scored on the **held-out** batch, which the selection never saw. The line between them is the screening's optimistic bias: picking the best of 60 noisy candidates flatters the winner, so the held-out marker is the honest result and the gap length is how much of each arm's apparent win was selection luck.

**Agentic tuning versus parametric search on `orca`.** The agent arm is `orca_tracking_tuning/exp02` (12 candidates, 14 training runs, final incumbent f034b85); the two sampler arms each draw 60 candidates from the same declared 6-D distributions of `PREREGISTRATION.md`, so the sampler is the only difference between them. A candidate costs 3 training runs (seeds 3742/101/202) and is scored as their mean; the iteration rather than the run is plotted so the arms are comparable. The two arms do not use the same score estimator. `exp02` scores each candidate at one seed and pays for the 3-seed confirm only when promoting one, so its search-trace y values are the noisier single-seed estimate, while both sampler arms average 3 seeds throughout; the iteration axis is unaffected and so is the held-out panel. `exp03` is the 3-seed sibling of this branch if a like-for-like y axis is wanted.

### Table view — metric `track_score` (minimize)

Untuned baseline: `0.661181` (agent branch iteration 0).

| arm | source | iterations | training runs | final incumbent | held-out `test_track_score` |
|---|---|---|---|---|---|
| agent | `orca_tracking_tuning/exp02` | 12 | 14 | `0.111090` | `0.108573` |
| random | `baselines/exp01` | 60 | 180 | `0.111737` | `0.109486` |
| bo | `baselines/exp01` | 60 | 180 | `0.107924` | `0.105637` |

## `orca_inhand`

![orca_inhand search trace](orca_inhand_search_trace.png)

**(a)** Incumbent `reorient_score` (lower is better) against iteration, one candidate each, linear. Dotted line is the untuned baseline, the config every arm starts from, though each trace begins only at that arm's first adoptable candidate. Only candidates an arm could actually adopt enter its incumbent: for the agent that is the rows it kept, since its protocol resets to the best kept commit after a discard.

![orca_inhand held-out champion](orca_inhand_heldout_champion.png)

**(b)** Each arm's champion -- the single config it would ship -- measured twice. The open marker is `reorient_score` on the **validation** batch, the data every arm selected on: for the agent it is the number its trace ends at, and for a sampler arm the mean over its repeats' trace ends. The filled marker is the same config re-scored on the **held-out** batch, which the selection never saw. The line between them is the screening's optimistic bias: picking the best of 60 noisy candidates flatters the winner, so the held-out marker is the honest result and the gap length is how much of each arm's apparent win was selection luck.

**Agentic tuning versus parametric search on `orca_inhand`.** The agent arm is `orca_inhand_tuning/exp04` (21 candidates, 63 training runs, final incumbent 12); the two sampler arms each draw 60 candidates from the same declared 6-D distributions of `PREREGISTRATION.md`, so the sampler is the only difference between them. A candidate costs 3 training runs (seeds 3742/101/202) and is scored as their mean; the iteration rather than the run is plotted so the arms are comparable. `exp04` is the human-in-the-loop arm: its `search_journal.md` records user feedback before every iteration, including the delta-action interface that produced most of the gain, so it measures the framework with a human in the loop and is not an autonomous-agent result. `HAND_KP`, `HAND_KD` and `HAND_ACTION_SCALE` are frozen for this task and deliberately outside the declared space.

### Table view — metric `reorient_score` (minimize)

Untuned baseline: `0.311938` (agent branch iteration 0).

| arm | source | iterations | training runs | final incumbent | held-out `test_reorient_score` |
|---|---|---|---|---|---|
| agent | `orca_inhand_tuning/exp04` | 21 | 63 | `0.171839` | `0.189516` |
| random | `baselines/exp01` | 60 | 180 | `0.233131` | `0.270739` |
| bo | `baselines/exp01` | 60 | 180 | `0.214842` | `0.304682` |
