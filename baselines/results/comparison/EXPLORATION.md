# Baseline exploration, per iteration

Figures from `plot_exploration.py`. Each task's two panels are separate PNGs, each sized for one subfloat of a two-up LaTeX figure, and carry no title, no (a)/(b) tag and no prose — the subcaptions and main caption below hold everything descriptive.

## `cartpole`

![cartpole random](cartpole_exploration_random.png)

**(a)** Uniform random over the declared space: it draws from the same fixed distribution at iteration 59 as at iteration 0, so the candidate cloud is the null against which concentration is read.

![cartpole bo](cartpole_exploration_bo.png)

**(b)** Optuna `TPESampler` over the same distributions. The vertical rule is `n_startup_trials=10`: candidates left of it are random draws seeding the TPE model, so concentration can only appear to its right.

**Baseline search on `cartpole`, per iteration.** Every candidate each sampler drew, at the iteration it drew it, with that arm's best-so-far incumbent as the step line. Metric `cartpole_score` (lower is better); both panels share one y range so they can be read against each other. A candidate costs one deterministic evaluation, so there is nothing to average. Because both arms draw from identical declared distributions, the sampler is the only difference between the panels. Three independent searches per sampler (design seeds 0/1/2 for random, sampler seeds 0/1/2 for BO); all three clouds are drawn together, the bold step is the first search's incumbent and the two faint ones the others. Hollow candidates exceeded the 20 ms control period and cannot become the incumbent however low they scored: 14/19/11 of random's draws and 17/13/7 of BO's. Candidate medians pooled over the three searches are 9.08 s for random against 4.03 s for BO: TPE pulls the cloud off the 10 s never-swings-up ceiling that random keeps drawing into, while random's median barely leaves it. The step line is the screening argmin over the 20 validation ICs; the evaluation is deterministic, so its optimism is over that finite IC set rather than run-to-run noise — the unbiased number is the held-out champion (40 ICs) in `COMPARISON.md`.

## `orca`

![orca random](orca_exploration_random.png)

**(a)** Uniform random over the declared space: it draws from the same fixed distribution at iteration 59 as at iteration 0, so the candidate cloud is the null against which concentration is read.

![orca bo](orca_exploration_bo.png)

**(b)** Optuna `TPESampler` over the same distributions. The vertical rule is `n_startup_trials=10`: candidates left of it are random draws seeding the TPE model, so concentration can only appear to its right.

**Baseline search on `orca`, per iteration.** Every candidate each sampler drew, at the iteration it drew it, with that arm's best-so-far incumbent as the step line. Metric `track_score` (lower is better); both panels share one y range so they can be read against each other. A candidate costs 3 training runs (seeds 3742/101/202) and is plotted as their mean, with the 3-seed sem as a whisker -- the run-to-run noise the sampler is selecting against, next to the spread it is selecting among. Because both arms draw from identical declared distributions, the sampler is the only difference between the panels. Candidate medians are 0.329 for random against 0.121 for BO: after its startup draws TPE collapses onto the incumbent, while random keeps drawing from the same distribution to iteration 59. The step line is the screening argmin, optimistically biased by the max-order statistic over 60 noisy candidates — the unbiased number is the held-out champion in `COMPARISON.md`. Note the measured noise floor for this task is sd 0.011, roughly a tenth of the spread being modelled.

## `orca_inhand`

![orca_inhand random](orca_inhand_exploration_random.png)

**(a)** Uniform random over the declared space: it draws from the same fixed distribution at iteration 59 as at iteration 0, so the candidate cloud is the null against which concentration is read.

![orca_inhand bo](orca_inhand_exploration_bo.png)

**(b)** Optuna `TPESampler` over the same distributions. The vertical rule is `n_startup_trials=10`: candidates left of it are random draws seeding the TPE model, so concentration can only appear to its right.

**Baseline search on `orca_inhand`, per iteration.** Every candidate each sampler drew, at the iteration it drew it, with that arm's best-so-far incumbent as the step line. Metric `reorient_score` (lower is better); both panels share one y range so they can be read against each other. A candidate costs 3 training runs (seeds 3742/101/202) and is plotted as their mean, with the 3-seed sem as a whisker -- the run-to-run noise the sampler is selecting against, next to the spread it is selecting among. Because both arms draw from identical declared distributions, the sampler is the only difference between the panels. Candidate medians are 0.407 for random against 0.299 for BO: TPE's cloud drops but never tightens the way it does on `orca`, consistent with a flatter landscape inside the declared space, and with BO's high tie-rate there (17 of 60). `HAND_KP`, `HAND_KD` and `HAND_ACTION_SCALE` are frozen for this task and deliberately outside the space. The step line is the screening argmin, optimistically biased over 60 noisy candidates; the unbiased number is the held-out champion in `COMPARISON.md`.
