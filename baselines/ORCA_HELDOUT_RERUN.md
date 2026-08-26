# DONE: orca held-out composite (measured on gea)

> **Resolved.** `orca/eval_champion.py best_model/model_399.pt` was run on gea against
> `orca_tracking_tuning/exp02`. Measured **`test_track_score` = 0.108573**
> (`test_track_rmse` 0.086814 + 0.015 x `test_hold_vel_rmse` 1.450609), with the rmse
> term reproducing the value exp02 had recorded. The journal's estimate from the
> validation `hold_vel_rmse` was ~0.109, so the estimate was sound.
>
> `baselines/plot_comparison.py` now plots the composite for all three orca arms:
> `HELDOUT["orca"]` uses `track_score` and `AGENT_HELDOUT["orca"]` carries the
> measured value. Nothing below is outstanding; kept as the record of what was done
> and why.

---

## Why

`orca`'s selection metric is a composite:

    track_score = track_rmse + HOLD_VEL_LAMBDA * hold_vel_rmse      (lambda = 0.015)

`orca/test.py` printed `test_track_rmse` but not `hold_vel_rmse`, so the held-out
**composite** could not be reconstructed for the agent arm. The comparison figure's
panel (b) therefore falls back to `track_rmse` on both markers. The two sampler arms
already have their held-out composite (it is in `results/orca/champion.log` as
`track_score`, produced by the test-mode `run_trial`); only the agent's is missing.
`orca/search_journal.md:256` records the same gap and estimates it at ~0.109.

## Changes (committed on `master` as `5f033ea`, cherry-picked onward)

Both are additive; neither touches the evaluation path, the seed, the batch or the
metric. `score_checkpoint` already returned these values.

1. `orca/test.py` — also prints `test_track_score` and `test_hold_vel_rmse`.
2. `orca/eval_champion.py` (new) — scores an explicit checkpoint file rather than
   whatever the last `train.py` left behind, which is what `best_model/` needs.
   Same `prepare.score_checkpoint` call, same `TEST_SEED` / `TEST_NUM_ENVS`.

Committed on `master` (`5f033ea`) and propagated with `git cherry-pick -x` to
`baselines/exp01`, `orca_tracking_tuning/exp02` and `orca_tracking_tuning/exp03`.
The remaining branches (`cartpole_tuning/exp01`, `orca_inhand_tuning/*`,
`tuning/exp01`) still carry the old file; it is inert there, and the same
cherry-pick applies cleanly if they should be brought in line.

## Run on gea

    git checkout orca_tracking_tuning/exp02      # model.py must be the champion's
    cd orca
    uv run --no-sync python eval_champion.py best_model/model_399.pt 2>&1 | tee champion_heldout.log

`model.py` at this branch tip is commit `f034b85`, the champion commit (HAND_KP=8,
track_reach L1 -24, action_rate -0.10) — the checkpoint must be scored under the
plant it was trained against, so do not run this from another branch.

Writes `champion_heldout.json`. One evaluation, no training.

## Then

Put the measured `test_track_score` into `baselines/plot_comparison.py`:

    AGENT_HELDOUT = {
        "orca_inhand": (0.189516, "orca_inhand/search_journal.md:1432"),
        "orca": (<measured>, "orca/champion_heldout.json"),
    }

and switch that task's `HELDOUT` entry from the component to the composite:

    "orca": ("track_score", "track_score", "track_score", True),

`track_score` is already the key the sampler arms' held-out values carry in
`champion.log`, so no other change is needed. Re-run `python plot_comparison.py`.

## Expected

The estimate in the journal is ~0.109 for the agent, against measured 0.109486
(random) and 0.105637 (bo). If the measurement lands near that, `orca` is the one
task where held-out is *not* worse than validation — exp02 reports no selection
overfitting at all on this task, which the gap chart will then show as markers that
barely separate.
