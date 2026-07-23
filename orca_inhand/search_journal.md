# Search Journal — orca_inhand_tuning/exp01

## Iteration 0 — Baseline (commit 1b96eb3)

**Change:** None. First run of the experiment, `model.py` and `train.py` left exactly as-is, to establish the reference metric.

**Hypothesis:** N/A — this is the reference point future candidates are measured against.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.347636 (= orient_rmse 0.227570 + drop_rate 0.087891 + 0.3 · action_slew 0.107253)
- `orient_rmse` = 0.227570 rad (~13.0°)
- `hold_err` = 0.201666 rad
- `drop_rate` = 0.087891 (~8.8% of episodes drop the cube)
- `success_rate` = 0.759766
- `settle_time` = 0.118608 s
- `action_slew` = 0.107253 (2.681 rad/s)

Training completed the full frozen budget (400 iterations, 2048 envs) with no instability.

**Decision:** KEEP — current best by default (reference). Preserved into `best_model/`.

**Behavior note:** Reorients toward the target and reaches ~76% of goals, but drops the cube on ~8.8% of episodes, with a fairly high steady-state hold error (~11.5°) and noticeable action chatter (2.68 rad/s).

**User feedback:** (pending — presenting baseline and awaiting direction).

**Next step:** Awaiting user feedback before choosing the first experimental change.
