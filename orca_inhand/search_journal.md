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

## Iteration 1 — Enable reorient_reach L1 at -4.0 (commit 7a67f97)

**Change:** `model.py` — set the `reorient_reach` (folded-yaw-error L1) reward weight from 0.0 to -4.0. Only change.

**Hypothesis:** User feedback for this iteration was "push the reorientation error down". The L1 penalty has a constant-magnitude gradient at any distance, so it should keep pulling the cube toward the target even where the Gaussian `reorient` kernel (std=0.25) has saturated near the goal, reducing `orient_rmse`/`hold_err`.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.376918 (baseline 0.347636 — WORSE by +0.029)
- `orient_rmse` = 0.224270 (baseline 0.227570 — only ~0.003 better)
- `hold_err` = 0.202116 (≈ baseline 0.201666)
- `drop_rate` = 0.113281 (baseline 0.087891 — WORSE, more drops)
- `success_rate` = 0.753174 (≈ baseline)
- `settle_time` = 0.109629
- `action_slew` = 0.131224 / 3.281 rad/s (baseline 0.107253 — WORSE, more chatter)

**Decision:** DISCARD — the score got worse. The strong constant-gradient L1 barely improved the reorientation error but drove the policy to squeeze harder toward the target, increasing both drops and chatter, which dominate the composite score. Repository reset to the best-kept (baseline) controller code before the next candidate.

**User feedback:** "push the reorientation error down" (given before this run).

**Next step (present to user):** The L1 lever at this magnitude backfires. To push error down without the drop/chatter cost, prefer sharpening the existing reorient signal — narrow the Gaussian kernel width (std 0.25 → ~0.15) so the reward gradient is steeper near the target — rather than adding a competing constant-gradient penalty. Await user direction.
