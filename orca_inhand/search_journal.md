# Search Journal — orca_inhand test01

NOTE: this is a pipeline-verification run. Per the user's instruction for this run,
the agent supplies its own "human-in-the-loop" feedback each iteration (instead of
pausing for a real human) so the full loop can be exercised end-to-end for 10+ iters.

## Iteration 0 — baseline

- **Change:** none. Ran `model.py` / `train.py` exactly as-is to establish the reference.
- **Hypothesis:** establish a reference score for the frozen budget.
- **Result:** reorient_score=0.230753 (orient_rmse=0.195596, hold_err=0.166938,
  drop_rate=0.035156, success=0.827393, settle=0.094521). Training was stable
  (~0.85 s/iter, 400 iters; mean reward rose smoothly, no NaNs).
- **Decision:** KEEP (first/only candidate → current best).
- **Behavior note:** reorients reliably, drops rarely (3.5%), settles fast; most residual
  error sits at the steady-state holds (hold_err 0.167 ~ orient_rmse 0.196).
- **Self-feedback (acting as the human):** "Good baseline. Drop rate is already low, so
  focus on pushing the yaw error down — most error is at the holds. Try the L1 reorient
  lever to keep pulling to target where the Gaussian saturates."
- **Next step:** iter 1 — enable `reorient_reach` L1 penalty at a small negative weight.

## Iteration 1 — enable reorient_reach L1 at -1.0

- **Change:** set `reorient_reach` (folded-yaw-error L1) weight 0.0 → -1.0 in `model.py`.
  Commit `49594bc`.
- **Hypothesis:** a constant-gradient penalty keeps pulling the cube to target where the
  Gaussian kernel has saturated, lowering steady-state hold error.
- **Result:** reorient_score=0.261919 (rmse=0.204302, hold_err=0.180147,
  drop_rate=0.057617, success=0.802246, settle=0.102744). WORSE than baseline on every
  axis. During training reorient_reach sat around -0.27 and `dropped` was elevated.
- **Decision:** DISCARD (0.2619 > best 0.2308). Reverting `model.py` to the best kept
  code before the next candidate.
- **Behavior note (from metrics):** the L1 push made the policy manipulate more
  aggressively, raising both yaw error and the drop rate — the anti-drop/reorient balance
  tipped the wrong way.
- **Self-feedback (acting as the human):** "That lever backfired — it destabilized the
  grasp. Drop the L1 and instead sharpen the existing Gaussian reorient kernel (smaller
  std) so the reward gradient is strongest right near the target, without adding a term
  that encourages shoving the cube."
- **Next step:** iter 2 — narrow the reorient Gaussian kernel std 0.25 → 0.15.
