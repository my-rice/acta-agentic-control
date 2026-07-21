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
