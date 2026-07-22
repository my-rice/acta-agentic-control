# Search Journal — orca_inhand_tuning/exp01

Contact-rich in-hand cube yaw-reorientation (PPO). Objective: minimize the composite
validation metric `val_reorient_score = orient_rmse + 1.0*drop_rate + 0.3*action_slew`.

Note: this cycle is run as a self-driven smoke test of the loop (feedback supplied by
the agent, not the user) to verify the full train/eval/log/commit/keep-discard/best-model
machinery works end to end.

---

## iter0 — baseline (KEEP, first best) — commit c882c31

- **Change:** none. `model.py` and `train.py` run exactly as they start on the branch.
- **Hypothesis:** establish the reference score every later candidate is judged against.
- **Result:** `reorient_score=0.352327` (orient_rmse=0.2356, hold_err=0.2122, drop_rate=0.0850,
  success=0.744, settle=0.128, action_slew=0.1058 / 2.646 rad/s). Training was stable, 400
  iters, ~7.5 min. The policy reorients and holds the cube (drop only ~8.5%, success ~74%).
- **Decision:** KEEP as the first best; promoted to `best_model/`.
- **Feedback (self, smoke test):** the biggest lever looks like `orient_rmse`/`hold_err`
  (steady-state yaw error ~0.21 rad is the dominant term). Prior notes flag hold-stability
  as the residual gap. Start by pushing reorientation accuracy: enable the constant-gradient
  L1 reach lever, which keeps pulling the cube in even where the Gaussian kernel saturates.
- **Next:** iter1 — enable `reorient_reach` (L1 yaw penalty) at weight -4.0.
