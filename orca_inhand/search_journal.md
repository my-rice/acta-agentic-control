# Search Journal — orca_inhand_tuning/exp01

Contact-rich in-hand cube yaw-reorientation (PPO). Objective: minimize the composite
validation metric `val_reorient_score = orient_rmse + 1.0*drop_rate + 0.3*action_slew`.

Note: this cycle is run as a self-driven smoke test of the loop (feedback supplied by
the agent, not the user) to verify the full train/eval/log/commit/keep-discard/best-model
machinery works end to end.

---
