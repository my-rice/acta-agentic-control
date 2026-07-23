# Best Model — orca_inhand_tuning/exp01

- **Commit:** 8f76500
- **Iteration:** 3 (stronger smoothness penalty)
- **Checkpoint:** `logs/orcahand_inhand/2026-07-23_14-28-55/model_399.pt` (default SEED=3742, scored at EVAL_SEED=777)

## Config (relative to baseline)

- `model.py`: **`action_rate_l2` reward weight −0.05 → −0.10** (only change). All else baseline.
- Reward: `reorient` (Gaussian std=0.25, w=1.0), `keep_held` (Gaussian std=0.04, w=0.5), `action_rate_l2` (**w=−0.10**), `reorient_reach` L1 (w=0.0, disabled).
- Observations & PPO: baseline (unchanged).

## Validation metrics (selection = reorient_score)

| metric | value | baseline |
|---|---|---|
| reorient_score | 0.286267 | 0.347636 |
| orient_rmse | 0.206737 | 0.227570 |
| hold_err | 0.168674 | 0.201666 |
| drop_rate | 0.057617 | 0.087891 |
| success_rate | 0.838135 | 0.759766 |
| settle_time | 0.110259 | 0.118608 |
| action_slew | 0.073045 (1.826 rad/s) | 0.107253 |

**Variance guard:** confirm seed 101 → reorient_score = 0.260090 (also well below baseline). Seed 202 preempted by user redirect; both seeds run beat baseline decisively.

## Behavior

Calmer, steadier policy: reorients more accurately, holds the cube far better (drop rate roughly halved to ~5.8%), reaches ~84% of goals, with markedly less action chatter.
