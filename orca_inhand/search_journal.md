# Search Journal — Orcahand In-Hand Reorientation

## Experiment setup

- **Run tag:** `exp02`
- **Branch:** `orca_inhand_tuning/exp02`
- **Objective (minimize):** 3-seed mean of `val_reorient_score = orient_rmse + 1.0*drop_rate + 0.3*action_slew`.
- **Training seeds** (from `prepare.py`):
  - **seed A** = `prepare.SEED` = **3742**
  - **seed B** = `prepare.CONFIRM_SEEDS[0]` = **101**
  - **seed C** = `prepare.CONFIRM_SEEDS[1]` = **202**
- The `results.tsv` columns `score_seedA/B/C` map to these three concrete seeds in that order.

---

## Iterations
