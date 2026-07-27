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

### Iteration 0 — Baseline (commit `96139d1`) — **KEEP** (first entry, current best)

**Change:** none. `model.py` and `train.py` are exactly as they start on `master` — this establishes the reference. Reward = reorient (Gaussian std 0.25, w 1.0) + keep_held (Gaussian std 0.04, w 0.5) + action_rate_l2 (w -0.05); reorient_reach L1 lever off (w 0.0). PPO: lr 1e-3 adaptive, entropy 0.005, desired_kl 0.01, net (512,256,128) elu, init_std 0.5.

**Hypothesis:** N/A — reference measurement.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.310069 ± 0.038934**  (seed A/3742 = 0.335641, seed B/101 = 0.233587, seed C/202 = 0.360979)
- `orient_rmse` = 0.211240, `hold_err` = 0.176960, `drop_rate` = 0.069987, `success_rate` = 0.811116, `settle_time` = 0.114932, `action_slew` = 0.096140 (≈2.40 rad/s)

**Behavior:** The baseline already reorients the cube toward the targets and holds it reasonably (success ≈ 81%, hold_err ≈ 0.18 rad). It still drops on ≈7% of episodes and the whole-trajectory RMS yaw error (0.21 rad ≈ 12°) dominates the score — most of the error is transient reorientation error, not steady-state hold error. Seed spread is fairly wide (0.234–0.361), consistent with the task being high-variance.

**Decision:** KEEP — first entry, becomes the current best. Checkpoint (seed A) mirrored to `best_model/`.

**Next step:** Awaiting user feedback. Candidate direction: the score is dominated by `orient_rmse` (transient reorientation error), so the first materially different change to try is pushing reorientation harder — e.g. widen/adjust the reorient Gaussian kernel or enable the `reorient_reach` L1 lever (constant-gradient pull toward the target) — while watching that `drop_rate` does not rise.
