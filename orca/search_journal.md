# Orcahand Joint-Tracking Tuning — Search Journal

**Run tag**: `exp03`  ·  **Branch**: `orca_tracking_tuning/exp03`

**Seeds** (from `prepare.py`, `results.tsv` column names are seed-agnostic):

| Column | Constant | Value |
|---|---|---|
| `score_seedA` | `prepare.SEED` | `3742` |
| `score_seedB` | `prepare.CONFIRM_SEEDS[0]` | `101` |
| `score_seedC` | `prepare.CONFIRM_SEEDS[1]` | `202` |

Evaluation is fixed at `EVAL_SEED = 777` with `EVAL_NUM_ENVS = 1024`.
Selection metric: `val_track_score = val_track_rmse + 0.015 * val_hold_vel_rmse` (minimize),
decided on the 3-seed mean with the keep / tie / discard rule of PROGRAM.md §1.

Iteration count starts at 0 (the untouched baseline).

---

## Iteration 0 — baseline (commit `6baecd4`)

**Changed**: nothing. `model.py` and `train.py` exactly as the branch starts, run to establish
the reference point: PD gains `HAND_KP = 2.0` / `HAND_KD = 0.1`, `HAND_ACTION_SCALE = 1.0`, the
six baseline observations, and the baseline reward (`track_pos` Gaussian kernel with `std = 0.15`
at weight 1.0, `action_rate` at -0.001, `track_reach` and `track_vel` both inactive at weight 0.0).

**Result**: seed A `0.670153`, seed B `0.665456`, seed C `0.669263` → **mean `0.668291`, s.e. `0.001440`**.
`track_rmse = 0.657`, `hold_rmse = 0.683`, `hold_vel_rmse = 0.739`, `settle_time = 0.322 s`,
`success_rate = 0.190` (i.e. between one and two of the seven held poses are reached at all).
Training is stable and hits the 400-iteration budget on all three seeds; the seed spread is tiny,
which says the outcome is a property of the setup rather than of training luck.

**Video** (`videos/iter_00_baseline.mp4`): the hand sits in a fixed, half-curled posture for the
entire sweep. Fingers never fully extend into `open`/`five` and never fully curl into `fist`; the
thumb barely moves. Frames sampled at four different points of the episode are visually almost
indistinguishable. The policy has converged to a single compromise posture near the average of the
seven poses instead of tracking them.

**Diagnosis**: the reward has no usable gradient in the far field. `track_pos` is
`exp(-err² / std²)` with `std = 0.15`, while the poses ask for up to 1.5 rad of flexion; at an
error of 0.5 rad the kernel is already `exp(-11) ≈ 0` and completely flat, so a joint that is far
from its reference receives no signal telling it which way to move. The only non-saturating term,
the L1 `track_reach`, is switched off at weight 0.0. Parking at the centroid of the pose set is
therefore a local optimum the policy cannot escape.

**Status**: `baseline` — this is the reference for every later iteration.
**Next**: give the reward a far-field gradient (enable the L1 `track_reach` term and widen the
Gaussian kernel) so that reaching the poses at all becomes learnable; per PROGRAM.md §9 step 1,
nothing else is worth tuning until the hand tracks.

---
