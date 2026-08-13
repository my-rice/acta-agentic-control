# Search Journal — Orcahand In-Hand Reorientation

**Run tag:** `exp04`
**Branch:** `orca_inhand_tuning/exp04` (from `master` @ `d0362b7`)

**Seeds** (read from `prepare.py`; `results.tsv` column names are seed-agnostic):

| Column | Constant | Value |
|---|---|---|
| `score_seedA` | `prepare.SEED` | `3742` |
| `score_seedB` | `prepare.CONFIRM_SEEDS[0]` | `101` |
| `score_seedC` | `prepare.CONFIRM_SEEDS[1]` | `202` |

**Selection metric** (minimize): `val_reorient_score = val_orient_rmse + 1.0 * val_drop_rate + 0.3 * val_action_slew`,
evaluated at `EVAL_SEED=777` over `EVAL_NUM_ENVS=1024` envs, decided on the 3-seed mean
with the keep / tie / discard rule of PROGRAM.md §1.

---

## Iterations

### Iteration 0 — baseline (`d0362b7`) — reference

**What was changed.** Nothing. Iteration 0 is the branch as it starts: `model.py` and `train.py`
untouched, so every later candidate has a fixed reference. The configuration is the one recorded in
`best_model/MODEL_CARD.md`: reward `reorient` (Gaussian, w=1.0, std=0.25) + `keep_held`
(Gaussian, w=0.5, std=0.04) + `action_rate` (w=-0.05), with `reorient_reach` inactive at w=0.0;
observations `joint_pos, joint_vel, cube_pos, cube_quat, cube_ang_vel, target_yaw, yaw_err, actions`
(63-dim actor); PPO with lr=1e-3 adaptive, KL target 0.01, 5 epochs, 4 minibatches,
network (512, 256, 128) ELU, `init_std=0.5`.

**Why.** Required first step of the protocol — it fixes the incumbent and, just as importantly,
gives the seed noise floor that the keep / tie / discard rule is measured against.

**What happened.** All three runs completed cleanly, ~7 minutes each.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.292457 | 0.197942 | 0.161394 | 0.063477 | 0.833984 | 0.100049 | 0.103462 |
| B = 101 | 0.333441 | 0.225283 | 0.196008 | 0.078125 | 0.785400 | 0.119800 | 0.100112 |
| C = 202 | 0.309916 | 0.219367 | 0.186867 | 0.060547 | 0.796143 | 0.118613 | 0.100007 |
| **mean** | **0.311938 ± 0.011874** | 0.214197 | 0.181423 | 0.067383 | 0.805176 | 0.112821 | 0.101194 |

The seed spread is 0.041 wide, so the noise floor is s.e. ≈ 0.012: a candidate has to beat 0.3001
to count as a `keep` and is only a `discard` above 0.3238. That is a fairly tight band, which means
small parameter nudges will land in `tie` territory and only material changes are worth spending an
iteration on.

The score decomposes as 0.214 error + 0.067 drop + 0.030 smoothness. The error term dominates by a
factor of three, so it is where the headroom is. Note also that `hold_err` (0.181) is only slightly
below `orient_rmse` (0.214) and `settle_time` is a mere 0.11 s: the policy is *fast* but it stops
short of the target. It is not a tracking-lag problem, it is a steady-state-offset problem.

**What the video shows** (`videos/iter_00_baseline.mp4`, contact sheet from 15 sampled frames).
The cube stays cradled in the fingers for the whole rollout — no drop in the rendered episodes. On a
goal switch the fingers make one quick, decisive push and the orange current-yaw arrow snaps to
within a few degrees of the green target arrow, after which the two overlap in nearly every sampled
frame. What the stills do not show but the score does is the residual: the fingers never settle
completely, keeping a constant low-amplitude tremor against the cube's faces, and the cube ends up
parked a few degrees off rather than exactly on the target. The behavior is a competent but slightly
lazy grasp-and-nudge, not a controlled rotation.

**Status.** `baseline` — it is the incumbent by definition. Checkpoint, card and video copied into
`best_model/`.

**Next.** The obvious lever for a steady-state offset is the shape of the reorientation reward. With
`std=0.25` the Gaussian kernel is almost flat inside ±0.1 rad, so once the cube is roughly aligned
there is nearly no gradient left to close the last few degrees, while `keep_held` and `action_rate`
still push toward standing still. Enabling the `reorient_reach` L1 term at a negative weight adds a
constant-magnitude pull that does not vanish near zero, and narrowing the Gaussian sharpens the peak.
Awaiting the user's feedback before choosing.
