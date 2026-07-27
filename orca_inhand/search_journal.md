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

## iter1 — enable reorient_reach L1 @ -4.0 (DISCARD) — commit 108178e

- **Change:** `reorient_reach` reward weight 0.0 → -4.0 (constant-gradient L1 penalty on folded yaw error).
- **Hypothesis:** an L1 term keeps pulling the cube toward the target where the Gaussian kernel
  has flattened, so it should lower `orient_rmse`/`hold_err`.
- **Result:** `reorient_score=0.379335` (WORSE than best 0.352327). `orient_rmse` barely moved
  (0.2309 vs 0.2356), but `drop_rate` rose (0.109 vs 0.085) and `action_slew` rose (0.130 vs
  0.106). The strong L1 pressure made the policy push harder on the cube, squeezing it out more
  and moving less smoothly — the anti-drop/smoothness cost outweighed the tiny accuracy gain.
- **Decision:** DISCARD; reset to best commit 22eb2ec.
- **Feedback (self):** direct yaw-error pressure trades against holding. Instead of penalizing
  error harder, try making the *reward kernel* sharper so accuracy near the target is rewarded
  without adding a global pull that destabilizes the grasp.
- **Next:** iter2 — narrow `reorient_reward` kernel std 0.25 → 0.15 (baseline reward set, no L1).

## iter2 — narrow reorient kernel std 0.25 → 0.15 (KEEP, new confirmed best) — commit 184e388

- **Change:** `reorient_reward` Gaussian kernel `std` 0.25 → 0.15. Sharper reward that peaks
  more tightly on the target, without adding a global error-pull (unlike the iter1 L1).
- **Hypothesis:** a tighter kernel rewards fine alignment near the goal, improving hold_err /
  orient_rmse, while leaving the anti-drop/grasp behaviour intact.
- **Result (default seed):** `reorient_score=0.317950` (BETTER than best 0.352327). Every
  component improved: orient_rmse 0.2206 (was 0.2356), hold_err 0.1879 (was 0.2122), drop_rate
  0.0645 (was 0.0850), success 0.804 (was 0.744); action_slew ~flat (0.1096).
- **Variance guard:** trained at seeds 101 and 202 (frozen eval 777): 0.3423 and 0.3061.
  Across 3742/101/202 the scores are 0.3179/0.3423/0.3061, **mean 0.3221**, and every single
  seed beats baseline 0.3523. Improvement is robust, not seed luck.
- **Decision:** KEEP; new confirmed best, promoted to `best_model/` (checkpoint + card + video).
- **Feedback (self):** the sharper kernel clearly helped. Two natural follow-ups: (a) push the
  kernel a bit further (std 0.10) to see if accuracy keeps improving or the reward gets too
  peaky to learn; (b) reduce the residual hold drift by strengthening `keep_held`. Try (a) first.
- **Next:** iter3 — narrow `reorient_reward` kernel std 0.15 → 0.10.

## iter3 — narrow reorient kernel std 0.15 → 0.10 (DISCARD, seed-fragile) — commit 6b13f86

- **Change:** `reorient_reward` kernel `std` 0.15 → 0.10 (push the iter2 win further).
- **Hypothesis:** an even sharper kernel keeps improving fine alignment.
- **Result (default seed):** `reorient_score=0.287044` — best single number so far (drop 0.045,
  success 0.841). BUT the variance guard exposed it: seeds 3742/101/202 = 0.2870/0.3775/0.3222,
  **mean 0.3289**, which is WORSE than iter2's confirmed 0.3221. Seed 101 in particular jumped to
  0.3775 (drop_rate 0.115). The tight kernel gives almost no gradient once the cube is a few
  degrees off, so on unlucky inits the policy stops correcting and occasionally loses the grasp.
- **Decision:** DISCARD; reset code to best iter2 (commit 52f2d76 / kernel 0.15). Textbook case
  of the variance guard catching a lucky single-seed gain.
- **Feedback (self):** 0.15 is the sweet spot for the kernel width; going tighter is fragile.
  Stop tuning the kernel. Shift to the other main lever from the notes: the residual hold drift
  (hold_err ~0.19 at best). Strengthen `keep_held` to seat the cube more firmly during holds.
- **Next:** iter4 — raise `keep_held` weight 0.5 → 1.0 (on the iter2 kernel-0.15 base).

## iter4 — raise keep_held weight 0.5 → 1.0 (DISCARD, within noise) — commit 8c677ee

- **Change:** `keep_held` reward weight 0.5 → 1.0 on the iter2 base.
- **Hypothesis:** rewarding a firmly-seated cube more heavily reduces hold drift (hold_err) and drops.
- **Result (default seed):** `reorient_score=0.309872`. Nominally the lowest single number vs
  iter2's default seed (0.3179), but only by 0.008 — deep inside the measured ~0.03 seed-noise
  floor, and above iter2's confirmed mean 0.3221. hold_err/drop barely moved (0.176/0.066).
- **Decision:** DISCARD without spending a confirm sweep: a 0.008 single-seed delta is not a
  clear improvement over the confirmed best, and the strategy says avoid tiny within-noise
  nudges. Reset code to best iter2.
- **Feedback (self):** small reward re-weightings are saturating inside the noise. Change the
  *kind* of lever, not just magnitudes: give the policy more capacity to exploit the sharper
  kernel. Try a bigger actor/critic network.
- **Next:** iter5 — enlarge network hidden_dims (512,256,128) → (1024,512,256) in train.py.

## iter5 — enlarge network to (1024,512,256) (KEEP, new confirmed best) — commit 6fafb3b

- **Change:** `train.py` actor/critic `hidden_dims` (512,256,128) → (1024,512,256), on the iter2
  kernel-0.15 base.
- **Hypothesis:** reward tuning had saturated inside the noise; more capacity should let the
  policy better exploit the sharper reorient kernel and the rich cube-pose observation.
- **Result (default seed):** `reorient_score=0.299657` (drop 0.054, success 0.810, slew 0.096 —
  also the smoothest so far).
- **Variance guard:** seeds 3742/101/202 = 0.2997/0.3159/0.2704, **mean 0.2953**. Every seed beats
  the corresponding iter2 seed (0.3179/0.3423/0.3061) and the baseline. Clearly robust.
- **Decision:** KEEP; new confirmed best, promoted to `best_model/` (checkpoint + card + video).
- **Feedback (self):** capacity was the binding constraint, not reward shape. With a bigger net,
  the PPO update may now be limited by how much data each update sees / how aggressively it steps.
  Try loosening the KL target so the larger policy can move faster per update.
- **Next:** iter6 — raise `desired_kl` 0.01 → 0.02 (adaptive LR schedule) in train.py.

## iter6 — raise desired_kl 0.01 → 0.02 (DISCARD) — commit 76dd2d6

- **Change:** `train.py` `desired_kl` 0.01 → 0.02 on the iter5 best base.
- **Hypothesis:** with the bigger net, a looser KL target lets the adaptive LR step faster and
  reach a better policy within the fixed 400 iters.
- **Result:** `reorient_score=0.395856` — much WORSE than iter5 0.2997. drop_rate 0.109,
  action_slew 0.126, success down to 0.729. Far outside the noise floor, so no confirm needed.
- **Decision:** DISCARD; reset code to best iter5 (commit 6fafb3b). Larger per-update steps
  destabilize this contact-rich policy — the bigger network wants the *tighter* trust region.
- **Feedback (self):** wrong direction on the trust region. Rather than move KL the other way
  (a tiny nudge, likely within noise), spend the lever on exploration instead: the net has
  capacity but may be under-exploring. Raise the entropy coefficient a bit.
- **Next:** iter7 — raise `entropy_coef` 0.005 → 0.01 in train.py (on iter5 base).

## iter7 — raise entropy_coef 0.005 → 0.01 (DISCARD) — commit c4bbb10

- **Change:** `train.py` `entropy_coef` 0.005 → 0.01 on the iter5 best base.
- **Hypothesis:** the larger net has spare capacity; more exploration pressure might find a
  better policy.
- **Result:** `reorient_score=0.331335` — WORSE than iter5 0.2997 by ~0.03 (outside noise).
  hold_err 0.200 and drop_rate 0.076 both up; the extra stochasticity keeps the deterministic
  policy from tightening onto the hold.
- **Decision:** DISCARD; reset code to best iter5 (6fafb3b). Exploration was not the constraint;
  if anything the policy needs LESS noise at convergence.
- **Feedback (self):** both trust-region and exploration nudges hurt — the iter5 optimizer
  settings are already well matched. Stop poking PPO knobs one at a time. Go back to the
  observation set, which hasn't been touched: give the policy the cube LINEAR velocity (it
  already sees angular velocity), a cheap, informative signal for anticipating slip/drop.
- **Next:** iter8 — add a `cube_lin_vel` observation term (on iter5 base).

## iter8 — add cube_lin_vel observation (DISCARD) — commit 4d0c5d0

- **Change:** add `cube_lin_vel` (world-frame cube linear velocity) to actor + critic obs on the
  iter5 base.
- **Hypothesis:** an explicit slip/drop velocity signal helps the policy react before the cube
  leaves the palm, lowering drop_rate.
- **Result:** `reorient_score=0.345918` — WORSE than iter5 0.2997 (~0.05). drop_rate actually rose
  to 0.094. The cube barely translates while held (it mostly yaws), so this channel is near-zero
  most of the time and just adds input dimensionality/noise the fixed-budget run must fit around.
- **Decision:** DISCARD; reset code to best iter5 (6fafb3b). The observation set was already
  sufficient; adding low-information inputs hurts under a fixed compute budget.
- **Feedback (self):** stop adding inputs. The iter5 config (kernel 0.15 + big net) is a strong,
  confirmed optimum and several independent levers around it (KL, entropy, extra obs, keep_held,
  tighter kernel) have all failed to beat it — good evidence it is a genuine local best. For the
  last smoke-test iteration, re-confirm robustness by nudging a value-side knob that shouldn't
  hurt: raise `num_learning_epochs` 5 → 6 for slightly better sample reuse.
- **Next:** iter9 — raise `num_learning_epochs` 5 → 6 in train.py (on iter5 base).

## iter9 — raise num_learning_epochs 5 → 6 (DISCARD) — commit c0546ba

- **Change:** `train.py` `num_learning_epochs` 5 → 6 on the iter5 best base.
- **Hypothesis:** one more pass over each rollout batch improves sample efficiency at fixed budget.
- **Result:** `reorient_score=0.337055` — WORSE than iter5 0.2997 (~0.04). Extra epochs push PPO
  further off-policy per batch, so the update overfits stale data; hold_err 0.200, drop 0.080.
- **Decision:** DISCARD; reset code to best iter5 (6fafb3b).
- **Feedback (self):** confirms the iter5 optimizer settings are well-tuned. This closes the
  10-iteration smoke test.

---

## Smoke-test summary (iters 0-9)

The full human-in-the-loop machinery works end to end: train -> read metric -> one change ->
commit -> log (results.tsv + journal) -> keep/discard on val_reorient_score -> variance guard at
CONFIRM_SEEDS -> promote best_model (checkpoint + card + video) -> reset-to-best after discards.

- **Confirmed best: iter5** (commit 6fafb3b) = reorient kernel std **0.15** (iter2) + net
  **(1024,512,256)** (iter5). Validation `reorient_score=0.2997` (single), **0.2953 (mean over
  seeds 3742/101/202)**; orient_rmse 0.217, hold_err 0.186, drop 0.054, success 0.810, slew 0.096.
  Down from the baseline 0.3523 — a robust ~16% reduction confirmed across 3 seeds.
- **Two levers moved the metric beyond the ~0.03 seed-noise floor:** a sharper reorient kernel
  (0.25->0.15) and more network capacity. Both were seed-confirmed keeps.
- **Everything else stayed inside/below the noise:** L1 reach (iter1), tighter kernel 0.10
  (iter3, seed-fragile), keep_held 1.0 (iter4), looser KL (iter6), higher entropy (iter7), extra
  obs (iter8), more epochs (iter9). The variance guard specifically caught iter3, whose lucky
  single-seed 0.287 dissolved to a 0.329 mean.










## Held-out test evaluation (final reporting only — not used for selection)

Run on the held-out batch (`TEST_SEED=24601`, `TEST_NUM_ENVS=2048`; disjoint from the
validation batch, 2x the size). Never used for any keep/discard decision. Checkpoints
recovered from the archived `logs/` runs by commit timestamp: baseline =
`2026-07-22_13-47-15`, best (iter 5) = `2026-07-22_17-18-46`. The baseline checkpoint was
scored under the *baseline* checkout (net `(512,256,128)`) and iter 5 under this branch's head
(net `(1024,512,256)`), since the network shape must match the checkpoint.

| metric | baseline val | **baseline test** | best val | **best test** | held-out delta |
|---|---:|---:|---:|---:|---:|
| **reorient_score** | 0.352327 | **0.336933** | 0.299657 | **0.310816** | **−0.0261 (−7.7%)** |
| orient_rmse | 0.235619 | 0.228983 | 0.217081 | 0.218181 | −0.0108 (−4.7%) |
| hold_err | 0.212177 | 0.203933 | 0.186086 | 0.187330 | −0.0166 (−8.1%) |
| drop_rate | 0.084961 | 0.076172 | 0.053711 | 0.063477 | −0.0127 (−16.7%) |
| success_rate | 0.743652 | 0.752075 | 0.810303 | 0.809204 | +0.0571 (+7.6%) |

**The improvement survives, but it is roughly halved.** Validation reported −14.9%; the
held-out batch says **−7.7%**. As on branch `exp01`, the baseline improved slightly on
held-out while the selected best degraded slightly — the signature of selection bias against
the validation batch.

**Important cross-branch comparison.** Branch `exp01` ran an independent search from the
*byte-identical* baseline and converged on a different controller (`action_rate −0.10` alone,
no kernel or network change). On the same held-out batch:

| controller | val | **test** |
|---|---:|---:|
| baseline (this branch's run) | 0.352327 | 0.336933 |
| baseline (exp01's run, identical code + seeds) | 0.347636 | 0.343825 |
| best, this branch (kernel 0.15 + net (1024,512,256)) | 0.299657 | **0.310816** |
| best, `exp01` (`action_rate −0.10`, one line) | 0.286267 | **0.298359** |

`exp01`'s single-line change generalizes **better** than this branch's two-change, 3.6x-larger
network — on held-out as well as on validation. Since `test02` never explored the
`action_rate` lever at all, this is direct evidence that the greedy one-change-per-iteration
search is **path-dependent**: which lever the agent happens to try first determines the local
optimum it ends up defending.

Also note that two independent training runs of the identical baseline at identical seeds give
0.3369 and 0.3438 on held-out (0.3523 / 0.3476 on validation): **≈0.005–0.007 of pure
run-to-run nondeterminism**, on top of the ≈0.03 seed-to-seed variance measured by the
variance guard. The −0.026 held-out gain on this branch is only ~4x that nondeterminism and
well inside 1 sigma of seed variance — it should not be reported without multi-seed error bars.
