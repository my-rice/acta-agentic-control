# Search Journal — orca_tracking_tuning/exp02

Task: minimize `val_track_score = val_track_rmse + 0.015 * val_hold_vel_rmse` on the
full-amplitude contact-free OrcaHand joint-tracking task (POSE_SCALE=1.0, torque 2.5 N·m,
MAX_ITERATIONS=400). Two known levers (from prior work): the `track_reach` L1 penalty to
beat the reaching/exploration wall, and the `action_rate` smoothness penalty to cut the
hold-velocity chatter. Best-known smooth config from earlier calibration: KP8 + L1 −16 +
action_rate −0.05 → score ≈0.116. Prior best is not on this branch, so it must be re-earned.

## Iteration 0 — baseline (commit 378db73, kept as reference)
- Change: none. `model.py`/`train.py` exactly as the branch starts (kp2/kd0.1, action_scale
  1.0, track_pos Gaussian std0.15 weight 1.0, action_rate −0.001, track_reach L1 off,
  track_vel off; PPO lr1e-3 adaptive, init_std0.5, entropy0.005, hidden (512,256,128)).
- Result: **track_score 0.661181** (rmse 0.650790, hold_rmse 0.674911, hold_vel_rmse 0.692763,
  settle 0.313764, success 0.142857).
- Read: the policy is stuck at the reaching wall — with only a saturating Gaussian kernel it
  never reaches the far high-amplitude fingers of the full-amplitude poses, so both position
  RMSE and hold-velocity are large. This is the expected walled starting point.
- Status: baseline reference.
- Next: enable the dominant lever — the `track_reach` L1 penalty (constant gradient, does not
  saturate on far joints) — at weight −16.0, everything else held at baseline, to isolate its
  effect on reaching.

## Iteration 1 — enable track_reach L1 at −16 (commit b67a1f7) — NEW BEST
- Change: `track_reach` L1 penalty weight 0.0 → −16.0 in `model.py`. Nothing else changed.
- Hypothesis: the Gaussian kernel saturates to zero gradient on far high-amplitude joints, so
  the policy never learns to reach them; a constant-gradient L1 penalty keeps pulling.
- Result: **track_score 0.248420** (rmse 0.222851, hold_rmse 0.257021, hold_vel_rmse 1.704594,
  settle 0.355, success 0.549944). A −62% drop from baseline; success 0.14 → 0.55.
- Read: lever confirmed as dominant. Position RMSE collapsed. hold_vel_rmse rose (0.69 → 1.70)
  because the hand now actually moves and chatters at holds, but the composite improved hugely
  since position error dominates it.
- Status: **keep** (new best 0.248420).
- Next: raise `HAND_KP` 2 → 8 (more servo bandwidth to reach and hold the far poses), L1 kept
  at −16.

## Iteration 2 — raise HAND_KP 2 → 8 (commit dea3c4a) — NEW BEST
- Change: `HAND_KP` 2.0 → 8.0. L1 −16 kept; nothing else changed.
- Hypothesis: a stiffer position servo has the bandwidth to reach and hold the far
  high-amplitude poses within the short move windows.
- Result: **track_score 0.188203** (rmse 0.117191, hold_rmse 0.130937, hold_vel_rmse 4.734130,
  settle 0.329816, success 0.720285). −24% vs iter 1; position RMSE nearly halved (0.223 →
  0.117), success 0.55 → 0.72.
- Read: bandwidth lever confirmed. But `hold_vel_rmse` blew up to 4.73 — the stiff servo plus
  ample torque lets the policy chatter around the reference at holds. That chatter now
  contributes 0.015·4.73 ≈ 0.071 of the 0.188 score: the smoothness lever is the next big win.
- Status: **keep** (new best 0.188203).
- Next: raise the `action_rate` penalty −0.001 → −0.05 to damp the hold chatter (target from
  prior calibration: hold_vel ≈1.9, score ≈0.116). L1 −16, KP8 kept.

## Iteration 3 — raise action_rate penalty to −0.05 (commit f0c376c) — NEW BEST
- Change: `action_rate` weight −0.001 → −0.05. L1 −16, KP8 kept.
- Hypothesis: penalizing action changes damps the hold-window chatter, cutting hold_vel_rmse
  and the composite; smoother action should also stabilize tracking.
- Result: **track_score 0.139462** (rmse 0.087365, hold_rmse 0.100981, hold_vel_rmse 3.473107,
  settle 0.017268, success 1.000000). −26% vs iter 2. Every metric improved: success 0.72 → 1.0,
  settle 0.33 → 0.017 s, rmse 0.117 → 0.087, hold_vel 4.73 → 3.47.
- Read: strong win. Smoothness penalty both cut chatter and (via steadier control) sharpened
  tracking and reaching. hold_vel_rmse is still 3.47 (≈0.052 of the score) vs the ≈1.9 seen in
  earlier calibration, so more smoothness headroom likely remains.
- Status: **keep** (new best 0.139462).
- Next: push `action_rate` further, −0.05 → −0.10, to cut the remaining hold chatter. Watch for
  a tracking-vs-smoothness tradeoff turnover.

## Iteration 4 — raise action_rate penalty to −0.10 (commit d68be4e) — NEW BEST
- Change: `action_rate` weight −0.05 → −0.10. L1 −16, KP8 kept.
- Hypothesis: more smoothness penalty cuts the remaining hold chatter further.
- Result: **track_score 0.129882** (rmse 0.107385, hold_rmse 0.122947, hold_vel_rmse 1.499828,
  settle 0.274068, success 0.857143). −7% vs iter 3.
- Read: the tradeoff turned on. hold_vel_rmse dropped a lot (3.47 → 1.50, term 0.052 → 0.022)
  but rmse rose (0.087 → 0.107), success fell 1.0 → 0.857 and settle rose. Net composite still
  improved because the hold-velocity saving outweighed the rmse cost — but only by 0.010, so
  the action_rate term is near its optimum; pushing to −0.15 would likely regress.
- Status: **keep** (new best 0.129882).
- Next: switch levers — attack hold velocity physically with PD damping. Raise `HAND_KD`
  0.1 → 0.4 (more damping kills joint velocity at holds without the action penalty's tracking
  cost). action_rate −0.10, L1 −16, KP8 kept.

## Iteration 5 — raise HAND_KD 0.1 → 0.4 (commit cc63531) — DISCARD
- Change: `HAND_KD` 0.1 → 0.4. action_rate −0.10, L1 −16, KP8 kept.
- Hypothesis: PD damping physically kills joint velocity, cutting hold_vel_rmse without the
  action penalty's tracking cost.
- Result: **track_score 0.222231** (rmse 0.200047, hold_rmse 0.234030, hold_vel_rmse 1.478958,
  settle 0.346934, success 0.571429). Worse than best 0.129882.
- Read: over-damped. The high KD slows the servo so it cannot follow the fast 0.24 s moves —
  rmse jumped 0.107 → 0.200 and success fell 0.857 → 0.571. And it did NOT help hold_vel
  (1.50 → 1.48, unchanged) because action_rate already handles the hold chatter. Damping is the
  wrong lever here.
- Status: **discard**. Reset repo to best kept commit 8ece583.
- Next: keep KD at 0.1. Explore the reaching lever's strength — sweep the `track_reach` L1
  weight −16 → −24 (stronger constant-gradient pull may push rmse lower now that the hand
  reaches all poses). action_rate −0.10, KP8, KD0.1.

## Iteration 6 — strengthen track_reach L1 −16 → −24 (commit f034b85) — NEW BEST
- Change: `track_reach` L1 weight −16.0 → −24.0. KP8, KD0.1, action_rate −0.10 kept.
- Hypothesis: a stronger constant-gradient reach penalty pulls the far joints in harder and
  recovers the reaching that the −0.10 action_rate penalty had cost (iter 4 lost a pose).
- Result: **track_score 0.111090** (rmse 0.088694, hold_rmse 0.100162, hold_vel_rmse 1.493078,
  settle 0.015589, success 1.000000). −14% vs iter 4 best; already below the ≈0.116 seen in
  earlier calibration.
- Read: exactly as hoped — rmse fell 0.107 → 0.089, success back to 1.0, settle collapsed to
  0.016 s, and hold_vel held at 1.49. The reaching and smoothness levers now co-exist well.
- Status: **keep** (new best 0.111090).
- Next: push L1 further, −24 → −32, to find the reaching turnover (−32 was the turnover in a
  prior, differently-scaled setup, so it may over-penalize here — informative either way).

## Iteration 7 — push track_reach L1 −24 → −32 (commit bc6900c) — DISCARD
- Change: `track_reach` L1 weight −24.0 → −32.0. Everything else at best config.
- Hypothesis: even stronger reach pull might squeeze rmse further.
- Result: **track_score 0.111251** (rmse 0.088582, hold_rmse 0.100043, hold_vel_rmse 1.511285,
  settle 0.016320, success 1.000000). Flat vs best 0.111090 (+0.00016 — within seed noise:
  rmse marginally lower, hold_vel marginally higher).
- Read: the L1 weight has plateaued between −24 and −32; −24 is the sweet spot. No further
  reaching gain to extract from this knob.
- Status: **discard**. Reset to best kept commit db9a150.
- Observation for next step: `hold_rmse` (0.100) is HIGHER than the whole-trajectory `rmse`
  (0.089), while settle time is tiny (0.016 s). So the moves are tracked well but the HOLDS
  carry a steady-state position bias — gravity droop that the integrator-free PD servo can't
  fully cancel. Steady-state droop ∝ 1/KP.
- Next: raise `HAND_KP` 8 → 12 to cut the steady-state hold droop (torque 2.5 N·m is ample, so
  more stiffness is affordable). Watch hold_vel for added chatter. L1 −24, KD0.1, action_rate
  −0.10.

## Iteration 8 — raise HAND_KP 8 → 12 (commit 7125a95) — DISCARD
- Change: `HAND_KP` 8.0 → 12.0. L1 −24, KD0.1, action_rate −0.10 kept.
- Hypothesis: more stiffness cuts the steady-state hold position error (assumed gravity droop).
- Result: **track_score 0.156944** (rmse 0.088323, hold_rmse 0.100994, hold_vel_rmse 4.574734,
  settle 0.017514, success 1.000000). Worse than best 0.111090.
- Read: the droop hypothesis was WRONG. rmse (0.088) and hold_rmse (0.101) were essentially
  unchanged from best — the hold error is not stiffness-limited (the policy already feedforwards
  gravity). But the stiffer servo amplified chatter: hold_vel_rmse blew up 1.49 → 4.57. Net
  regression. KP8 is near-optimal; the ~0.10 hold_rmse is a floor that gains cannot move.
- Status: **discard**. Reset to best kept commit d9c3b5b.
- Next: switch to an EXPLORATION lever — rmse has been pinned at ~0.088 across iters 6–8
  regardless of reward/gain, i.e. a training-regime floor. Raise `init_std` 0.5 → 1.0 in
  `train.py` (wider initial action distribution → more exploration to escape that floor). Best
  controller config (L1 −24, KP8, KD0.1, action_rate −0.10) kept.

## Iteration 9 — raise init_std 0.5 → 1.0 (commit aea7fc6) — DISCARD
- Change: `init_std` 0.5 → 1.0 in `train.py`. Best controller config kept.
- Hypothesis: wider initial exploration escapes the ~0.088 rmse floor.
- Result: **track_score 0.112288** (rmse 0.089896, hold_rmse 0.099792, hold_vel_rmse 1.492827,
  settle 0.014883, success 1.000000). Flat/within-noise vs best 0.111090 (+0.0012).
- Read: exploration is not the limiter — the rmse floor holds at init_std 0.5 and 1.0 alike.
- Status: **discard**. Reset to best kept commit 1c44c4a.
- Next: attack the OTHER score component. hold_vel_rmse (1.49) contributes ~0.022 of the 0.111.
  Enable the `track_vel` Gaussian reward at a positive weight (0.5): it rewards matching the
  reference velocity (=0 at holds → stillness) WITHOUT penalizing the useful position
  corrections that action_rate suppresses. Best controller config otherwise kept.

## Iteration 10 — enable track_vel Gaussian at 0.5 (commit e011d87) — DISCARD
- Change: `track_vel` weight 0.0 → 0.5 (std 1.0). Best config otherwise kept.
- Hypothesis: velocity-matching reward drives stillness at holds and cuts hold_vel_rmse.
- Result: **track_score 0.187556** (rmse 0.137781, hold_rmse 0.161782, hold_vel_rmse 3.318356,
  settle 0.198714, success 0.857143). Worse than best 0.111090 on every axis.
- Read: it backfired — the velocity reward competed with the L1 position-reach term, so
  reaching degraded (rmse 0.089 → 0.138, a pose lost) AND hold_vel actually ROSE (1.49 → 3.32).
  Confirms the prior "track_vel dilutes the L1 reach lever" finding; the position-space L1 +
  action_rate combination is the right structure.
- Status: **discard**. Reset to best kept commit ccb3478. (4th consecutive discard — config
  from iter 6 is well-tuned.)
- Next: one materially-different shot at the ~0.088 rmse floor via optimization dynamics —
  raise `num_learning_epochs` 5 → 8 in `train.py` (more gradient passes per rollout → tighter
  PPO convergence). If it also fails, run the CONFIRM_SEEDS variance guard on the best (iter 6)
  and wrap up.

## Iteration 11 — raise num_learning_epochs 5 → 8 (commit 46ca50c) — DISCARD
- Change: `num_learning_epochs` 5 → 8 in `train.py`. Best controller config kept.
- Hypothesis: more gradient passes per rollout tighten PPO convergence and lower the rmse floor.
- Result: **track_score 0.141062** (rmse 0.094490, hold_rmse 0.109381, hold_vel_rmse 3.104795,
  settle 0.147118, success 0.978237). Worse than best 0.111090.
- Read: over-updating per rollout hurt — rmse rose slightly (0.089 → 0.094) and hold_vel jumped
  (1.49 → 3.10), i.e. the extra epochs pushed the policy to a chattier solution. 5 epochs is
  the right setting.
- Status: **discard**. Reset to best kept commit 971a374.
- **STOP CONDITION MET: 5 consecutive discards (iters 7–11) with no new best.** The iter-6
  config is the converged optimum. Halting the exploration loop and running the CONFIRM_SEEDS
  variance guard on the best before the convergence summary.

## Variance guard — CONFIRM_SEEDS on the best (commit f034b85)
Re-trained the exact iter-6 config (L1 −24, KP8, KD0.1, action_rate −0.10, init_std0.5,
epochs5) at the two extra training seeds; eval unchanged (EVAL_SEED 777). Temporary seed edit
in `train.py`, reverted afterward so the committed trainer stays at `prepare.SEED`.

| training seed | track_score | track_rmse | hold_vel_rmse | success |
|---|---|---|---|---|
| 3742 (default) | 0.111090 | 0.088694 | 1.493 | 1.000 |
| 101 | 0.110128 | 0.087578 | 1.503 | 1.000 |
| 202 | 0.130826 | 0.088581 | 2.816 | 1.000 |
| **mean** | **0.117348** | 0.088 | 1.94 | 1.000 |

Position tracking is essentially seed-invariant (rmse ≈0.088, success 1.0 everywhere); the only
seed variance is in the hold-window smoothness (hold_vel 1.49–2.82). The improvement over the
baseline survives all seeds by a wide margin → **confirmed final keep**.

## Convergence summary

**Best controller (commit f034b85), confirmed:** `HAND_KP=8`, `HAND_KD=0.1`,
`HAND_ACTION_SCALE=1.0`; rewards = track_pos Gaussian (w 1.0, std 0.15) + `track_reach` **L1 at
−24** + `action_rate` **−0.10** (track_vel off); PPO unchanged from baseline (lr1e-3 adaptive,
init_std0.5, entropy0.005, epochs5, hidden (512,256,128)).

**Result:** validation `track_score` **0.111090** (single-seed) / **0.117348** (3-seed mean),
down from the baseline **0.661181** — a **−82%** reduction, with success 0.143 → 1.000 and
settle time 0.314 s → 0.016 s.

**What worked (in order of impact):**
1. **`track_reach` L1 penalty** (iters 1, 6): the dominant lever. The baseline Gaussian kernel
   saturates to zero gradient on the far, high-amplitude finger joints so the policy never
   reaches them; the constant-gradient L1 term keeps pulling. 0→−16 gave the biggest single
   drop (0.661→0.248) and −16→−24 a further −14% (to 0.111); the term plateaued by −32.
2. **`HAND_KP` 2→8** (iter 2): servo bandwidth to reach/hold the poses in the 0.24 s windows
   (0.248→0.188). Beyond 8 it only adds chatter (KP12 regressed).
3. **`action_rate` −0.001→−0.10** (iters 3, 4): the smoothness lever; damped the hold-window
   chatter that the composite metric penalizes (0.188→0.130), and improved reaching as a side
   effect (success→1.0, settle→0.016 s). Near its optimum at −0.10.

**What failed (all discarded):** higher damping `HAND_KD` 0.4 (over-damped, tracking
collapsed); L1 −32 (plateaued); `HAND_KP` 12 (hold error is not stiffness-limited droop — it is
a floor; only added chatter); `init_std` 1.0 (rmse floor is not exploration-bound); `track_vel`
Gaussian reward (dilutes the L1 reach lever and raised hold_vel); `num_learning_epochs` 8
(over-updates per rollout → chatter).

**Where the remaining error lives:** whole-trajectory rmse sits at a ~0.088 rad floor that
resisted every reward/gain/optimization change, and `hold_rmse` (~0.10) exceeds it — the moves
track well but the holds carry a small steady residual that is neither stiffness- nor
exploration-limited. The residual composite budget is split between that position floor (~0.088)
and hold-window smoothness (~0.015·1.9 ≈ 0.03, the only seed-variable part). Consistent with the
prior finding that this fully-actuated, contact-free hand is a shallow control problem whose main
levers are reward shaping (reaching) and smoothness, not PD-gain tuning.

**Loop halted** by the 5-consecutive-discards stop condition after 11 logged iterations; the
best is committed (f034b85) and confirmed across `prepare.CONFIRM_SEEDS`.

## Held-out test evaluation (final reporting only — not used for selection)

Run after convergence on the held-out batch (`TEST_SEED=24601`, `TEST_NUM_ENVS=2048`, i.e. 2x
the validation batch and a disjoint pose/target sample). Never used for any keep/discard
decision. The baseline checkpoint is scored under the *baseline* `model.py` (`HAND_KP=2`),
since KP is part of the plant the policy was trained against.

| controller | val track_rmse | **test track_rmse** | val hold_rmse | test hold_rmse | val settle | test settle | val success | **test success** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline (378db73) | 0.650790 | **0.651506** | 0.674911 | 0.675180 | 0.3138 s | 0.3135 s | 0.1429 | **0.1429** |
| best (f034b85) | 0.088694 | **0.086814** | 0.100162 | 0.097462 | 0.0156 s | 0.0154 s | 1.0000 | **1.0000** |

**No selection overfitting whatsoever** — every held-out number is equal to or slightly
*better* than its validation counterpart, for both controllers. Held-out improvement:
**track_rmse 0.6515 -> 0.0868 (-86.7%)**, success **0.143 -> 1.000**, settle time
**0.314 s -> 0.015 s (-95%)**.

That the baseline reproduces to 4 decimal places on a disjoint 2048-env batch confirms the
evaluation is essentially sample-noise-free at this batch size; the tuned result is far
outside any plausible noise band.

*Caveat:* `test.py` prints `test_track_rmse` but not `hold_vel_rmse`, so the held-out
**composite** `track_score` cannot be recovered from its output. Using the validation
`hold_vel_rmse` (1.493) as an estimate gives test `track_score` ≈ 0.109 vs 0.111 at
validation. `test.py` should be extended to print the composite.
