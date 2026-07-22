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

## Iteration 1 — enable reorient_reach L1 at -1.0

- **Change:** set `reorient_reach` (folded-yaw-error L1) weight 0.0 → -1.0 in `model.py`.
  Commit `49594bc`.
- **Hypothesis:** a constant-gradient penalty keeps pulling the cube to target where the
  Gaussian kernel has saturated, lowering steady-state hold error.
- **Result:** reorient_score=0.261919 (rmse=0.204302, hold_err=0.180147,
  drop_rate=0.057617, success=0.802246, settle=0.102744). WORSE than baseline on every
  axis. During training reorient_reach sat around -0.27 and `dropped` was elevated.
- **Decision:** DISCARD (0.2619 > best 0.2308). Reverting `model.py` to the best kept
  code before the next candidate.
- **Behavior note (from metrics):** the L1 push made the policy manipulate more
  aggressively, raising both yaw error and the drop rate — the anti-drop/reorient balance
  tipped the wrong way.
- **Self-feedback (acting as the human):** "That lever backfired — it destabilized the
  grasp. Drop the L1 and instead sharpen the existing Gaussian reorient kernel (smaller
  std) so the reward gradient is strongest right near the target, without adding a term
  that encourages shoving the cube."
- **Next step:** iter 2 — narrow the reorient Gaussian kernel std 0.25 → 0.15.

## Iteration 2 — narrow reorient Gaussian std 0.25 -> 0.15

- **Change:** reorient reward kernel std 0.25 → 0.15 in `model.py`. Commit `ff9fb31`.
- **Hypothesis:** a sharper kernel puts the strongest reward gradient right at the target,
  cutting steady-state error without the destabilizing push of the L1 lever.
- **Result:** reorient_score=0.264927 (rmse=0.207310, hold_err=0.177094,
  drop_rate=0.057617, success=0.831055, settle=0.091797). WORSE than baseline: end-of-hold
  success rose slightly (0.831 vs 0.827) but whole-trajectory rmse and drop_rate both rose.
- **Decision:** DISCARD (0.2649 > best 0.2308). Reverting to best kept code.
- **Behavior note (from metrics):** sharper reward makes the policy chase the target harder,
  which again tips the grasp — drops up. Same failure mode as iter 1: reorient pressure
  fights keeping the cube held.
- **Self-feedback (acting as the human):** "Two reorient-pressure changes in a row both
  raised the drop rate. The real bottleneck is the reorient-vs-hold balance, not the
  reorient reward shape. Attack drops directly: raise the keep_held weight so the policy
  is rewarded more for cradling the cube while it turns it."
- **Next step:** iter 3 — raise `keep_held` weight 0.5 → 1.0.

## Iteration 3 — raise keep_held weight 0.5 -> 1.0

- **Change:** `keep_held` reward weight 0.5 → 1.0 in `model.py`. Commit `f3b687b`.
- **Hypothesis:** rewarding cradling the cube more strongly cuts the drop rate (which the
  two reorient-pressure changes had raised) without hurting reorientation.
- **Result (primary seed 3742):** reorient_score=0.208934 (rmse=0.191356, hold_err=0.157404,
  drop_rate=0.017578, success=0.836914, settle=0.104766). BETTER than baseline 0.230753 on
  every axis; drop_rate nearly halved (0.0176 vs 0.0352).
- **Decision:** new best on the primary seed → running the VARIANCE GUARD at
  CONFIRM_SEEDS (101, 202) before a final keep.
- **Behavior note:** as hypothesized, the stronger hold reward stabilizes the grasp so the
  cube is dropped far less, and reorientation did not regress.
- **Self-feedback (acting as the human):** "This is the right direction — the balance was
  the bottleneck. Confirm it across seeds, and if it holds, next try nudging keep_held a
  bit further or adding mild exploration to see if we can push the hold error down too."
- **Variance guard:** FAILED. Trained the same code at seeds 101 and 202 and scored on the
  frozen eval batch: seed101=0.257019 (drop 0.0518), seed202=0.269142 (drop 0.0557).
  3-seed mean = 0.245032, WORSE than baseline 0.230753; both confirm seeds are individually
  worse than baseline too. The primary-seed 0.2089 was seed luck.
- **Final decision:** DISCARD. Best stays baseline (0.230753). Reverting `model.py`.
- **Self-feedback (acting as the human):** "Good that the guard caught this — the win didn't
  survive reseeding. This task's seed noise is large (~0.03-0.06 in the score), so tiny or
  lucky gains are untrustworthy. From here I need changes with an effect clearly bigger than
  that noise floor, and I should keep confirming across seeds. Next, try a learning-side lever
  (more exploration) rather than another small reward tweak."
- **Next step:** iter 4 — raise PPO `entropy_coef` 0.005 → 0.015 for more exploration.

## Iteration 4 — raise entropy_coef 0.005 -> 0.015

- **Change:** PPO `entropy_coef` 0.005 → 0.015 in `train.py`. Commit `1d451f4`.
- **Hypothesis:** more exploration finds a more robust reorientation policy (gains bigger
  than the seed-noise floor).
- **Result:** reorient_score=0.252740 (rmse=0.225396, hold_err=0.198071, drop_rate=0.027344,
  success=0.746826, settle=0.195518). WORSE than baseline: accuracy dropped (success 0.747
  vs 0.827) and settle time roughly doubled.
- **Decision:** DISCARD (0.2527 > 0.2308). Reverting `train.py`.
- **Behavior note:** the noisier policy wanders more — it keeps the cube (drop 0.027) but is
  slower and less precise at hitting the target yaw.
- **Self-feedback (acting as the human):** "Over-exploration backfired. Reward and
  exploration nudges are all inside the noise. Try a capacity lever next — a bigger
  actor/critic net might learn a more precise controller and give a win above the noise."
- **Next step:** iter 5 — enlarge the network (512,256,128) → (512,512,256).

## Iteration 5 — enlarge network (512,256,128) -> (512,512,256)

- **Change:** actor/critic `hidden_dims` (512,256,128) → (512,512,256) in `train.py`.
  Commit `acdd751`.
- **Hypothesis:** more capacity learns a more precise controller and gives a win above
  the seed-noise floor.
- **Result:** reorient_score=0.312693 (rmse=0.221872, hold_err=0.199880, drop_rate=0.090820,
  success=0.772461, settle=0.115454). WORSE than baseline 0.230753 on every axis; drop_rate
  nearly tripled (0.091 vs 0.035).
- **Decision:** DISCARD (0.3127 > best 0.2308). The bigger net did not help within the frozen
  400-iter budget — more likely it needs more data to fit, so at fixed budget it underfit/
  destabilized (drops up).
- **NOTE (loop interruption):** the run stopped after committing+scoring iter5 but BEFORE
  journaling the discard and reverting `train.py`. This left HEAD's net at (512,512,256)
  while `best_model/model.pt` is the baseline (512,256,128), so `view_policy.py` (which
  rebuilds the net from the current `train.py`) could no longer load best_model. Fixed by
  reverting `hidden_dims` back to (512,256,128); render verified working again.
- **Self-feedback (acting as the human):** "Capacity didn't beat the noise floor either — four
  straight discards. Every lever tried (reward shape, exploration, capacity) is inside the
  ~0.03-0.06 seed noise. Stop nibbling: the render also revealed the HITL video is a single
  lucky num_envs=1 draw, so my qualitative reads have been unreliable. Next: (a) make the
  render representative (hard/multi-env), and (b) attack the real residual, hold-window drift,
  with a lever big enough to clear the noise, confirmed across seeds."
- **Best stays:** baseline (0.230753), commit `8d820c1`.

## Iteration 6 — smoothness: action_rate -0.001 -> -0.05 + metric redefinition

- **Motivation (real human feedback this time):** after confirming the baseline actually
  solves the task, the user observed the fingers VIBRATE ("far from human-like, probably
  huge actions"). Probe (`probe_actions.py`) on the deterministic policy confirmed a
  bang-bang controller: direction-reversal 0.61/step, |action| p95=1.39 (saturating the
  ±5 clip), slew 8.08 rad/s. Root cause: smoothness essentially unpenalized
  (action_rate_l2 weight only -0.001) and training action-std saturated at 1.0.
- **Change:** `action_rate_l2` reward weight -0.001 -> -0.05 in `model.py`.
- **Sweep (`tune_smoothness.py`, train+eval+chatter):**
  - w=-0.02 @3742: score 0.301, slew 3.24, reversal 0.35.
  - w=-0.05 @3742: score 0.259, slew 2.43, reversal 0.295  <- dominates -0.02 on both.
  - w=-0.10 @3742: score 0.276, slew 2.00, reversal 0.242  (1 seed; diminishing returns).
  - Variance guard, 3-seed means {3742,101,202}: baseline score 0.244 / slew 7.46 /
    reversal 0.60  vs  -0.05 score 0.277 / slew 2.50 / reversal 0.29. Smoothness win is
    ROBUST and tight (slew 2.43/2.60/2.46); task cost ~+0.033 (mostly drop 4.3%->6.4%).
- **Key point:** the OLD metric (rmse+drop) could not see smoothness, so it would DISCARD
  -0.05 as a regression. Per the user's decision, the metric was redefined to VALUE
  smoothness.
- **Metric change (frozen from here):** `reorient_score = orient_rmse + DROP_LAMBDA*drop_rate
  + SMOOTH_LAMBDA*action_slew`, SMOOTH_LAMBDA=0.3, where `action_slew` = mean per-step
  |Δaction| of the deterministic policy (measured in `score_checkpoint`). Calibrated so a
  baseline buzz (slew~0.32) costs ~0.10 and a smooth policy (~0.10) costs ~0.03.
- **Under the NEW metric (eval 777):** baseline ~0.322 (rmse .191 + drop .033 + .3*.323),
  -0.05 ~0.28-0.30 (rmse .207 + drop .064 + .3*.099). -0.05 WINS on the stable ~0.068
  smoothness margin.
- **Decision:** KEEP. New best = ar-0.05 @ seed 3742. Promoted to `best_model/` (model.pt +
  policy.mp4 re-rendered). MODEL_CARD updated.
- **Follow-up flagged:** the frozen eval has ~±0.02-0.03 run-to-run NONDETERMINISM (GPU
  contact solver), concentrated in drop_rate — scoring the same ckpt twice gave 0.277 then
  0.301. `action_slew` is stable. Consider averaging N eval rollouts (or seeding the sim
  RNG) to shrink this noise, since it is comparable to the task-lever effect sizes and has
  been making single-seed reorient_score reads unreliable throughout the search.
- **Self-feedback (acting as the human):** "First iteration that produced a clearly
  worthwhile, visible behavior change. The metric now matches what I actually want. Next,
  either push smoothness a touch more (-0.1, confirm across seeds) or de-noise the eval so
  future accuracy tweaks are trustworthy."
