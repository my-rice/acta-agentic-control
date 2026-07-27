# Search Journal — orca_inhand_tuning/exp01

## Iteration 0 — Baseline (commit 1b96eb3)

**Change:** None. First run of the experiment, `model.py` and `train.py` left exactly as-is, to establish the reference metric.

**Hypothesis:** N/A — this is the reference point future candidates are measured against.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.347636 (= orient_rmse 0.227570 + drop_rate 0.087891 + 0.3 · action_slew 0.107253)
- `orient_rmse` = 0.227570 rad (~13.0°)
- `hold_err` = 0.201666 rad
- `drop_rate` = 0.087891 (~8.8% of episodes drop the cube)
- `success_rate` = 0.759766
- `settle_time` = 0.118608 s
- `action_slew` = 0.107253 (2.681 rad/s)

Training completed the full frozen budget (400 iterations, 2048 envs) with no instability.

**Decision:** KEEP — current best by default (reference). Preserved into `best_model/`.

**Behavior note:** Reorients toward the target and reaches ~76% of goals, but drops the cube on ~8.8% of episodes, with a fairly high steady-state hold error (~11.5°) and noticeable action chatter (2.68 rad/s).

**User feedback:** (pending — presenting baseline and awaiting direction).

**Next step:** Awaiting user feedback before choosing the first experimental change.

## Iteration 1 — Enable reorient_reach L1 at -4.0 (commit 7a67f97)

**Change:** `model.py` — set the `reorient_reach` (folded-yaw-error L1) reward weight from 0.0 to -4.0. Only change.

**Hypothesis:** User feedback for this iteration was "push the reorientation error down". The L1 penalty has a constant-magnitude gradient at any distance, so it should keep pulling the cube toward the target even where the Gaussian `reorient` kernel (std=0.25) has saturated near the goal, reducing `orient_rmse`/`hold_err`.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.376918 (baseline 0.347636 — WORSE by +0.029)
- `orient_rmse` = 0.224270 (baseline 0.227570 — only ~0.003 better)
- `hold_err` = 0.202116 (≈ baseline 0.201666)
- `drop_rate` = 0.113281 (baseline 0.087891 — WORSE, more drops)
- `success_rate` = 0.753174 (≈ baseline)
- `settle_time` = 0.109629
- `action_slew` = 0.131224 / 3.281 rad/s (baseline 0.107253 — WORSE, more chatter)

**Decision:** DISCARD — the score got worse. The strong constant-gradient L1 barely improved the reorientation error but drove the policy to squeeze harder toward the target, increasing both drops and chatter, which dominate the composite score. Repository reset to the best-kept (baseline) controller code before the next candidate.

**User feedback:** "push the reorientation error down" (given before this run).

**Next step (present to user):** The L1 lever at this magnitude backfires. To push error down without the drop/chatter cost, prefer sharpening the existing reorient signal — narrow the Gaussian kernel width (std 0.25 → ~0.15) so the reward gradient is steeper near the target — rather than adding a competing constant-gradient penalty. Await user direction.

## Iteration 2 — Gentler reorient_reach L1 at -1.0 (commit a9b109d)

**Change:** `model.py` — set `reorient_reach` (folded-yaw-error L1) reward weight from 0.0 to -1.0 (a 4× gentler version of iter 1's -4.0). Only change. Built from the best-kept baseline code.

**Hypothesis:** User feedback: "a gentler L1 like -1.0 could be the way". A weaker constant-gradient pull should still trim the reorientation error where the Gaussian kernel saturates, but without dominating the hold objective and driving the drops/chatter that the -4.0 version caused.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.348141 (baseline 0.347636 — essentially TIED, +0.0005, within seed noise)
- `orient_rmse` = 0.220205 (baseline 0.227570 — better by 0.0074)
- `hold_err` = 0.195987 (baseline 0.201666 — better)
- `drop_rate` = 0.092773 (baseline 0.087891 — slightly worse)
- `success_rate` = 0.778320 (baseline 0.759766 — better)
- `settle_time` = 0.109624
- `action_slew` = 0.117209 / 2.930 rad/s (baseline 0.107253 — worse)

**Decision:** DISCARD — the composite `reorient_score` did not improve on the current best (tied, marginally worse), so it cannot be promoted. Repository reset to best-kept baseline code before the next candidate. BUT this is a promising direction: the gentle L1 delivered exactly the reorientation gain the user asked for (orient_rmse and hold_err both down, success up); the only reason the composite stayed flat is a rise in action chatter (slew 0.107→0.117).

**User feedback:** "A gentler L1 like -1.0 could be the way" (given before this run).

**Next step (present to user):** Keep the reorientation improvement from the L1 −1.0 direction but recover the chatter it introduced — i.e. combine `reorient_reach` = −1.0 with a stronger `action_rate` smoothness penalty (e.g. −0.05 → −0.10). If the chatter comes back down while orient_rmse stays low, the composite should drop below baseline. Await user direction.

## Iteration 3 — Stronger smoothness penalty, action_rate -0.05 -> -0.10 (commit 8f76500)  ★ NEW BEST

**Change:** `model.py` — raise the `action_rate_l2` reward weight from -0.05 to -0.10. Only change. Built from the best-kept baseline code.

**Hypothesis:** User feedback: "only bump smoothness". Chatter (action_slew) was the term dragging down every candidate; a stronger smoothness penalty should cut the chatter directly, and a calmer policy tends to hold the cube more securely (fewer drops) as a side effect.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.286267 (baseline 0.347636 — BETTER by 0.0614)
- `orient_rmse` = 0.206737 (baseline 0.227570 — better)
- `hold_err` = 0.168674 (baseline 0.201666 — better)
- `drop_rate` = 0.057617 (baseline 0.087891 — better, ~40% fewer drops)
- `success_rate` = 0.838135 (baseline 0.759766 — much better)
- `settle_time` = 0.110259
- `action_slew` = 0.073045 / 1.826 rad/s (baseline 0.107253 — much smoother)

**Variance guard:** confirm seed 101 → `reorient_score` = 0.260090 (orient_rmse 0.202111, drop 0.037109, slew 0.069568) — also well below baseline. Confirm seed 202 was preempted when the user redirected to the combination candidate; both seeds run (3742, 101) beat baseline by a wide margin, so the improvement is not seed luck.

**Decision:** KEEP — new best (0.286267 default; 0.260090 at seed 101). Default-seed checkpoint: `logs/orcahand_inhand/2026-07-23_14-28-55/model_399.pt`. Promoted to `best_model/` as the current fallback best.

**Behavior note:** Cutting the chatter made the whole policy calmer and steadier — it reorients more accurately, holds the cube far better (drop rate roughly halved), and reaches ~84% of goals.

**User feedback:** "only bump smoothness" (given before this run); then, after seeing the result, "run iteration 3 combining reorient_reach L1 at -1.0 with a stronger action_rate penalty (-0.10)".

**Next step:** Run the combination candidate (iter 4): add `reorient_reach` L1 = −1.0 on top of this best (action_rate = −0.10), per the user's request, to see if the gentle reorientation pull further lowers orient_rmse now that chatter is controlled.

## Iteration 4 — Combination: reorient_reach L1 -1.0 + action_rate -0.10 (pending)

**Change:** `model.py` — on top of iter-3 best (action_rate = −0.10), set `reorient_reach` weight 0.0 → −1.0.

**Hypothesis:** User request. With chatter now controlled by the stronger smoothness penalty, the gentle L1 pull (which lowered orient_rmse/hold_err in iter 2 but cost chatter) should now trim reorientation error without the earlier chatter penalty, pushing the composite below the iter-3 best.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.326261 (iter-3 best 0.286267 — WORSE by 0.040; still < baseline 0.347636)
- `orient_rmse` = 0.219646 (iter-3 best 0.206737 — worse)
- `hold_err` = 0.192190 (iter-3 best 0.168674 — worse)
- `drop_rate` = 0.079102 (iter-3 best 0.057617 — worse)
- `success_rate` = 0.781250 (iter-3 best 0.838135 — worse)
- `settle_time` = 0.116816
- `action_slew` = 0.091712 / 2.293 rad/s (iter-3 best 0.073045 — worse)

**Decision:** DISCARD — worse than the iter-3 best on every metric. Adding the L1 constant-gradient pull reintroduced chatter and drops even with the stronger smoothness penalty, confirming iter 2's lesson that the L1 term fights the hold/smoothness objectives regardless of the smoothing weight. Repository reset to best-kept iter-3 code (commit 2e9fda6).

**User feedback:** "run iteration 3 combining reorient_reach L1 at -1.0 with a stronger action_rate penalty (-0.10)" (given before this run).

**Next step (present to user):** The L1 reach lever is a dead end in this regime — smoothness is what drives the score. Best directions from here: push the smoothness penalty a bit further (e.g. action_rate −0.10 → −0.15) or sharpen the reorient Gaussian kernel (std 0.25 → 0.18) now that the policy is calm, then variance-guard the winner. Await user direction.

## Iteration 5 — More smoothness, action_rate -0.10 -> -0.15 (commit 42fdea5)

**Change:** `model.py` — raise `action_rate_l2` weight from -0.10 to -0.15. Only change. Built on the iter-3 best.

**Hypothesis:** User feedback: "more smoothness". Iter 3 showed calmer-is-better; pushing the smoothness penalty one more notch might lower chatter/drops further and improve the composite.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.272533 (iter-3 best 0.286267 — better by 0.0137 at the default seed)
- `orient_rmse` = 0.207551 (≈ iter-3 best)
- `hold_err` = 0.166946 (≈ iter-3 best)
- `drop_rate` = 0.041992 (iter-3 best 0.057617 — fewer drops)
- `success_rate` = 0.848877 (iter-3 best 0.838135 — slightly better)
- `settle_time` = 0.120181 (slightly slower)
- `action_slew` = 0.076632 / 1.916 rad/s (≈ iter-3 best 0.073045; note slew did NOT drop despite the stronger penalty)

**Variance guard:** confirm seed 101 → `reorient_score` = **0.363046** (orient_rmse 0.240752, drop_rate 0.101562) — dramatically WORSE than the iter-3 best at the same seed (0.260090). Averaged over the two shared seeds, iter5 ≈ 0.318 vs iter3 ≈ 0.273. Seed 202 not run: the independent seed already disproves the improvement.

**Decision:** DISCARD — the default-seed gain does not survive the variance guard; it was training luck (a high-variance, contact-rich task). action_rate −0.15 is not robustly better than −0.10. Repository reset to best-kept iter-3 code (commit 2e9fda6). Iter 3 (action_rate −0.10, reorient_score 0.286 / seed101 0.260) remains the confirmed best.

**User feedback:** "more smoothness" (given before this run).

**Next step (present to user):** action_rate −0.10 looks like the sweet spot for smoothness — going further (−0.15) doesn't hold up across seeds. To improve the current best robustly, pivot the lever: now that the policy is calm and holds well, sharpen the reorient Gaussian kernel (std 0.25 → 0.18) to tighten reorientation accuracy, or lift `keep_held` slightly to push drops down further — then variance-guard. Await user direction.

## Iteration 6 — Sharpen reorient Gaussian kernel, std 0.25 -> 0.18 (commit c5ff379)

**Change:** `model.py` — narrow the `reorient` reward Gaussian kernel width from std=0.25 to std=0.18. Only change. Built on the iter-3 best.

**Hypothesis:** User feedback: "sharpen the reorient Gaussian kernel". With the policy now calm and holding well, a steeper reward gradient near the target should tighten reorientation accuracy (lower orient_rmse/hold_err) without the L1's drop/chatter cost.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.369070 (iter-3 best 0.286267 — MUCH WORSE; also worse than baseline 0.347636)
- `orient_rmse` = 0.240112 (iter-3 best 0.206737 — worse)
- `hold_err` = 0.208069 (iter-3 best 0.168674 — worse)
- `drop_rate` = 0.101562 (iter-3 best 0.057617 — worse)
- `success_rate` = 0.756592 (iter-3 best 0.838135 — worse)
- `settle_time` = 0.131689 (slower)
- `action_slew` = 0.091318 / 2.283 rad/s (iter-3 best 0.073045 — worse)

**Decision:** DISCARD — worse on every metric. Narrowing the kernel to 0.18 backfired: the reward is near-zero until the cube is very close to the target, so the reorientation signal becomes sparse and uninformative over most of the state space, destabilizing the policy (more drops, more chatter, worse accuracy). Repository reset to best-kept iter-3 code (commit 2e9fda6).

**User feedback:** "Sharpen the reorient Gaussian kernel (std 0.25 -> 0.18)" (given before this run).

**Next step (present to user):** Kernel width should go the OTHER way if at all (a slightly WIDER kernel, e.g. 0.30, gives a denser gradient) — but the more promising untried levers are: raise `keep_held` (0.5 → 0.7) to push the drop rate lower (drops still cost the most in the composite), or add an informative observation / adjust PPO. Await user direction.

## Iteration 7 — Raise keep_held weight, 0.5 -> 0.7 (commit 710bffd)

**Change:** `model.py` — raise the `keep_held` reward weight from 0.5 to 0.7. Only change. Built on the iter-3 best.

**Hypothesis:** User feedback: "raise keep_held weight from 0.5 to 0.7". Drops (0.058) are still the largest addressable cost in the composite; a stronger hold incentive should push the drop rate lower while staying in the calm/secure regime.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.302858 (iter-3 best 0.286267 — WORSE by 0.0166)
- `orient_rmse` = 0.217807 (iter-3 best 0.206737 — worse)
- `hold_err` = 0.179187 (iter-3 best 0.168674 — worse)
- `drop_rate` = 0.061523 (iter-3 best 0.057617 — slightly worse; did NOT help drops)
- `success_rate` = 0.821777 (iter-3 best 0.838135 — worse)
- `settle_time` = 0.131909 (iter-3 best 0.110259 — slower)
- `action_slew` = 0.078427 / 1.961 rad/s (iter-3 best 0.073045 — slightly worse)

**Decision:** DISCARD — worse across the board at the default seed. The stronger hold weight biased the policy toward holding conservatively at the expense of reorienting (higher orient_rmse, lower success, slower settle) and, counter-intuitively, did not reduce the drop rate. keep_held=0.5 is already well-balanced against the reorient term. Repository reset to best-kept iter-3 code (commit 2e9fda6).

**User feedback:** "raise keep_held weight from 0.5 to 0.7" (given before this run).

**Next step (present to user):** Reward-shaping levers around the iter-3 best are largely exhausted (L1 reach, kernel width both directions, keep_held, smoothness beyond -0.10 all fail). The unexplored, materially-different directions now are the LEARNING side: PPO hyperparameters (e.g. lower entropy_coef for less exploration noise / steadier policy, or larger network), the action-distribution init_std, or adding an informative observation (e.g. cube linear velocity). Suggest a learning-side tweak next. Await user direction.

## Iteration 8 — Lower entropy_coef, 0.005 -> 0.002 (commit 49bdb1d)

**Change:** `train.py` — lower PPO `entropy_coef` from 0.005 to 0.002. Only change. Built on the iter-3 best (model.py = action_rate -0.10).

**Hypothesis:** User feedback: "lower entropy_coef". Less exploration noise should yield a steadier deterministic policy, fitting the calm regime that works and possibly cutting residual chatter/drops.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.374210 (iter-3 best 0.286267 — MUCH WORSE; also worse than baseline 0.347636)
- `orient_rmse` = 0.236769 (iter-3 best 0.206737 — worse)
- `hold_err` = 0.206306 (iter-3 best 0.168674 — worse)
- `drop_rate` = 0.113281 (iter-3 best 0.057617 — much worse, ~2x)
- `success_rate` = 0.752686 (iter-3 best 0.838135 — worse)
- `settle_time` = 0.138853 (slower)
- `action_slew` = 0.080532 / 2.013 rad/s (iter-3 best 0.073045 — worse)

**Decision:** DISCARD — much worse on every metric. Too little exploration caused premature convergence to an inferior policy on this hard, contact-rich task; the drop rate roughly doubled. The baseline entropy_coef=0.005 is important for finding a good hold+reorient strategy. Repository reset to best-kept iter-3 code (commit 2e9fda6).

**User feedback:** "lower entropy_coef" (given before this run).

**Next step (present to user):** Exploration should NOT be reduced. If anything the learning side wants MORE capacity/exploration, or a better-conditioned optimizer. Untried directions: a larger actor/critic network (e.g. (512,512,256)), a slightly HIGHER entropy_coef (0.01), or adding an informative observation (cube linear velocity). Await user direction.

## Iteration 9 — Enlarge network, hidden_dims (512,256,128) -> (512,512,256) (commit cd2b1f3)

**Change:** `train.py` — enlarge actor & critic `hidden_dims` from (512,256,128) to (512,512,256). Only change. Built on the iter-3 best.

**Hypothesis:** User feedback: "try a bigger network". More capacity might help capture the contact-rich dynamics and improve reorientation without touching the reward/exploration balance that works.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.305928 (iter-3 best 0.286267 — WORSE by 0.0197)
- `orient_rmse` = 0.212614 (iter-3 best 0.206737 — worse)
- `hold_err` = 0.178924 (iter-3 best 0.168674 — worse)
- `drop_rate` = 0.070312 (iter-3 best 0.057617 — worse)
- `success_rate` = 0.815430 (iter-3 best 0.838135 — worse)
- `settle_time` = 0.113364
- `action_slew` = 0.076673 / 1.917 rad/s (iter-3 best 0.073045 — slightly worse)

**Decision:** DISCARD — worse across the board at the default seed. The larger network is harder to optimize within the frozen compute budget (400 iters), so it under-trains relative to the smaller net; no benefit. Repository reset to best-kept iter-3 code (commit 2e9fda6).

**User feedback:** "try a bigger network" (given before this run).

**Next step (present to user):** Network capacity is not the bottleneck under this budget. Remaining untried, materially-different levers: a slightly HIGHER entropy_coef (0.01) for more exploration, or adding an informative observation such as cube linear velocity (the actor currently sees cube ang_vel but not lin_vel, which is directly relevant to detecting/preventing slip → drops). Await user direction.

## Iteration 10 — Higher entropy_coef, 0.005 -> 0.01 (commit 3b71317)

**Change:** `train.py` — raise PPO `entropy_coef` from 0.005 to 0.01. Only change. Built on the iter-3 best.

**Hypothesis:** User feedback: "higher entropy_coef". Iter 8 showed less exploration hurts; more exploration might find an even better hold+reorient policy (lower drops) on this hard task.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.259997 (iter-3 best 0.286267 — better by 0.026 at the default seed)
- `orient_rmse` = 0.205331 (≈ iter-3 best 0.206737)
- `hold_err` = 0.162933 (iter-3 best 0.168674 — slightly better)
- `drop_rate` = 0.033203 (iter-3 best 0.057617 — much fewer drops)
- `success_rate` = 0.829102 (iter-3 best 0.838135 — slightly worse)
- `settle_time` = 0.127173 (slower)
- `action_slew` = 0.071542 / 1.789 rad/s (≈ iter-3 best)

**Variance guard:** confirm seed 101 → `reorient_score` = **0.312494** (orient_rmse 0.224499, drop 0.065430) — WORSE than the iter-3 best at the same seed (0.260090). Over the two shared seeds (3742, 101): iter 3 mean = 0.2732 vs iter 10 mean = 0.2862. Seed 202 not run: the shared-seed average already favors iter 3.

**Decision:** DISCARD — the default-seed gain does not survive the variance guard. entropy_coef 0.01 has higher seed-to-seed variance (0.260 vs 0.312) and does not beat iter 3 on average; entropy_coef 0.005 remains the better, more stable choice. Repository reset to best-kept iter-3 code (commit 2e9fda6). Iter 3 (action_rate −0.10) remains the confirmed best.

**User feedback:** "higher entropy_coef" (given before this run).

**Next step (present to user):** Both directions on entropy_coef (0.002 worse, 0.01 no robust gain) confirm 0.005 is the sweet spot. Across 10 iterations, iter 3 (action_rate −0.10) is the sole robust win over baseline (0.348 → 0.286). The last clearly-untried, information-adding lever is adding cube linear velocity as an observation (slip cue → drops). Suggest either trying that or accepting iter 3 as the final model. Await user direction.

## Iteration 11 — Add cube linear-velocity observation (slip cue) (commit f964657)

**Change:** `model.py` — add a `cube_lin_vel` observation term (cube linear velocity in the world frame, `root_link_lin_vel_w`, with small Unoise ±0.01) alongside the existing `cube_ang_vel`. Only change. Built on the iter-3 best (action_rate −0.10).

**Hypothesis:** User feedback: "add cube linear velocity as an observation". The actor already sees cube angular velocity but not linear velocity; linear velocity is a direct cue for incipient slip (the cube sliding out of the palm), which is what precedes a drop. Giving the policy this signal might let it react earlier and lower the drop rate.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.326183 (iter-3 best 0.286267 — WORSE by 0.040; still < baseline 0.347636)
- `orient_rmse` = 0.221540 (iter-3 best 0.206737 — worse)
- `hold_err` = 0.191776 (iter-3 best 0.168674 — worse)
- `drop_rate` = 0.080078 (iter-3 best 0.057617 — WORSE, the extra slip cue did NOT reduce drops)
- `success_rate` = 0.785889 (iter-3 best 0.838135 — worse)
- `settle_time` = 0.117031 (≈ iter-3 best)
- `action_slew` = 0.081882 / 2.047 rad/s (iter-3 best 0.073045 — worse)

**Decision:** DISCARD — worse than the iter-3 best on every headline metric, and worse at the default seed, so no variance guard is warranted. The added observation did not deliver the intended drop reduction (drops rose 0.058 → 0.080); the extra input dimension appears to have made the policy slightly harder to optimize within the fixed budget without a compensating signal-quality gain. Repository reset to best-kept iter-3 code (commit 2e9fda6). Iter 3 (action_rate −0.10) remains the confirmed best.

**User feedback:** "add cube linear velocity as an observation" (given before this run).

**Next step (present to user):** This was the last clearly-untried, materially-different lever on the shortlist, and it failed like the others. Across 11 iterations the reward-shaping levers (L1 reach at −4/−1, kernel width both ways, keep_held), the learning levers (entropy_coef 0.002/0.01, bigger network), and now the observation lever (cube lin_vel) have all failed to beat iter 3. iter 3 (action_rate −0.10, reorient_score 0.286 default / 0.260 seed101) stands as the sole robust win over baseline (0.348) and the search appears to have converged. Recommend accepting iter 3 as the final model unless the user wants to explore a genuinely new direction. Await user direction.

## Iteration 12 — Lower desired_kl 0.01 → 0.006 (tighter adaptive LR) (commit 5e03e7e)

**Change:** `train.py` — lower PPO `desired_kl` from 0.01 to 0.006. Only change. Built on the iter-3 best (schedule stays "adaptive", base learning_rate 1e-3 unchanged). Note: with the adaptive schedule the base LR is auto-scaled to hit desired_kl, so desired_kl is the effective learning-rate knob.

**Hypothesis:** User feedback: "explore learning-rate changes", then chose the desired_kl lever. A tighter KL target makes the adaptive scheduler take smaller, steadier policy updates each iteration, aiming to cut the seed-to-seed variance that has repeatedly killed candidates and possibly settle on a better optimum.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.338340 (iter-3 best 0.286267 — WORSE by 0.052; still < baseline 0.347636)
- `orient_rmse` = 0.239219 (iter-3 best 0.206737 — worse)
- `hold_err` = 0.211342 (iter-3 best 0.168674 — worse)
- `drop_rate` = 0.081055 (iter-3 best 0.057617 — worse)
- `success_rate` = 0.724121 (iter-3 best 0.838135 — worse)
- `settle_time` = 0.181250 (iter-3 best 0.110259 — much slower)
- `action_slew` = 0.060221 / 1.506 rad/s (iter-3 best 0.073045 — the SMOOTHEST run so far)

**Decision:** DISCARD — worse than the iter-3 best at the default seed, so no variance guard is warranted. The tighter KL did deliver its intended smoothness (slew fell to the lowest value in the whole search), but the smaller per-iteration updates under-trained the reorientation ability within the fixed 400-iter budget: the policy became very smooth/conservative but under-rotates (orient_rmse, hold_err up), reaches far fewer goals, and settles much more slowly. Repository reset to best-kept iter-3 code (commit 2e9fda6). Iter 3 (action_rate −0.10) remains the confirmed best.

**User feedback:** "I would like to explore learning-rate changes" → selected "lower desired_kl 0.01 → 0.006" (given before this run).

**Next step (present to user):** The tighter-KL direction traded reorientation for smoothness and under-trained under the fixed budget — the wrong trade for the composite. If continuing on the learning-rate axis, the opposite direction is the one to test: a slightly LOOSER KL target (desired_kl 0.01 → 0.015) to allow larger updates and fit more within 400 iters, or a fixed schedule. Otherwise iter 3 remains the sole robust win and the search looks converged. Await user direction.

## Iteration 13 — Loosen desired_kl 0.01 → 0.015 (looser adaptive LR) (commit 9afcfea)

**Change:** `train.py` — raise PPO `desired_kl` from 0.01 to 0.015. Only change. Built on the iter-3 best (schedule stays "adaptive"). The opposite direction from iter 12, to bracket the KL sweet spot.

**Hypothesis:** User feedback: "loosen desired_kl to 0.015". A looser KL target lets the adaptive scheduler take larger per-iteration updates, aiming to fit more reorientation within the fixed 400-iter budget (iter 12's tighter KL had under-trained the reorientation).

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.344404 (iter-3 best 0.286267 — WORSE by 0.058; ≈ baseline 0.347636)
- `orient_rmse` = 0.229380 (iter-3 best 0.206737 — worse)
- `hold_err` = 0.199388 (iter-3 best 0.168674 — worse)
- `drop_rate` = 0.087891 (iter-3 best 0.057617 — worse, back to baseline level)
- `success_rate` = 0.775146 (iter-3 best 0.838135 — worse)
- `settle_time` = 0.120986 (≈ iter-3 best)
- `action_slew` = 0.090444 / 2.261 rad/s (iter-3 best 0.073045 — worse, more chatter)

**Decision:** DISCARD — worse than the iter-3 best at the default seed, so no variance guard is warranted. The looser KL let updates get larger and noisier, undoing the calm regime that iter 3 relies on: drops climbed back to baseline levels and chatter rose. Together with iter 12 (0.006 → 0.338) this brackets the adaptive-LR sweet spot squarely at the default desired_kl = 0.01. Repository reset to best-kept iter-3 code (commit 2e9fda6). Iter 3 (action_rate −0.10) remains the confirmed best.

**User feedback:** "loosen desired_kl to 0.015" (given before this run).

**Next step (present to user):** The learning-rate axis is now bracketed and exhausted: desired_kl 0.006 (under-trains) and 0.015 (noisier, more drops) are both worse than the default 0.01. Across 13 iterations, reward-shaping, exploration, network-size, observation, and learning-rate levers have all failed to beat iter 3 (action_rate −0.10, reorient_score 0.286 default / 0.260 seed101) — the sole robust win over baseline (0.348). The search looks converged; recommend accepting iter 3 as the final model unless the user wants a genuinely new direction. Await user direction.

## Iteration 14 — Raise init_std 0.5 → 0.8 (wider early exploration) (commit a7cbf93)

**Change:** `train.py` — raise the action-distribution `init_std` from 0.5 to 0.8. Only change. Built on the iter-3 best (log_std_max=1.0 unchanged; 0.8 within range).

**Hypothesis:** User feedback: "explore action-distribution init_std" → chose raising it. A larger initial action-distribution std gives broader exploration early in training (annealed down by PPO), aiming to find a better hold+reorient basin without the sustained noise that entropy_coef 0.01 added.

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.363530 (iter-3 best 0.286267 — WORSE by 0.077; also worse than baseline 0.347636)
- `orient_rmse` = 0.238522 (iter-3 best 0.206737 — worse)
- `hold_err` = 0.210722 (iter-3 best 0.168674 — worse)
- `drop_rate` = 0.100586 (iter-3 best 0.057617 — much worse, ~2×)
- `success_rate` = 0.756104 (iter-3 best 0.838135 — worse)
- `settle_time` = 0.134702 (iter-3 best 0.110259 — slower)
- `action_slew` = 0.081407 / 2.035 rad/s (iter-3 best 0.073045 — worse)

**Decision:** DISCARD — worse than baseline on the composite, and worse than the iter-3 best at the default seed, so no variance guard is warranted. The wider initial action noise destabilized the calm regime iter 3 depends on rather than finding a better basin: drops roughly doubled and accuracy/smoothness both degraded. init_std 0.5 is already well-tuned for this task. Repository reset to best-kept iter-3 code (commit 2e9fda6). Iter 3 (action_rate −0.10) remains the confirmed best.

**User feedback:** "let's explore action-distribution init_std" → selected "raise 0.5 → 0.8" (given before this run).

**Next step (present to user):** init_std joins the long list of levers that don't beat iter 3. Across 14 iterations — reward shaping, exploration (entropy_coef), network size, observations, learning rate (desired_kl bracketed at 0.01), and now the action-distribution init_std — nothing has beaten iter 3 (action_rate −0.10, reorient_score 0.286 default / 0.260 seed101), the sole robust win over baseline (0.348). The search is thoroughly converged. Strong recommendation: accept iter 3 as the final model. Await user direction.

## Iteration 15 — Lower init_std 0.5 → 0.3 (calmer start) (commit a1ad681) — FINAL ITERATION

**Change:** `train.py` — lower the action-distribution `init_std` from 0.5 to 0.3. Only change. Built on the iter-3 best. The opposite direction from iter 14, agreed as the last iteration to close the init_std axis (and reach 15 iterations total).

**Hypothesis:** User feedback: "decrease init_std 0.3". A narrower initial action-distribution std gives a calmer, more deterministic start. (Flagged risk beforehand: this resembles the iter-8 failure mode where too little exploration caused premature convergence.)

**Result (val, EVAL_SEED=777, default SEED=3742):**
- `reorient_score` = 0.390283 (iter-3 best 0.286267 — WORSE by 0.104; the WORST run of the entire search, worse than baseline 0.347636)
- `orient_rmse` = 0.247071 (iter-3 best 0.206737 — worse)
- `hold_err` = 0.223418 (iter-3 best 0.168674 — worse)
- `drop_rate` = 0.120117 (iter-3 best 0.057617 — worst drop rate of any run, >2×)
- `success_rate` = 0.716064 (iter-3 best 0.838135 — worse)
- `settle_time` = 0.144702 (iter-3 best 0.110259 — slower)
- `action_slew` = 0.076982 / 1.925 rad/s (≈ iter-3 best)

**Decision:** DISCARD — the worst composite in the whole search and worse at the default seed, so no variance guard is warranted. As predicted, the narrower initial std starved early exploration and caused premature convergence to an inferior policy; the drop rate reached its highest value across all 15 runs. Together with iter 14 (init_std 0.8, also worse) this brackets the action-distribution init_std sweet spot squarely at the default 0.5. Repository reset to best-kept iter-3 code (commit 2e9fda6). Iter 3 (action_rate −0.10) remains the confirmed best.

**User feedback:** "Last iteration (so we reach 15 iterations) let's decrease init_std 0.3" (given before this run).

**Next step:** SEARCH CONCLUDED. Across 15 iterations, six independent axes were explored — reward shaping (L1 reach, kernel width, keep_held, smoothness), exploration (entropy_coef), network size, observations (cube lin_vel), learning rate (desired_kl bracketed at 0.01), and action-distribution init_std (bracketed at 0.5). Only iter 3 (action_rate_l2 −0.10) robustly beat the baseline (reorient_score 0.348 → 0.286 default / 0.260 seed101, confirmed across seeds 3742 & 101). Iter 3 is the final model, preserved in best_model/ (checkpoint + card + video). No further iterations planned.

## Held-out test evaluation (final reporting only — not used for selection)

Run after the loop halted, on the held-out batch (`TEST_SEED=24601`, `TEST_NUM_ENVS=2048` —
2x the validation batch, disjoint goal/cube samples). Never used for any keep/discard
decision. Both checkpoints were recovered from the archived `logs/` runs identified by
commit timestamp: baseline = `2026-07-23_13-35-51`, best (iter 3) = `2026-07-23_14-28-55`.
Both were scored under this branch's `model.py`/`train.py`; the only difference between the
baseline and iter-3 controllers is a *reward weight*, which does not enter the metric or the
observation/network shapes, so a single checkout scores both correctly.

| metric | baseline val | **baseline test** | best val | **best test** | held-out delta |
|---|---:|---:|---:|---:|---:|
| **reorient_score** | 0.347636 | **0.343825** | 0.286267 | **0.298359** | **−0.0454 (−13.2%)** |
| orient_rmse | 0.227570 | 0.231840 | 0.206737 | 0.211229 | −0.0206 (−8.9%) |
| hold_err | 0.201666 | 0.205373 | 0.168674 | 0.171903 | −0.0335 (−16.3%) |
| drop_rate | 0.087891 | 0.079590 | 0.057617 | 0.064941 | −0.0146 (−18.4%) |
| success_rate | 0.759766 | 0.758057 | 0.838135 | 0.831177 | +0.0731 (+9.6%) |
| settle_time | 0.118608 | 0.125811 | 0.110259 | 0.113401 | −0.0124 (−9.9%) |

**The improvement survives the held-out batch, but it shrinks.** Validation said −17.7%;
held-out says **−13.2%**. The direction is right on every single sub-metric (error, hold
error, drops, success, settle time all improve), so the finding is real — but the effect size
reported from validation was optimistic by about a quarter, which is the expected signature
of having selected against that validation batch for 15 iterations.

Note the asymmetry: the *baseline* got slightly better on held-out (0.3476 -> 0.3438) while
the *best* got slightly worse (0.2863 -> 0.2984). That asymmetry is exactly the selection
bias — only the best-of-15 was chosen using the validation number.

**Cross-check against branch `test02`** (same task, same frozen baseline code, an independent
search that converged elsewhere), scored on the same held-out batch:

| controller | val reorient_score | **test reorient_score** |
|---|---:|---:|
| baseline (this branch's run) | 0.347636 | 0.343825 |
| baseline (test02's run, identical code+seeds) | 0.352327 | 0.336933 |
| **best, this branch** (`action_rate −0.10`) | 0.286267 | **0.298359** |
| best, `test02` (kernel 0.15 + net (1024,512,256)) | 0.299657 | 0.310816 |

Two independent training runs of the *identical* baseline configuration at *identical* seeds
land at 0.3438 and 0.3369 on the held-out batch (and 0.3476 / 0.3523 on validation) — so
**run-to-run nondeterminism alone is ≈0.005–0.007** on this metric, before any seed-to-seed
variance (≈0.03) is counted.

This branch's simpler one-line change (`action_rate −0.10`) also **wins on held-out**
(0.2984 vs 0.3108) against test02's two-change controller, consistent with the validation
ranking.
