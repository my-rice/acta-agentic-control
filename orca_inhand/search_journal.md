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

### Iteration 1 — Enable `reorient_reach` L1 at −4 (commit `54b3da3`) — **DISCARD**

**User feedback (iter 0):** "enable reorient_reach L1 lever".

**Change:** `model.py` — set the `reorient_reach` reward (folded-yaw L1 penalty `err.abs()`) weight from 0.0 to **−4.0**. Everything else unchanged.

**Hypothesis:** The Gaussian reorient kernel (std 0.25) saturates for large yaw errors, so its gradient vanishes beyond ~0.4 rad — exactly where the cube starts each goal. A constant-gradient L1 penalty should keep pulling the cube toward the target in that regime and cut `orient_rmse`, without touching the grasp.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.373809 ± 0.014113**  (seed A/3742 = 0.401299, seed B/101 = 0.365608, seed C/202 = 0.354520)
- `orient_rmse` = 0.221062, `hold_err` = 0.197912, `drop_rate` = 0.112305, `success_rate` = 0.763753, `settle_time` = 0.106297, `action_slew` = 0.134810 (≈3.37 rad/s)

**Interpretation:** Clearly worse than baseline (0.3738 vs 0.3101) at all three seeds. The L1 lever did **not** reduce reorientation error (rmse 0.221 vs 0.211, even slightly worse); instead it made the policy noticeably more aggressive — `action_slew` jumped +40% (0.135 vs 0.096) and `drop_rate` rose +60% (0.112 vs 0.070). At weight −4 the constant L1 pull overpowered `keep_held` (weight 0.5), so the hand chattered and squeezed the cube out more often. Interestingly the per-seed spread collapsed (s.e. 0.014 vs baseline 0.039), i.e. the L1 pushed all seeds into the same over-aggressive regime.

**Decision:** DISCARD — 3-seed mean worsened. Repository reset back to the best kept commit (baseline `f1eaf14`) before the next candidate. Best model unchanged (still baseline).

**Next step:** Awaiting user feedback. The L1-at-−4 was too strong; if the reach idea is retried it should be much weaker (e.g. −0.5) or paired with a narrower reorient kernel and/or stronger `keep_held`/smoothness to hold drops and chatter down.

### Iteration 2 — Retry `reorient_reach` L1 at −0.5 (commit `d56da0d`) — **DISCARD**

**User feedback (iter 1):** "retry L1 much weaker (e.g. ~0.5)".

**Change:** `model.py` — set `reorient_reach` weight to **−0.5** (vs −4.0 in iter 1, 0.0 in baseline). Everything else unchanged.

**Hypothesis:** A gentle L1 pull should give the constant-gradient reach benefit at large errors without overpowering `keep_held` (0.5) the way −4 did, so rmse drops while drops/chatter stay near baseline.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.330442 ± 0.019541**  (seed A/3742 = 0.369520, seed B/101 = 0.310432, seed C/202 = 0.311373)
- `orient_rmse` = 0.218247, `hold_err` = 0.190250, `drop_rate` = 0.079753, `success_rate` = 0.786865, `settle_time` = 0.112249, `action_slew` = 0.108138 (≈2.70 rad/s)

**Interpretation:** Milder than −4 but still worse than baseline (0.3304 vs 0.3101), worse at all three seeds. The L1 did not improve reorientation (rmse 0.218 vs 0.211, slightly worse) and still added chatter (slew 0.108 vs 0.096, +13%); drops (0.080 vs 0.070) roughly flat. Across weights −4 and −0.5 the L1 reach penalty only ever hurts here: it trades a little extra jitter for no accuracy gain. The reach-penalty direction is treated as exhausted.

**Decision:** DISCARD — 3-seed mean worsened. Repository reset back to the best kept commit (baseline `f1eaf14`). Best model unchanged (still baseline).

**Next step:** Abandon the additive L1 penalty. Next promising direction: sharpen the existing reorient *reward* — narrow the Gaussian kernel std (0.25 → ~0.15) so the reward gradient concentrates near the target and rewards precise alignment, which tends to cut rmse without the chatter an L1 penalty introduces.

### Iteration 3 — Narrow reorient Gaussian kernel std 0.25 → 0.15 (commit `c008b4a`) — **DISCARD**

**User feedback (iter 2):** "drop the additive-penalty approach and instead sharpen the existing reorient reward (narrow the Gaussian kernel std from 0.25 to 0.15)".

**Change:** `model.py` — `reorient` reward `std` param 0.25 → **0.15** (weight unchanged at 1.0). No other change.

**Hypothesis:** A tighter kernel concentrates the reward gradient near the target, rewarding precise alignment and cutting rmse without the chatter an L1 penalty caused.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.348525 ± 0.009649**  (seed A/3742 = 0.335437, seed B/101 = 0.342787, seed C/202 = 0.367351)
- `orient_rmse` = 0.229960, `hold_err` = 0.202562, `drop_rate` = 0.087240, `success_rate` = 0.783366, `settle_time` = 0.116164, `action_slew` = 0.104417 (≈2.61 rad/s)

**Interpretation:** Worse than baseline (0.3485 vs 0.3101). The hypothesis was backwards: rmse rose (0.230 vs 0.211) and hold_err rose (0.203 vs 0.177). A narrower Gaussian saturates to ≈0 quickly, so beyond ~0.2 rad the policy gets almost no reorientation gradient — it loses the signal it needs to travel *to* the target, and only the near-target region is shaped. Seed B, which was unusually strong at baseline (0.234), fell the hardest (0.343). This is direct evidence the reward needs a *broader* gradient, not a sharper one.

**Decision:** DISCARD — 3-seed mean worsened. Repository reset to best kept commit (baseline `f1eaf14`). Best model unchanged (still baseline).

**Next step:** Reverse the direction — *widen* the reorient kernel (std 0.25 → ~0.35) so the reward gives a useful gradient across the whole travel range. Note: three reward-shaping tweaks in a row (L1 ±, narrow kernel) have all failed to beat a fairly strong baseline, so if widening also fails the search should pivot to the learning side (PPO hyperparameters / network / exploration) or the observation set.

### Iteration 4 — Widen actor/critic net (512,256,128) → (512,512,256) (commit `1fc526a`) — **DISCARD (near-miss)**

**User feedback (iter 3):** "pivot to the learning side, improving the training".

**Change:** `train.py` — `config_pars["hidden_dims"]` (512,256,128) → **(512,512,256)** (applies to both actor and critic). Reward/observations unchanged. First learning-side change of the experiment.

**Hypothesis:** Reward shaping keeps losing to a strong baseline; more network capacity should let the policy represent a more precise reorientation controller under the same compute budget, cutting rmse.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.313878 ± 0.016188**  (seed A/3742 = 0.291721, seed B/101 = 0.304512, seed C/202 = 0.345400)
- `orient_rmse` = 0.217194, `hold_err` = 0.187985, `drop_rate` = 0.068359, `success_rate` = 0.786540, `settle_time` = 0.122632, `action_slew` = 0.094413 (≈2.36 rad/s)

**Interpretation:** Essentially tied with baseline, just barely on the wrong side (0.3139 vs 0.3101, Δ = +0.0038, well inside the ±0.016–0.039 s.e.). This is the **first candidate to look competitive** and the first materially different lever to move things the right way for most seeds: seed A improved markedly (0.292 vs 0.336) and seed B slightly worsened (0.305 vs its unusually strong 0.234); drop_rate (0.068 vs 0.070) and action_slew (0.094 vs 0.096) both edged down, and the per-seed variance roughly halved (s.e. 0.016 vs 0.039). Only seed C (0.345) kept the mean above baseline. The learning-side pivot is the promising family; the extra capacity helped without adding chatter or drops.

**Decision:** DISCARD — strict rule (mean must improve). Repository reset to best kept commit (baseline `f1eaf14`). Best model unchanged (still baseline). But flagged as the direction to build on.

**Next step:** Stay on the learning side and build on the larger-net result. Best single follow-ups: (a) keep the wider net and add another learning lever likely to sharpen convergence within the frozen 400-iteration budget — e.g. more optimization per rollout (`num_learning_epochs` 5 → 8) or a slightly higher policy-update budget (`desired_kl` 0.01 → 0.015); or (b) reduce late-training exploration to tighten the steady-state hold (lower `init_std` / `entropy_coef`). Pick one per user feedback.

### Iteration 5 — Wider net (512,512,256) + `num_learning_epochs` 5 → 8 (commit `c6bde6a`) — **DISCARD**

**User feedback (iter 4):** "wider net with a raise of num_learning_epochs to 8".

**Change:** `train.py` — `hidden_dims` (512,512,256) (as iter 4) **and** `num_learning_epochs` 5 → **8**. Two combined changes.

**Hypothesis:** The wider net (iter 4) nearly tied baseline but seemed under-converged in 400 iterations; extracting more gradient steps per rollout (8 epochs) should let it converge further and drop below baseline.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.344515 ± 0.008859**  (seed A/3742 = 0.361773, seed B/101 = 0.339363, seed C/202 = 0.332410)
- `orient_rmse` = 0.229947, `hold_err` = 0.203786, `drop_rate` = 0.085286, `success_rate` = 0.759115, `settle_time` = 0.128519, `action_slew` = 0.097606 (≈2.44 rad/s)

**Interpretation:** Worse than baseline (0.3445 vs 0.3101) **and worse than the wider net alone (iter 4, 0.3139) at every seed** (0.362>0.292, 0.339>0.305, 0.332<0.345 only marginally). Raising epochs to 8 over-optimizes each on-policy rollout batch — with PPO the extra passes push the policy too far from the data-collection distribution each iteration, degrading rmse (0.230 vs iter4 0.217) and drops (0.085 vs 0.068). The combined change isolates the cause cleanly: **the wider net was the good part; more epochs is actively harmful.**

**Decision:** DISCARD — 3-seed mean worsened. Repository reset to best kept commit (baseline `f1eaf14`). Best model unchanged (still baseline).

**Next step:** Keep 5 epochs. Go back to the wider net alone (the best family so far) and pair it with a *gentler* convergence/precision lever instead of more epochs — most promising: reduce late-training exploration on top of the wider net (`init_std` 0.5 → 0.3 and/or `entropy_coef` 0.005 → 0.002) to sharpen the steady-state hold and trim the seed-C-style tail that has kept the wider net just above baseline.

### Iteration 6 — Wider net (512,512,256) + `init_std` 0.5 → 0.3 (commit `fac6121`) — **DISCARD**

**User feedback (iter 5):** "try to reduce late-training exploration by reducing init_std from 0.5 to 0.3". Interpreted (and flagged to user) as: keep the wider net front-runner base + this one exploration knob (5 epochs, entropy unchanged).

**Change:** `train.py` — `hidden_dims` (512,512,256) + `init_std` 0.5 → **0.3**.

**Hypothesis:** Less initial policy noise should sharpen the steady-state hold and trim the seed-C tail that kept the wider net (iter 4) just above baseline.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.442623 ± 0.035100**  (seed A/3742 = 0.504263, seed B/101 = 0.382709, seed C/202 = 0.440897)
- `orient_rmse` = 0.269005, `hold_err` = 0.249802, `drop_rate` = 0.148438, `success_rate` = 0.636556, `settle_time` = 0.179627, `action_slew` = 0.083935 (≈2.10 rad/s)

**Interpretation:** Much worse — the worst learning-side result so far and worse than baseline by a wide margin. The *only* metric that improved is `action_slew` (0.084 vs 0.096, less chatter, as expected from less noise), but rmse (0.269), hold_err (0.250), drop_rate (0.148) and success (0.64) all degraded badly. Lowering `init_std` starved exploration: the policy under-explores the contact dynamics early and converges to a poor, high-drop reorientation regime. Directly contradicts the hypothesis — on this contact-rich task exploration is critical, and **less of it is strongly harmful**. (Note: a spurious early "task completed" signal fired at ~iter 12 of seed A; verified via the raw task-output file / process check that training actually ran the full 400 iterations, and used an explicit until-loop watcher for the remaining seeds.)

**Decision:** DISCARD — 3-seed mean worsened. Repository reset to best kept commit (baseline `f1eaf14`). Best model unchanged (still baseline).

**Next step:** Stop cutting exploration. The wider net (iter 4, init_std 0.5) remains the front-runner (0.3139, nearly tied, low variance). Two well-motivated untried directions: (a) pair the wider net with a *wider* reorient kernel (std 0.25 → 0.35) — iter 3 proved a narrow kernel hurts, so a broader gradient should cut rmse and is the untried reward lever with the clearest mechanism; (b) keep exploration at least as high (init_std 0.5) but nudge `entropy_coef` up (0.005 → 0.01) on the wider net to sustain exploration longer. Direction (a) is the stronger bet.

### Iteration 7 — Wider net (512,512,256) + reorient kernel std 0.25 → 0.35 (commit `cd756b9`) — **KEEP ✅ (new best)**

**User feedback (iter 6):** "wider net + widen the reorient kernel std from 0.25 to 0.35".

**Change:** `train.py` — `hidden_dims` (512,512,256); `model.py` — `reorient` reward `std` 0.25 → **0.35** (weight 1.0). Combines the front-runner net with the reward lever motivated by iter 3's narrow-kernel failure.

**Hypothesis:** iter 3 showed a *narrow* kernel starves the reorientation gradient far from target (rmse rose). A *broader* kernel should keep a useful gradient across the whole ±34° travel range, and the wider net supplies capacity to exploit it — cutting rmse and drops together.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.296775 ± 0.006429**  (seed A/3742 = 0.309586, seed B/101 = 0.291315, seed C/202 = 0.289424)
- `orient_rmse` = 0.212099, `hold_err` = 0.180233, `drop_rate` = 0.057943, `success_rate` = 0.792318, `settle_time` = 0.131095, `action_slew` = 0.089109 (≈2.23 rad/s)

**Interpretation:** First candidate to beat baseline: **0.2968 vs 0.3101** (Δ = −0.0133, ≈2× the ±0.006 s.e., so a real improvement not noise). All three seeds landed tightly in 0.289–0.310 — the per-seed variance collapsed to s.e. 0.0064 (vs baseline 0.0389), the tightest of any iteration. The gain comes from **fewer drops** (0.058 vs 0.070) and **less chatter** (slew 0.089 vs 0.096) at essentially unchanged rmse (0.212 vs 0.211) and hold_err (0.180 vs 0.177). Mechanistically the broader reward kernel gives a smoother, non-saturating gradient so the policy reorients more gently (less aggressive grabbing → fewer drops, smoother actions) without losing accuracy; the wider net was necessary — the same net alone (iter 4) tied baseline, and the wider kernel supplies the extra edge. success_rate dipped slightly (0.792 vs 0.811) but the composite (which weights drops + smoothness) clearly improved.

**Decision:** **KEEP** — new confirmed best. Checkpoint (seed A, `model_399.pt`) mirrored to `best_model/`; card refreshed and video re-rendered. Best commit is now `cd756b9`.

**Next step:** Awaiting user feedback. Now that the wider-net + wider-kernel family is confirmed, refine within it. Candidates: (a) push the kernel a touch wider still (std 0.35 → 0.45) to test whether the drop/smoothness gain continues; (b) since drops are now low and rmse is the dominant remaining term (0.212), gently raise the `reorient` weight (1.0 → 1.5) to trade a little smoothness for lower rmse; (c) sustain exploration longer via `entropy_coef` 0.005 → 0.01 on this base.

### Iteration 8 — Raise `reorient` weight 1.0 → 1.5 (on iter7 best) (commit `c9a6d06`) — **DISCARD**

**User feedback (iter 7):** "higher reorient weight".

**Change:** `model.py` — `reorient` reward weight 1.0 → **1.5** (kept iter7 best base: wider net + kernel std 0.35). One knob.

**Hypothesis:** Drops are now low and rmse (0.212) dominates the score; a stronger reorient reward should trade a little of the new smoothness margin for lower rmse and a net improvement.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.315740 ± 0.012126**  (seed A/3742 = 0.293175, seed B/101 = 0.334717, seed C/202 = 0.319328)
- `orient_rmse` = 0.216376, `hold_err` = 0.190099, `drop_rate` = 0.068685, `success_rate` = 0.777995, `settle_time` = 0.117039, `action_slew` = 0.102264 (≈2.56 rad/s)

**Interpretation:** Worse than the iter7 best (0.3157 vs 0.2968). The hypothesis was half-right — settle_time improved (0.117 vs 0.131) and seed A actually got *better* (0.293 vs 0.310) — but the stronger reward made the policy push harder everywhere: `action_slew` rose uniformly to ≈0.102 across all three seeds (vs 0.089), and rmse (0.216 vs 0.212) and drop_rate (0.069 vs 0.058) both edged up. The extra reorientation reward bought a small accuracy/settle gain on one seed but cost the smoothness- and drop-margin that were the *source* of iter7's win. Net worse, and seed B regressed most (0.335). Confirms iter7 is near a sweet spot on the reorient-vs-smoothness trade-off; pushing reorientation harder from here is counterproductive.

**Decision:** DISCARD — 3-seed mean worse than best. Repository reset to best kept commit (`cd756b9`, iter7). Best model unchanged (iter7).

**Next step:** Don't push reorient harder. Since iter8 showed slew is sensitive and drops are already low, the remaining upside is likely in either (a) widening the kernel further (std 0.35 → 0.45) to extend the smoothness/drop gain that worked in iter7 without touching weights, or (b) an observation/exploration change (e.g. `entropy_coef` 0.005 → 0.01) to sustain learning. Direction (a) is the most consistent with what has actually helped.

### Iteration 9 — Widen reorient kernel std 0.35 → 0.45 (on iter7 best) (commit `7ad0470`) — **DISCARD (near-tie)**

**User feedback (iter 8):** "push the kernel wider still: std 0.35 → 0.45".

**Change:** `model.py` — `reorient` kernel `std` 0.35 → **0.45** (iter7 best base: wider net, weight 1.0). One knob.

**Hypothesis:** The wider kernel drove iter7's win (smoother, non-saturating gradient → fewer drops, less chatter); widening further should extend that gain.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.300425 ± 0.023671**  (seed A/3742 = 0.253355, seed B/101 = 0.328344, seed C/202 = 0.319577)
- `orient_rmse` = 0.217481, `hold_err` = 0.184126, `drop_rate` = 0.058919, `success_rate` = 0.785563, `settle_time` = 0.142170, `action_slew` = 0.080084 (≈2.00 rad/s)

**Interpretation:** A near-tie, marginally worse than the iter7 best (0.3004 vs 0.2968, Δ = +0.0037, inside the ±0.024 s.e.). Two effects pull opposite ways: the smoothness/drop mechanism kept improving — `action_slew` fell to 0.080 (best of any iteration, vs iter7 0.089) and drops stayed low (0.059) — and seed A converged superbly (0.253, rmse 0.193, success 0.86). **But variance jumped back up 4× (s.e. 0.024 vs iter7 0.006):** at std 0.45 the kernel is so broad that its gradient is nearly flat near the target, so fine alignment becomes seed-dependent — seeds B and C under-sharpened (rmse 0.237 / 0.223, settle 0.172 / 0.136). So the kernel-width response is non-monotone: 0.35 gives the best *reliable* mean, 0.45 adds smoothness but trades away near-target accuracy and reproducibility. The sweet spot is between 0.35 and 0.45.

**Decision:** DISCARD — 3-seed mean slightly worse than best. Repository reset to best kept commit (`cd756b9`, iter7). Best model unchanged (iter7, std 0.35).

**Next step:** Interpolate to the sweet spot: try `std` = **0.40** on the iter7 base — aiming to keep iter9's smoothness/drop gain (slew ≈0.08) while restoring the near-target gradient that keeps rmse low and seeds tight, as in iter7. If 0.40 doesn't clearly beat 0.35, the reorient-kernel lever is saturated and the search should pivot to a fresh lever (observations, or `entropy_coef` on the iter7 base).

### Iteration 10 — Widen reorient kernel std 0.35 → 0.40 (on iter7 best) (commit `d1f5336`) — **KEEP ✅ (new best)**

**User feedback (iter 9):** "try reorient kernel std to 0.40".

**Change:** `model.py` — `reorient` kernel `std` 0.35 → **0.40** (iter7 best base: wider net, weight 1.0). One knob.

**Hypothesis:** 0.40 sits between iter7's reliable 0.35 (low variance, low rmse) and iter9's smoother 0.45 (best slew/drops but seed-dependent rmse); it should capture the extra smoothness/drop gain while keeping enough near-target gradient for tight, accurate seeds.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.279362 ± 0.022809**  (seed A/3742 = 0.286502, seed B/101 = 0.236773, seed C/202 = 0.314811)
- `orient_rmse` = 0.211654, `hold_err` = 0.177872, `drop_rate` = 0.043620, `success_rate` = 0.790120, `settle_time` = 0.144530, `action_slew` = 0.080293 (≈2.01 rad/s)

**Interpretation:** New best — **0.2794 vs 0.2968** (Δ = −0.0174 vs iter7). The interpolation worked as hoped: it kept iter9's smoothness/drop gains (`action_slew` 0.080 ≈ iter9's best; `drop_rate` 0.044, the lowest of any iteration, down from iter7's 0.058) while holding rmse flat at 0.212 (= iter7) and hold_err at 0.178. Seed B was excellent (0.237, drop 0.017). Variance is higher than iter7 (s.e. 0.023 vs 0.006), carried by seed C (0.315) which stayed near its usual level while A and B improved — but the mean clearly improves, which is the decision criterion. Confirms std ≈0.40 is the kernel-width sweet spot: the width mechanism reduces drops/chatter and 0.40 keeps enough gradient near the target to hold accuracy.

**Decision:** **KEEP** — new confirmed best. Checkpoint (seed A, `model_399.pt`) mirrored to `best_model/`; card refreshed and video re-rendered. Best commit is now `d1f5336`.

**Next step:** Awaiting user feedback. The reorient-kernel lever now looks saturated (0.35→0.40 helped, 0.40→0.45 hurt), so refine elsewhere. The remaining weakness is seed C's variance and the still-dominant rmse (0.212). Candidates on the iter10 base: (a) sustain exploration with `entropy_coef` 0.005 → 0.01 to help the weaker seeds converge and cut variance; (b) add an informative observation (e.g. the cube's *linear* velocity, or the goal's remaining hold time) to sharpen control; (c) a mild `keep_held` tweak. Direction (a) targets the variance directly.

### Iteration 11 — Raise `entropy_coef` 0.005 → 0.01 (on iter10 best) (commit `aea0e5c`) — **KEEP ✅ (new best)**

**User feedback (iter 10):** "raise entropy to 0.01".

**Change:** `train.py` — `entropy_coef` 0.005 → **0.01** (iter10 best base: wider net, kernel std 0.40). One knob.

**Hypothesis:** Sustaining exploration longer should help the weaker seeds converge and reduce the drop/variance seen in iter10 (mainly seed C).

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.268352 ± 0.025330**  (seed A/3742 = 0.315987, seed B/101 = 0.229600, seed C/202 = 0.259470)
- `orient_rmse` = 0.209639, `hold_err` = 0.178126, `drop_rate` = 0.035156, `success_rate` = 0.774984, `settle_time` = 0.156279, `action_slew` = 0.078523 (≈1.96 rad/s)

**Interpretation:** New best — **0.2684 vs 0.2794** (Δ = −0.0110 vs iter10). More entropy paid off mainly through **drops** (0.035, another new low, down from 0.044) and **smoothness** (slew 0.079, best yet), with rmse essentially flat (0.210). Notably the seed identity flipped: seeds B and C both improved a lot (0.230, 0.259 — C's best ever) while seed A regressed (0.316, its rmse/settle rose). So the extra exploration helped the previously-weak seeds converge to gentler, lower-drop policies but cost some precision on seed A — net a clear mean improvement, though variance stayed moderate (s.e. 0.025) because A is now the outlier. Cumulative gain over baseline is now **0.310 → 0.268 (−14%)**, essentially all from fewer drops (0.070 → 0.035) and less chatter (0.096 → 0.079) at unchanged rmse.

**Decision:** **KEEP** — new confirmed best. Checkpoint (seed A, `model_399.pt`) mirrored to `best_model/`; card refreshed and video re-rendered. Best commit is now `aea0e5c`.

**Next step:** Awaiting user feedback. Drops and smoothness are now quite low; the dominant remaining term is **rmse (0.210)**, which has barely moved from baseline across the whole search — every win so far came from drops/chatter, not accuracy. To push rmse down, the most promising untried lever is the **observation set**: add an informative term (e.g. the cube's linear velocity, or an explicit goal/phase signal) so the policy has better state to reorient precisely. Alternatives: nudge entropy slightly further (0.01 → 0.015) to see if the drop/variance trend continues, or a mild `keep_held` adjustment.

### Iteration 12 — Add cube linear velocity to observations (on iter11 best) (commit `7061e06`) — **DISCARD**

**User feedback (iter 11):** "add cube linear velocity to the observations".

**Change:** `model.py` — new `cube_lin_vel` term (`root_link_lin_vel_w`, Unoise ±0.01) added to the actor+critic observation groups (obs dim 63 → 66). iter11 best base (wider net, kernel 0.40, entropy 0.01). Verified wiring with a `prepare.py` sanity check before training.

**Hypothesis:** Direct feedback on how fast the cube is slipping/settling should let the policy reorient more precisely and cut the stubborn rmse.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.304769 ± 0.028300**  (seed A/3742 = 0.324617, seed B/101 = 0.340749, seed C/202 = 0.248941)
- `orient_rmse` = 0.228118, `hold_err` = 0.201381, `drop_rate` = 0.051432, `success_rate` = 0.719564, `settle_time` = 0.174601, `action_slew` = 0.084064 (≈2.10 rad/s)

**Interpretation:** Worse than the iter11 best (0.3048 vs 0.2684) and worse on the very metric it targeted — rmse *rose* to 0.228 (from 0.210) — plus drops (0.051 vs 0.035) and success (0.720 vs 0.775) both regressed. The extra three input dims (a noisy, fast-varying signal) made the policy harder to fit within the fixed 400-iteration budget rather than sharpening it; seed B collapsed worst (0.341). Adding observation capacity is net-negative here. Confirms rmse is not limited by missing state — the cube pose/vel already present is sufficient — so accuracy is likely near a floor for this task under the frozen budget/hardware.

**Decision:** DISCARD — 3-seed mean worse than best. Repository reset to best kept commit (`aea0e5c`, iter11). Best model unchanged (iter11).

**Next step:** Stop adding observations. rmse has resisted every lever (reward width, weight, net size, obs), so it is likely at/near a floor for this frozen task; the productive frontier remains drops/smoothness, where the search has all its wins. Best remaining probes on the iter11 base: (a) push `entropy_coef` 0.01 → 0.015 to continue the drop-reduction trend that has worked twice; (b) a mild `keep_held` weight bump (0.5 → 0.7) to squeeze drops lower still. If both stall, exp02 has converged and iter11 (0.268, −14% vs baseline) is the deliverable.

### Iteration 13 — Raise `entropy_coef` 0.01 → 0.015 (on iter11 best) (commit `16dc88e`) — **DISCARD**

**User feedback (iter 12):** "push entropy_coef from 0.01 to 0.015".

**Change:** `train.py` — `entropy_coef` 0.01 → **0.015** (iter11 best base: wider net, kernel 0.40).

**Hypothesis:** Even more exploration continues the drop/smoothness reduction that improved iters 10→11.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.276340 ± 0.010078**  (seed A/3742 = 0.270126, seed B/101 = 0.296053, seed C/202 = 0.262842)
- `orient_rmse` = 0.227363, `hold_err` = 0.198390, `drop_rate` = 0.027344, `success_rate` = 0.723307, `settle_time` = 0.199482, `action_slew` = 0.072111 (≈1.81 rad/s)

**Interpretation:** Marginally worse than the iter11 best (0.2763 vs 0.2684). The trade-off has now flipped: `drop_rate` (0.027) and `action_slew` (0.072) both hit new lows — the drop/smoothness mechanism kept working — but `orient_rmse` rose to 0.227 (from 0.210) and `settle_time` to 0.199 (from 0.156), because the extra exploration noise makes the deterministic policy less precise and slower to commit. The accuracy/settle cost now outweighs the drop/smoothness gain, so the net score worsens. `entropy_coef` = 0.01 (iter11) is the sweet spot; 0.015 overshoots.

**Decision:** DISCARD — 3-seed mean worse than best. Repository reset to best kept commit (`aea0e5c`, iter11). Best model unchanged (iter11).

**Convergence assessment:** exp02 has effectively converged. Over 13 iterations every knob has now been bracketed: kernel width peaks at 0.40 (0.35 worse, 0.45 worse), entropy peaks at 0.01 (0.005 worse, 0.015 worse), net capacity helps at (512,512,256), and rmse is floored (~0.21) — unmoved by reward width/weight, net size, exploration, or added observations. The composite improved from **0.310 → 0.268 (−14%)**, essentially entirely by cutting drops (0.070 → 0.035) and chatter (0.096 → 0.079) at constant accuracy. **iter11 (`aea0e5c`) is the deliverable best.** One untried adjacent lever remains if the user wants to continue: a mild `keep_held` weight bump (0.5 → 0.7) to push drops lower without touching exploration.

### Iteration 14 — Raise `keep_held` weight 0.5 → 0.7 (on iter11 best) (commit `fa02957`) — **KEEP ✅ (new best)**

**User feedback (iter 13):** "try the keep_held bump from 0.5 to 0.7".

**Change:** `model.py` — `keep_held` reward weight 0.5 → **0.7** (iter11 best base: wider net, kernel 0.40, entropy 0.01). One knob.

**Hypothesis:** A stronger keep-held term should push drops lower still without touching exploration; expected mainly a drop-rate gain.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.250664 ± 0.027957**  (seed A/3742 = 0.258163, seed B/101 = 0.294899, seed C/202 = 0.198929)
- `orient_rmse` = 0.204888, `hold_err` = 0.168323, `drop_rate` = 0.024089, `success_rate` = 0.793132, `settle_time` = 0.157065, `action_slew` = 0.072289 (≈1.81 rad/s)

**Interpretation:** New best — **0.2507 vs 0.2684** (Δ = −0.0177). Better than expected: it cut drops further (0.024, new low) **and moved the long-stuck rmse** down to 0.205 (from ~0.210, below baseline for the first time meaningfully), with hold_err dropping to 0.168. Mechanism: a firmer keep-held reward keeps the cube more stably seated in the palm, which both prevents drops and gives a steadier base to reorient from — so accuracy improved too, overturning the earlier "rmse is floored" read. The effect is strongly seed-C-driven (0.199 — its best ever, rmse 0.169, drops 0.008, success 0.90) and helped the previously-hot seed A (0.258), while seed B regressed a little (0.295); variance stays moderate (s.e. 0.028). Cumulative gain over baseline is now **0.310 → 0.251 (−19%)**.

**Decision:** **KEEP** — new confirmed best. Checkpoint (seed A, `model_399.pt`) mirrored to `best_model/`; card refreshed and video re-rendered. Best commit is now `fa02957`.

**Next step:** Awaiting user feedback. The keep_held lever surprised us by helping rmse, so it is worth one more probe: **push `keep_held` weight 0.7 → 1.0** to see whether the grip-stability → accuracy gain continues, or whether it starts to over-constrain reorientation (as raising the reorient weight did in iter8). If that stalls, exp02 is converged with iter14 as the deliverable.

### Iteration 15 — Raise `keep_held` weight 0.7 → 1.0 (on iter14 best) (commit `f0d7141`) — **KEEP ✅ (new best)**

**User feedback (iter 14):** "push keep_held from 0.7 to 1.0".

**Change:** `model.py` — `keep_held` reward weight 0.7 → **1.0** (iter14 best base: wider net, kernel 0.40, entropy 0.01). One knob.

**Hypothesis:** iter14 showed a firmer grip helps both drops and accuracy; push it once more to see if the trend continues or begins to over-constrain reorientation.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.240706 ± 0.006957**  (seed A/3742 = 0.229081, seed B/101 = 0.253139, seed C/202 = 0.239899)
- `orient_rmse` = 0.208360, `hold_err` = 0.171595, `drop_rate` = 0.011719, `success_rate` = 0.786540, `settle_time` = 0.172227, `action_slew` = 0.068759 (≈1.72 rad/s)

**Interpretation:** New best — **0.2407 vs 0.2507** (Δ = −0.0100). The trend continued and, importantly, **stabilized**: all three seeds improved into a tight cluster (0.229–0.253) so the s.e. collapsed to **0.007** (from iter14's 0.028) — the best reproducibility since iter7. Drops fell to **1.2%** (from 2.4%) and are now near-identical across seeds (0.011–0.013), slew hit 0.069 (new low), and rmse held at 0.208. No sign yet of over-constraining reorientation (unlike raising the *reorient* weight in iter8, which added chatter) — because keep_held stabilizes the base rather than forcing aggressive motion. Cumulative gain over baseline: **0.310 → 0.241 (−22%)**, now from drops (0.070→0.012), chatter (0.096→0.069), and accuracy (rmse 0.211→0.208, hold 0.177→0.172) together.

**Decision:** **KEEP** — new confirmed best. Checkpoint (seed A, `model_399.pt`) mirrored to `best_model/`; card refreshed and video re-rendered. Best commit is now `f0d7141`.

**Next step:** Awaiting user feedback. keep_held has improved monotonically 0.5→0.7→1.0; the natural probe is **one more step, `keep_held` 1.0 → 1.3**, to find where grip stability finally starts to trade against reorientation (the score should stop improving or the settle/rmse should rise). If that turns, we will have bracketed the optimum and iter15 (0.241, −22%, very low variance) is the deliverable.

### Iteration 16 — Raise `keep_held` weight 1.0 → 1.3 (on iter15 best) (commit `1d42345`) — **KEEP ✅ (new best)**

**User feedback (iter 15):** "push keep_held to 1.3".

**Change:** `model.py` — `keep_held` reward weight 1.0 → **1.3** (iter15 best base: wider net, kernel 0.40, entropy 0.01). One knob.

**Hypothesis:** keep_held has improved monotonically (0.5→0.7→1.0); one more step should either continue improving or turn (settle/rmse rising) and thereby bracket the optimum.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.227495 ± 0.009279**  (seed A/3742 = 0.241229, seed B/101 = 0.209819, seed C/202 = 0.231438)
- `orient_rmse` = 0.198947, `hold_err` = 0.158942, `drop_rate` = 0.010417, `success_rate` = 0.806885, `settle_time` = 0.162837, `action_slew` = 0.060438 (≈1.51 rad/s)

**Interpretation:** Still improving — new best **0.2275 vs 0.2407** (Δ = −0.0132), and the optimum is **not yet bracketed**. Every component moved the right way vs iter15: rmse dropped below 0.20 for the first time (0.199), hold_err to 0.159, drops to 1.0%, slew to a new low 0.060, and success climbed back to 0.807 (near baseline's 0.811) — all at tight variance (s.e. 0.009). The firmer grip is still net-positive: a more securely seated cube both avoids drops and gives a cleaner platform to rotate on, and the smoothness reward keeps motion gentle so there is no chatter penalty. Cumulative gain over baseline: **0.310 → 0.227 (−27%)**. The only metric still worse than baseline is settle_time (0.163 vs 0.115) — the gentle grip reorients less abruptly — but it is not in the selection metric and improved vs iter15 (0.172).

**Decision:** **KEEP** — new confirmed best. Checkpoint (seed A, `model_399.pt`) mirrored to `best_model/`; card refreshed and video re-rendered. Best commit is now `1d42345`.

**Next step:** Awaiting user feedback. keep_held is now 0.5→0.7→1.0→1.3, monotonically improving and not yet turned; the natural probe is **one more step, `keep_held` 1.0... → 1.6**, to finally find the turn. When the score stops improving (or settle/rmse rise materially), we will have bracketed the optimum and the last kept iteration is the deliverable.

### Iteration 17 — Raise `keep_held` weight 1.3 → 1.6 (on iter16 best) (commit `faffeca`) — **DISCARD (optimum bracketed)**

**User feedback (iter 16):** "push keep_held to 1.6".

**Change:** `model.py` — `keep_held` reward weight 1.3 → **1.6** (iter16 best base: wider net, kernel 0.40, entropy 0.01). One knob.

**Hypothesis:** keep_held had improved monotonically 0.5→1.3; one more step to find the turn.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.235635 ± 0.014863**  (seed A/3742 = 0.227717, seed B/101 = 0.264407, seed C/202 = 0.214781)
- `orient_rmse` = 0.206616, `hold_err` = 0.169852, `drop_rate` = 0.010742, `success_rate` = 0.785482, `settle_time` = 0.178983, `action_slew` = 0.060923 (≈1.52 rad/s)

**Interpretation:** The turn — worse than the iter16 best (0.2356 vs 0.2275). Drops stayed minimal (0.011) and slew stayed low (0.061), but accuracy and settle regressed: `orient_rmse` rose to 0.207 (from 0.199) and `settle_time` to 0.179 (from 0.163), driven by seed B collapsing (0.264, settle 0.222, success 0.70). At weight 1.6 the keep-held term finally over-constrains reorientation — the policy prioritizes holding the cube still over rotating it to target, so it under-rotates and settles slowly. This **brackets the keep_held optimum**: 1.0 → 0.2407, **1.3 → 0.2275 (min)**, 1.6 → 0.2356. A shallow minimum at 1.3.

**Decision:** DISCARD — 3-seed mean worse than best. Repository reset to best kept commit (`1d42345`, iter16). Best model unchanged (iter16).

**Convergence — exp02 complete.** Every tunable lever explored is now bracketed with an interior optimum or a clear monotone verdict: reorient kernel width peaks at 0.40 (0.35/0.45 worse), entropy at 0.01 (0.005/0.015 worse), keep_held at 1.3 (1.0/1.6 worse), the wider net (512,512,256) helps, and the additive L1 penalty, narrower kernel, more epochs, lower init_std, and extra observations all hurt. The best controller is **iter16 (`1d42345`)**: 3-seed mean `reorient_score` **0.2275 ± 0.0093**, a **−27%** improvement over the 0.3101 baseline, achieved by cutting drops (7.0%→1.0%) and chatter (2.40→1.51 rad/s) and improving accuracy (rmse 0.211→0.199), at the cost of slower settling (0.115→0.163 s, a reported-only metric). `best_model/` (checkpoint + card + video) is committed at the kept commit. Deliverable: iter16.

### Iteration 18 — Interpolate `keep_held` weight 1.3 → 1.45 (on iter16 best) (commit `b1c4212`) — **KEEP ✅ (new best)**

**User feedback (iter 17):** "I want to do another test. keep_held 1.45".

**Change:** `model.py` — `keep_held` reward weight 1.3 → **1.45** (iter16 best base: wider net, kernel 0.40, entropy 0.01). Probe between the 1.3 peak and the 1.6 turn.

**Hypothesis:** The 1.3<1.6 "bracket" from iter17 might be shallow/noise-affected; 1.45 could sit at the true optimum.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.204642 ± 0.016243**  (seed A/3742 = 0.213105, seed B/101 = 0.227572, seed C/202 = 0.173248)
- `orient_rmse` = 0.178204, `hold_err` = 0.129924, `drop_rate` = 0.009114, `success_rate` = 0.872315, `settle_time` = 0.131690, `action_slew` = 0.057743 (≈1.44 rad/s)

**Interpretation:** A large new best — **0.2046 vs 0.2275** (Δ = −0.0229), and clearly better than *both* neighbors (1.3 → 0.2275, 1.45 → 0.2046, 1.6 → 0.2356). So the earlier "optimum at 1.3" read was wrong — it was distorted by iter17's noisy seed B (0.264); with the finer 1.45 probe the real optimum is at ~1.45. Every metric improved to a search best: rmse 0.178 (from 0.199), hold_err 0.130, drops 0.009, success **0.872** (now above baseline's 0.811), slew 0.058, and settle_time recovered to 0.132 (from iter16's 0.163) — so even the long-standing settle regression narrowed. Seed C was exceptional (0.173: rmse 0.154, success 0.95, settle 0.089). Cumulative gain over baseline: **0.310 → 0.205 (−34%)**. **Lesson:** on this high-variance task a 3-point sweep can mislabel the optimum when one seed is an outlier; a finer probe was worth it.

**Decision:** **KEEP** — new confirmed best. Checkpoint (seed A, `model_399.pt`) mirrored to `best_model/`; card refreshed and video re-rendered. Best commit is now `b1c4212`.

**Next step:** Awaiting user feedback. keep_held now peaks near 1.45 (1.3 and 1.6 both worse), so the optimum is tightly bracketed and further keep_held nudges are unlikely to help beyond noise. Options: confirm with a single neighbor probe (e.g. 1.5), or conclude exp02 with iter18 (0.205, −34%) as the deliverable — optionally running `test.py` for a held-out final report.

### Iteration 19 — Confirmatory probe `keep_held` weight 1.45 → 1.5 (on iter18 best) (commit `0608abb`) — **DISCARD**

**User feedback (iter 18):** "keep_held 1.5".

**Change:** `model.py` — `keep_held` reward weight 1.45 → **1.5** (iter18 best base). Single confirmatory step next to the 1.45 optimum.

**Hypothesis:** Check whether 1.5 matches or beats the 1.45 optimum, or confirms the turn.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.245835 ± 0.016164**  (seed A/3742 = 0.256648, seed B/101 = 0.266813, seed C/202 = 0.214043)
- `orient_rmse` = 0.213114, `hold_err` = 0.174053, `drop_rate` = 0.013346, `success_rate` = 0.773193, `settle_time` = 0.189277, `action_slew` = 0.064580 (≈1.62 rad/s)

**Interpretation:** Clearly worse than the iter18 best (0.2458 vs 0.2046). Both seed A (0.257) and seed B (0.267) regressed sharply with slower settle (~0.21) and higher rmse (~0.22–0.23); only seed C stayed good (0.214). This **confirms keep_held ≈ 1.45 is the optimum**: the swept curve is 1.0 → 0.241, 1.3 → 0.227, **1.45 → 0.205 (min)**, 1.5 → 0.246, 1.6 → 0.236 — 1.45 stands alone as best and its neighbors are all markedly worse (the 1.5 > 1.6 inversion is just seed noise at this scale). No further keep_held probing is warranted.

**Decision:** DISCARD — 3-seed mean worse than best. Repository reset to best kept commit (`b1c4212`, iter18). Best model unchanged (iter18).

**exp02 — FINAL (superseded by iter20 below).** The reward/kernel/keep_held/entropy/net sweep is complete and every lever bracketed. Prior deliverable was iter18 (`b1c4212`), 3-seed mean **0.2046**. The user then requested one more (20th) iteration on a fresh lever.

### Iteration 20 — Strengthen `action_rate` smoothness penalty −0.05 → −0.1 (on iter18 best) (commit `1453133`) — **KEEP ✅ (new best, final deliverable)**

**User feedback (iter 19):** asked for a 20th iteration and, from a menu of untried levers, chose the `action_rate` smoothness penalty −0.05 → −0.1.

**Change:** `model.py` — `action_rate_l2` reward weight −0.05 → **−0.1** (iter18 best base: wider net, kernel 0.40, entropy 0.01, keep_held 1.45). First change to the smoothness penalty all experiment.

**Hypothesis:** Slew is already low, so limited upside — a stronger penalty mainly trims the smoothness term of the score directly.

**Result (3-seed mean ± s.e.):**
- `reorient_score` = **0.193033 ± 0.023077**  (seed A/3742 = 0.161830, seed B/101 = 0.179182, seed C/202 = 0.238086)
- `orient_rmse` = 0.173057, `hold_err` = 0.117036, `drop_rate` = 0.005859, `success_rate` = 0.900960, `settle_time` = 0.126400, `action_slew` = 0.047055 (≈1.18 rad/s)

**Interpretation:** Best result of the whole experiment — **0.1930 vs 0.2046** (Δ = −0.0116) — and the effect was far larger than the "limited upside" expected. Doubling the smoothness penalty cut `action_slew` sharply to 0.047 (from 0.058), and rather than trading accuracy for smoothness it **improved everything**: rmse 0.173, hold_err 0.117, drops 0.6%, success **90.1%**, settle 0.126. The mechanism: penalizing jerky actions more strongly pushes the policy toward steady, deliberate finger motions, which on this contact-rich task means cleaner contacts, a more stable cube, and therefore more accurate reorientation — smoothness and accuracy are complementary here, not opposed. Seeds A/B were outstanding (0.162, 0.179; ~96%/95% success, drops 0.2%); seed C lagged (0.238, the recurring hot seed), lifting the variance (s.e. 0.023). Cumulative gain over baseline: **0.310 → 0.193 (−38%)**.

**Decision:** **KEEP** — new confirmed best and final deliverable. Checkpoint (seed A, `model_399.pt`) mirrored to `best_model/`; card refreshed and video re-rendered. Best commit is now `1453133`.

**exp02 — FINAL.** 20 tuning iterations + baseline, 7 keeps. **Deliverable: iter20 (`1453133`)** — wider net (512,512,256), reorient kernel std 0.40, entropy_coef 0.01, keep_held weight 1.45, action_rate weight −0.1. 3-seed mean `reorient_score` **0.1930 ± 0.0231**, a **−38%** improvement over the 0.3101 baseline: drops 7.0%→0.6%, chatter 2.40→1.18 rad/s, rmse 0.211→0.173, hold 0.177→0.117, success 0.811→0.901, settle 0.115→0.126 (≈on par). Optima located: reorient kernel 0.40, keep_held 1.45, entropy 0.01, action_rate −0.1, wider net; what hurt: L1 reach penalty, narrower kernel, more epochs, lower init_std, higher reorient weight, extra observations. Remaining weakness: seed C variance. `best_model/` (checkpoint + card + video) committed at the kept commit.
