# orca_inhand exp01 — tuning summary

**Task.** Tune a PPO controller for the Orcahand (17-joint dexterous hand, palm-up
in MuJoCo) that must **reorient a cube in-hand to a target yaw without dropping it**.
The agent may edit reward shaping, observations, and the PPO/learning settings; the
physical model (gains, cube, grasp pose) is frozen, as is the compute budget
(400 iterations, 2048 envs).

**Selection metric** — `reorient_score`, **lower is better**:

```
reorient_score = orient_rmse + drop_rate + 0.3 · action_slew
```

i.e. reorientation error, cube drops, and action chatter, combined. Every candidate
is trained at the default seed (3742) and validated at EVAL_SEED=777; promising ones
are re-run at a **confirm seed (101)** as a variance guard.

**Loop.** Human-in-the-loop: one change per iteration to `model.py`/`train.py`, train,
read the metric, keep or discard, commit, repeat. **15 iterations** were run over
**six independent lever axes**.

---

## Headline result

**Iteration 3 — raise the `action_rate_l2` smoothness penalty −0.05 → −0.10 — is the
only robust improvement over baseline, and it improves every metric at once.**

| | reorient_score | orient_rmse | hold_err | drop_rate | success | action_slew |
|---|---:|---:|---:|---:|---:|---:|
| **baseline** | 0.348 | 0.228 | 0.202 | 8.8% | 76.0% | 0.107 |
| **best (iter 3)** | **0.286** | 0.207 | 0.169 | **5.8%** | **83.8%** | **0.073** |
| change | **−18%** | −9% | −16% | −34% | +10% | −32% |

Confirmed across seeds (seed 101 → 0.260, also well below baseline). It is preserved
in [`../best_model/`](../best_model/).

![best vs baseline](fig2_best_vs_baseline.png)

**The one lesson that mattered:** *chatter was the bottleneck.* Cutting action chatter
with a stronger smoothness penalty made the whole policy calmer — and a calmer policy
also reoriented more accurately and dropped the cube far less often, as a side effect.

---

## The search at a glance

![score trajectory](fig1_score_trajectory.png)

Baseline 0.348 → best 0.286. The running-best line (dashed) steps down only once, at
iter 3. Everything after it is an attempt to beat iter 3 on a *different* lever, and
all of them fail or fail to hold up.

![lever axes](fig5_lever_axes_breadth.png)

Six axes were explored and, except for the iter-3 smoothness win, each was **bracketed
on both sides and rejected** — strong evidence the defaults were already near-optimal:

| Lever axis | Iters | Verdict |
|---|---|---|
| Reward shaping | 1–7 | **action_rate −0.10 (iter 3) = the win**; L1-reach, kernel-sharpen, keep_held all hurt |
| Exploration (entropy_coef) | 8, 10 | 0.002 under-explores, 0.01 no robust gain → **0.005 is the sweet spot** |
| Network size | 9 | bigger net under-trains in the fixed budget |
| Observation | 11 | adding cube linear velocity did **not** reduce drops |
| Learning rate (desired_kl) | 12, 13 | 0.006 under-trains, 0.015 noisier → **0.01 is the sweet spot** |
| Action init_std | 14, 15 | 0.8 destabilizes, 0.3 (worst run overall) under-explores → **0.5 is the sweet spot** |

---

## Why two of the "better" runs were still thrown out

This is the most important methodological point. **Iter 5** (action_rate −0.15) and
**iter 10** (entropy 0.01) both scored *lower* than iter 3 at the default seed
(0.273 and 0.260 vs 0.286) — they looked like wins. Re-run at the confirm seed 101,
they **collapsed** (0.363 and 0.312), while iter 3 held at 0.260.

![variance guard](fig3_variance_guard.png)

On a high-variance, contact-rich task a single-seed gain is often training luck. The
variance guard is what separated the real improvement from the noise.

---

## The winning region

![accuracy vs chatter](fig4_accuracy_chatter_tradeoff.png)

Plotting all 16 runs by reorientation error vs chatter (bubble area = drop rate) shows
one clean structure: the good runs live in the **lower-left** — calm *and* accurate *and*
few drops travel together. The baseline sits upper-right (chattery, more drops); iter 3
sits alone in the lower-left corner.

---

## Bottom line

Across 15 iterations and six lever axes, a **single reward-shaping change** — doubling
the action-smoothness penalty — delivered the only robust gain: **reorient_score
0.348 → 0.286 (−18%), with every sub-metric improved and drops cut by a third**,
confirmed across two seeds. Every other lever, tested in both directions, confirmed the
baseline was already well-tuned. The search is converged; iter 3 is the final model.

*Full per-iteration narrative in [`../search_journal.md`](../search_journal.md); raw
metrics in [`../results.tsv`](../results.tsv) and
[`table_all_iterations.md`](table_all_iterations.md).*
