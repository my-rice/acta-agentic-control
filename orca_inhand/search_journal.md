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

**User feedback.** "Go with the reward-shape change prioritizing the cutting of the drop rate."

---

### Iteration 1 — sharper reorientation reward + stronger grip (`7da4fea`) — tie

**What was changed.** `model.py`, reward dict only:

| Term | Iteration 0 | Iteration 1 |
|---|---|---|
| `reorient` (Gaussian) | w=1.0, std=0.25 | w=1.0, **std=0.12** |
| `keep_held` (Gaussian) | w=0.5, std=0.04 | **w=1.0**, std=0.04 |
| `reorient_reach` (L1) | w=0.0 (inactive) | **w=-4.0** |
| `action_rate` (L2) | w=-0.05 | w=-0.05 |

**Why.** Two hypotheses in one coherent reward-shape edit, per the user's steer. First, the baseline's
10° steady-state offset comes from a vanishing gradient near zero error: at std=0.25 the Gaussian is
almost flat inside ±0.1 rad, so the last few degrees pay almost nothing while `keep_held` and
`action_rate` still reward standing still. Narrowing to std=0.12 sharpens that peak, and the L1 term
at -4.0 adds a pull whose magnitude does not decay as the error shrinks. Second — the user's priority
— a stronger drive to the target risks trading drops for accuracy, so `keep_held` was doubled to 1.0
to defend the grasp against exactly that.

**What happened.**

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.341796 | 0.219024 | 0.192551 | 0.080078 | 0.766357 | 0.116353 | 0.142313 |
| B = 101 | 0.288107 | 0.196979 | 0.166974 | 0.047852 | 0.830566 | 0.096475 | 0.144255 |
| C = 202 | 0.307597 | 0.211247 | 0.182979 | 0.055664 | 0.807861 | 0.106318 | 0.135621 |
| **mean** | **0.312500 ± 0.015691** | 0.209083 | 0.180835 | 0.061198 | 0.801595 | 0.106382 | 0.140730 |

Both hypotheses were actually confirmed, and it still did not help. Against the baseline,
`orient_rmse` fell 0.2142 → 0.2091 (-0.005) and `drop_rate` fell 0.0674 → 0.0612 (-0.006), so the
sharper kernel plus L1 did close some of the offset and the heavier `keep_held` did protect the
grasp. But `action_slew` rose 0.1012 → 0.1407 (+0.0395), and at `SMOOTH_LAMBDA=0.3` that costs
+0.0119 — very nearly the exact sum of the two gains. The composite moved by +0.0006.

The mechanism is clear in hindsight: a constant-magnitude L1 gradient does not switch off when the
error is small, so at the target the policy keeps pushing, overshoots, is pushed back, and converges
to a limit cycle instead of to rest. That is what the extra 0.04 of slew is. The reward shaping is
not wrong — it is being paid for out of the smoothness budget.

Note also the seed ordering flipped completely: seed A was the *best* baseline seed (0.292) and the
*worst* here (0.342), while seed B went the other way (0.333 → 0.288). With s.e. now 0.0157, larger
than the baseline's 0.0119, this configuration is if anything noisier than the incumbent.

**What the video shows** (`videos/iter_01_tie.mp4`). The cube is held throughout, as in the baseline,
and the target arrow is covered by the current-yaw arrow in nearly every sampled frame — alignment is
visibly at least as good as iteration 0. The difference is in the fingers: across the 15 sampled
frames they take noticeably more varied postures, splaying wide and re-closing rather than holding a
near-constant shape between goal switches. The hand fidgets against the cube continuously instead of
settling once the target is reached. That is the limit cycle the slew metric is charging for.

**Status.** `tie`. |0.312500 - 0.311938| = 0.00056, far below the incumbent's s.e. of 0.011874, so
the protocol cannot resolve the two. The baseline stands as the incumbent and `best_model/` is
unchanged; `model.py` is reset to the iteration-0 state before the next candidate.

**Next.** The accuracy gain and the chatter cost look separable: keep the L1 pull but damp the limit
cycle it creates rather than paying for it in slew. Proposed from the iteration-0 baseline:
`reorient_reach` at a gentler -2.0, `reorient` std left at 0.25, `action_rate` -0.05 → -0.15.

**User feedback.** "Go with the L1 plus damping combination."

---

### Iteration 2 — L1 reach with a tripled action-rate penalty (`8aaa82b`) — discard

**What was changed.** Branched from the iteration-0 baseline (not from iteration 1), `model.py`
reward dict only:

| Term | Iteration 0 | Iteration 2 |
|---|---|---|
| `reorient` (Gaussian) | w=1.0, std=0.25 | w=1.0, std=0.25 (unchanged) |
| `keep_held` (Gaussian) | w=0.5, std=0.04 | w=0.5, std=0.04 (unchanged) |
| `reorient_reach` (L1) | w=0.0 (inactive) | **w=-2.0** |
| `action_rate` (L2) | w=-0.05 | **w=-0.15** |

**Why.** Iteration 1 established that the L1 term genuinely closes the steady-state offset and that
its cost is a limit cycle around the target. The hypothesis here was that the gain and the cost are
separable: halve the L1 weight so the overshoot is gentler, and triple the action-rate penalty so the
oscillation is damped directly instead of being refunded out of the smoothness budget. The wide
Gaussian and the original `keep_held` weight were restored so the only variables were the L1 pull and
the damping.

**What happened.** The damping worked exactly as intended and the policy still got much worse.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.368294 | 0.228367 | 0.204206 | 0.114258 | 0.766602 | 0.125889 | 0.085563 |
| B = 101 | 0.376905 | 0.219793 | 0.196609 | 0.129883 | 0.779785 | 0.105547 | 0.090763 |
| C = 202 | 0.365121 | 0.236294 | 0.213561 | 0.102539 | 0.732666 | 0.128125 | 0.087625 |
| **mean** | **0.370107 ± 0.003520** | 0.228151 | 0.204792 | 0.115560 | 0.759684 | 0.119854 | 0.087984 |

`action_slew` fell to 0.0880, the lowest of the search so far — below the baseline's 0.1012 and well
below iteration 1's 0.1407 — so the tripled penalty did suppress the limit cycle. But `drop_rate`
nearly doubled, 0.0674 → 0.1156, and `orient_rmse` rose 0.2142 → 0.2282. The 0.0044 saved on
smoothness was overwhelmed by 0.048 lost on drops and 0.014 lost on error.

The lesson is that `action_rate` is not a chatter knob on this task — it is a grip knob. Holding a
cube in a palm-up hand is an active process: the fingers must keep making small corrective motions to
re-seat the object as it rotates. Penalizing action *changes* at -0.15 makes those corrections
expensive, so the policy learns to hold a nearly static posture, and a static hand cradles a rotating
cube badly. The baseline's constant finger tremor, which iteration 0 read as a defect, is doing real
work. Note the s.e. here is only 0.0035 — the three seeds agree closely, so this is a systematic
effect of the reward, not seed luck.

**What the video shows** (`videos/iter_02_discard.mp4`). The contrast with the earlier videos is
visible in the finger posture. Where iterations 0 and 1 kept the fingers curled around the cube and
continuously adjusting, here they sit much flatter and more splayed, several sampled frames showing
them extended away from the cube rather than wrapped around it. The cube looks like it is resting on
a fairly passive hand rather than being held by it. Motion between goal switches is minimal — the
smoothest-looking video of the search, and the one with the worst drop rate.

**Status.** `discard`. 0.370107 > 0.311938 + 0.011874 = 0.323812, by a wide margin. The baseline
remains the incumbent, `best_model/` is unchanged, and `model.py` is reset to the iteration-0 state.

**Next.** Three iterations have shown the reward-weight axis to be exhausted for now: smoothness,
accuracy and grip are coupled tightly enough that every gain is paid for elsewhere. Proposed moving
to what the policy can see (an error-derivative observation).

**User feedback.** "No, observations are not the way right now; focus on the learning setup or
network capacity instead."

---

### Iteration 3 — more PPO optimization per sample (`9342aa9`) — discard

**What was changed.** Branched from the iteration-0 baseline, `train.py` / `config_pars` only.
`model.py` untouched — no reward or observation change.

| Parameter | Iteration 0 | Iteration 3 |
|---|---|---|
| `num_learning_epochs` | 5 | **8** |
| `num_mini_batches` | 4 | **8** |
| `desired_kl` | 0.01 | **0.02** |
| gradient updates / iteration | 20 | **64** |

Network left at (512, 256, 128).

**Why.** Reading the training traces rather than guessing: over the last 300 iterations of a run the
training-time `error_orient` fell 0.276 → 0.178 and `dropped` fell 0.37 → 0.14, both still dropping
steeply when the frozen 400-iteration budget cut training off. The runs are **undertrained, not
converged**. That also rules out the other option the user offered — a bigger network converges more
slowly and would land even further from convergence at the same budget, so capacity is the wrong
lever while the budget, not the model, is what binds. The remaining way to buy progress under a
frozen sample budget is more policy improvement per collected sample: 3.2x the gradient updates, with
`desired_kl` doubled so the adaptive learning-rate schedule would not simply throttle the step size
back down and cancel them.

**What happened.** Clearly worse, and very consistently so (s.e. 0.0039).

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.395184 | 0.239732 | 0.218701 | 0.115234 | 0.724609 | 0.118906 | 0.134060 |
| B = 101 | 0.392002 | 0.238697 | 0.215953 | 0.112305 | 0.723145 | 0.130366 | 0.136669 |
| C = 202 | 0.382229 | 0.234558 | 0.213204 | 0.105469 | 0.732666 | 0.119248 | 0.140674 |
| **mean** | **0.389805 ± 0.003898** | 0.237662 | 0.215953 | 0.111003 | 0.726807 | 0.122840 | 0.137134 |

Every component degraded at once: error +0.024, drops +0.044, slew +0.036. This is the worst
iteration of the search so far.

The extra optimization was not wasted — it went to the critic. Mean value loss fell from ~0.066 to
~0.018, so eight epochs over eight minibatches fit the value function far better than five over four.
The actor is where it went wrong, and the diagnostic is the exploration noise: mean action std ran at
**0.46** at iteration 399 in all three seeds, against ~0.37 under the baseline settings, having barely
moved from its 0.5 initialization. Doubling `desired_kl` let the adaptive schedule hold a larger step
size all the way to the end of training, and with `entropy_coef=0.005` still pushing outward the
log-std never annealed. The policy therefore spent the whole budget optimizing for a regime with much
more injected noise than the deterministic evaluation actually uses, and its mean action — which is
what the scorer rolls out — is a worse controller as a result. Training-time `error_orient` at
iteration 399 (0.176) looked fine; the deterministic `orient_rmse` (0.238) did not. That gap *is* the
finding.

So the undertraining diagnosis still stands, but "more gradient steps at a looser KL" is not how to
cash it in: the two changes worked against each other, and the KL half did the damage.

**What the video shows** (`videos/iter_03_discard.mp4`). The fingers are splayed much wider than in
any earlier iteration, several frames showing them spread almost flat and far apart, with the cube
perched on a very open hand. Where iteration 2 was too passive, this is the opposite failure: the
motions are large and coarse rather than the baseline's small corrective adjustments. The cube is
still turned toward the target, but the grip looks precarious throughout, which matches the 11% drop
rate.

**Status.** `discard`. 0.389805 > 0.323812. The baseline remains the incumbent, `best_model/` is
unchanged, and `train.py` is reset to the iteration-0 state.

**Next.** Stay on the learning setup but fix the defect this iteration exposed rather than repeat it:
keep `desired_kl=0.01`, 5 epochs and 4 minibatches, and let the exploration noise anneal via
`entropy_coef` 0.005 → 0.0 and `init_std` 0.5 → 0.3.

**User feedback.** "Keep the baseline's desired_kl=0.01 and instead set entropy_coef from 0.005 to
0.0 with init_std from 0.5 to 0.3."

---

### Iteration 4 — let the exploration noise anneal (`1958dde`) — discard

**What was changed.** Branched from the iteration-0 baseline, `train.py` / `config_pars` only.
`model.py` untouched.

| Parameter | Iteration 0 | Iteration 4 |
|---|---|---|
| `entropy_coef` | 0.005 | **0.0** |
| `init_std` | 0.5 | **0.3** |
| `desired_kl` | 0.01 | 0.01 (unchanged) |
| epochs x minibatches | 5 x 4 | 5 x 4 (unchanged) |

**Why.** Iteration 3 showed a large gap between the training-time error (0.176) and the deterministic
evaluation error (0.238), and traced it to exploration noise that never annealed — action std sat at
0.37-0.46 right to the last iteration. The hypothesis was that removing the entropy bonus lets the
log-std fall through training, so the last and most valuable part of the frozen budget is spent
refining a policy close to the deterministic one the scorer actually rolls out. The lower `init_std`
starts the noise nearer where it should end up.

**What happened.** The mechanism worked perfectly and the result was the worst of the whole search.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.453195 | 0.267429 | 0.247484 | 0.164062 | 0.660889 | 0.168101 | 0.072345 |
| B = 101 | 0.521677 | 0.280048 | 0.263247 | 0.223633 | 0.608643 | 0.201045 | 0.059986 |
| C = 202 | 0.495028 | 0.269041 | 0.250758 | 0.205078 | 0.649414 | 0.162524 | 0.069697 |
| **mean** | **0.489967 ± 0.019930** | 0.272173 | 0.253830 | 0.197591 | 0.639649 | 0.177223 | 0.067343 |

The annealing did exactly what it was asked to do: action std fell 0.28 → 0.26 → 0.23 → 0.21 → 0.20
across iterations 50/100/200/300/400 and finished at 0.20 in all three seeds, against ~0.37 for the
baseline. And `action_slew` collapsed to 0.0673, by far the lowest of the search. But `drop_rate`
tripled to 0.198 and `orient_rmse` rose to 0.272, `success` fell to 64%, and `settle_time` rose 57%
to 0.177 s. The composite is +0.178 over the incumbent.

The cause is visible in the training trace: at iteration 200 this run was still at `error_orient`
0.256 and `dropped` 0.227, materially behind where the other configurations were at the same point.
Cutting exploration did not make the policy converge to a cleaner optimum, it made it *learn more
slowly* — and on a budget that was already established (iteration 3) to be the binding constraint,
learning more slowly is simply learning less. The policy ran out of iterations before it had found
the active-regripping behavior the task needs.

This is the same failure the search has now hit three times from three different directions:
iteration 2 penalized action changes, iteration 4 removed the noise that drives them, and both ended
up with an unnaturally smooth, passive hand that drops the cube. **On this task, low `action_slew` is
a symptom of a bad policy, not a good one.** Every configuration that reduced slew below the
baseline's 0.101 scored worse; the incumbent's constant finger tremor is the active regripping that
keeps the cube in the palm.

**What the video shows** (`videos/iter_04_discard.mp4`). The clearest qualitative failure so far: in
the bottom third of the contact sheet the green target arrow is plainly visible pointing away from
the cube's own orange arrow, so the cube is simply not being turned to the goal — in every earlier
iteration the two arrows overlapped in almost every frame. The fingers hold a nearly fixed posture
between goal switches. It looks calm and controlled and it is failing the task.

**Status.** `discard`. 0.489967 > 0.323812, the largest margin of the search. The baseline remains the
incumbent, `best_model/` is unchanged, and `train.py` is reset to the iteration-0 state.

**Next.** The budget binds and suppressing finger motion backfires; the untried lever that helps
undertraining without touching exploration or the reward is a smaller policy — `hidden_dims`
(512, 256, 128) → (256, 128).

**User feedback.** "Make the policy smaller so it converges further within the same 400 iterations.
Go ahead with your plan."

---

### Iteration 5 — smaller actor/critic (`7a7776b`) — discard

**What was changed.** Branched from the iteration-0 baseline, `train.py` / `config_pars` only.
`model.py` untouched.

| Parameter | Iteration 0 | Iteration 5 |
|---|---|---|
| `hidden_dims` (actor and critic) | (512, 256, 128) | **(256, 128)** |

Roughly a quarter of the parameters. Everything else — rewards, observations, PPO hyperparameters,
exploration — identical to the baseline.

**Why.** Iterations 3 and 4 both established that the frozen 400-iteration budget, not the model, is
the binding constraint: the actor is still improving steeply when training stops. A smaller network
converges further within the same budget, so more of it is spent on a finished policy instead of a
partly trained large one. Iteration 3 had already shown the critic is not the bottleneck (its loss
fell from 0.066 to 0.018 just by adding epochs). This was also the one remaining lever that helps
undertraining without touching exploration or the reward, both of which had backfired.

**What happened.** The hypothesis was confirmed on its own terms and the score still got much worse —
and this iteration is the one that finally explains the whole search.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.386358 | 0.248362 | 0.228379 | 0.110352 | 0.684814 | 0.156460 | 0.092146 |
| B = 101 | 0.384541 | 0.247482 | 0.228978 | 0.111328 | 0.690186 | 0.158071 | 0.085771 |
| C = 202 | 0.382808 | 0.244454 | 0.223025 | 0.114258 | 0.710449 | 0.159160 | 0.080322 |
| **mean** | **0.384569 ± 0.001025** | 0.246766 | 0.226794 | 0.111979 | 0.695150 | 0.157897 | 0.086080 |

The s.e. is 0.001 — the three seeds landed within 0.004 of each other, the tightest agreement of the
search. Whatever this configuration does, it does it reproducibly.

The smaller network did converge further, exactly as predicted. Its **training-time** metrics at
iteration 399 are the best of the entire search: `error_orient` 0.152 / 0.168 / 0.158 and `dropped`
0.087 / 0.096 / 0.112 across the three seeds, against roughly 0.176 and 0.14 for the larger network.
And yet the **deterministic** evaluation is far worse: `orient_rmse` 0.247 and `drop_rate` 0.112.

That gap is the finding. The policy performs well *while its actions are being perturbed by
exploration noise* (std 0.44-0.46 here) and badly when that noise is removed at evaluation. Combined
with iteration 4 — where annealing the noise to 0.20 produced the worst score of the search — the
picture is consistent: **on this task a large part of the regripping is being done by the exploration
noise itself, not by the learned mean action.** The stochastic dither shakes the fingers against the
cube and keeps it seated; the deterministic mean policy inherits a control law that implicitly
assumes that dither is present, and without it the grip degrades. The smaller network, converging
further inside that noisy regime, simply became more dependent on it.

This also reframes the iteration-0 → 4 pattern. It is not merely that low `action_slew` correlates
with bad scores; it is that the *source* of the finger motion matters. The baseline's tremor at slew
0.101 is partly noise-driven and it works. Every attempt to remove the motion (iteration 2's rate
penalty, iteration 4's annealing) or to lean on it harder (iteration 5) scored worse.

**What the video shows** (`videos/iter_05_discard.mp4`). The most explicit failure yet: the bottom row
of the contact sheet shows the cube sliding off the fingers and then three consecutive frames of a
completely empty hand. This is the first rendered drop of the search — iterations 0 through 4 all kept
the cube for the whole rollout. Before that the hand tracks the target reasonably, so the failure is
not an inability to turn the cube but an inability to hold onto it deterministically.

**Status.** `discard`. 0.384569 > 0.323812. The baseline remains the incumbent, `best_model/` is
unchanged, and `train.py` is reset to the iteration-0 state.

**Next.** Close the train/eval gap by forcing the mean action to do the regripping: cap the noise with
`log_std_max` 1.0 → -1.2 (std <= 0.30) while leaving `entropy_coef` and `init_std` alone, so
exploration stays maximal but bounded rather than annealed away as in iteration 4.

**User feedback.** "Cap the exploration noise with log_std_max -1.2."

---

### Iteration 6 — cap the exploration noise at std 0.30 (`7ceaa78`) — discard

**What was changed.** Branched from the iteration-0 baseline, `train.py` / `config_pars` only.

| Parameter | Iteration 0 | Iteration 6 |
|---|---|---|
| `log_std_max` | 1.0 | **-1.2** (std <= 0.30) |
| `entropy_coef` | 0.005 | 0.005 (unchanged) |
| `init_std` | 0.5 | 0.5 (unchanged) |

`init_std=0.5` puts `log_std_param` at -0.693, above the new ceiling, so `ClampedLogStdGaussian`
holds the noise at exactly 0.30 from the first iteration and the entropy bonus keeps it pressed there
rather than letting it decay.

**Why.** To test the iteration-5 hypothesis directly: if the exploration dither was doing part of the
regripping, bounding it should force the mean action to learn the grip itself. Deliberately not
iteration 4 — there the outward pressure was removed and the noise decayed to 0.20 while learning
slowed; here exploration stays maximal, just capped.

**What happened.** The cap held exactly as designed (mean action std logged 0.30 at every checkpoint
in all three seeds) and the score got worse.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.372438 | 0.241198 | 0.218994 | 0.107422 | 0.715332 | 0.144526 | 0.079393 |
| B = 101 | 0.367472 | 0.235802 | 0.211159 | 0.107422 | 0.743652 | 0.134580 | 0.080828 |
| C = 202 | 0.441794 | 0.262414 | 0.241793 | 0.151367 | 0.684082 | 0.154932 | 0.093376 |
| **mean** | **0.393901 ± 0.023989** | 0.246471 | 0.223982 | 0.122070 | 0.714355 | 0.144679 | 0.084532 |

**A correction to the iteration-5 interpretation.** That entry claimed a large "train/eval gap"
showing the policy scored well under exploration noise and badly deterministically. That comparison
was not sound, and this iteration is where it became clear. The two numbers are not the same
quantity:

- the training log's `Metrics/reorient/error_orient` is the **mean** of `|yaw error|`, while the
  scorer's `orient_rmse` is the **RMS** of the same quantity — RMS is always the larger of the two
  for any spread, so a gap is expected even for an identical policy;
- the training log's `Metrics/reorient/dropped` is the fraction of **env-steps** with the cube below
  the palm, while `val_drop_rate` is the fraction of **episodes** that dropped at any point — again
  necessarily larger.

So the raw gap is mostly definitional. What survives is weaker and is stated here instead: the
training-time metric ranks configurations differently from the evaluation metric (iterations 5 and 6
have the best training numbers of the search and among the worst scores), so training-time curves are
not a usable proxy for selection on this task. The stronger claim in the iteration-5 entry — that
exploration noise is doing the regripping — is not established, and this iteration is evidence
against it: capping the noise at 0.30 was the direct test of that hypothesis and it made things worse,
not better.

**What does hold**, because it compares evaluation numbers only and is therefore apples-to-apples, is
the association across all seven iterations:

| iter | `action_slew` | `drop_rate` | `orient_rmse` | score |
|---|---|---|---|---|
| 0 | 0.101 | 0.067 | 0.214 | **0.312** |
| 1 | 0.141 | 0.061 | 0.209 | 0.313 |
| 2 | 0.088 | 0.116 | 0.228 | 0.370 |
| 5 | 0.086 | 0.112 | 0.247 | 0.385 |
| 3 | 0.137 | 0.111 | 0.238 | 0.390 |
| 6 | 0.085 | 0.122 | 0.246 | 0.394 |
| 4 | 0.067 | 0.198 | 0.272 | 0.490 |

Every configuration with `action_slew` below the baseline's 0.101 has a drop rate of 0.11 or worse,
and the only two configurations that match the incumbent are the two with the most finger motion.
High slew is clearly not *sufficient* (iteration 3 has slew 0.137 and drops 0.111), but keeping the
fingers moving does look necessary. Six candidates have now failed to beat a baseline whose
distinguishing feature is that it moves its fingers the most.

**What the video shows** (`videos/iter_06_discard.mp4`). The cube is held for the whole rollout — no
drop in the rendered episodes, unlike iteration 5. But the middle row of the contact sheet shows the
green target arrow pointing well away from the cube's own orange arrow across several consecutive
frames, so the cube is being carried but not turned far enough. This is the under-rotation failure
rather than the drop failure: a calm, secure-looking grasp that does not finish the reorientation,
matching `success` 0.714 and `settle_time` 0.145 s (up 28% from the baseline's 0.113 s).

**Status.** `discard`. 0.393901 > 0.323812. Note the s.e. of 0.024 is the largest of the search —
seed C behaved quite differently from A and B — but even the best seed here (0.367) is well outside
the incumbent's band. The baseline remains the incumbent, `best_model/` is unchanged, and `train.py`
is reset to the iteration-0 state.

**Next.** The learning-setup and exploration axes are exhausted — four candidates failed the same
way, each by making the hand calmer, while the incumbent's advantage is that it fidgets. Proposed a
structural change instead: a delta / incremental action interface, so small continuous corrections
are the cheap default action rather than something the network must reconstruct every step.

**User feedback.** "Change the action interface to a delta/incremental convention where the policy
outputs a change to the previous target rather than an absolute offset from the grasp pose."

---

### Iteration 7 — delta / incremental action interface (`e769ea6`) — KEEP (new best)

**What was changed.** Branched from the iteration-0 baseline, `model.py` only. A new action term
`IntegratedJointPositionAction` replaces `JointPositionActionCfg`:

| | Baseline (absolute) | Iteration 7 (delta) |
|---|---|---|
| target | `grasp_pose + HAND_ACTION_SCALE * action` | `grasp_pose + state` |
| state update | none — rebuilt each step | `state <- clip(state + 0.1 * action, ±HAND_ACTION_SCALE)` |
| zero action means | snap back to the grasp pose | hold the current target |

`DELTA_SCALE = 0.1` rad per unit action per control step, so a sustained unit action traverses the
full offset range in 5 steps (0.10 s), fast relative to the 0.80 s a goal lasts. The integrator is
clipped to ±`HAND_ACTION_SCALE`, so the **effective joint-offset scale is unchanged** from the
baseline, as the frozen list requires — only the path by which the policy reaches an offset changes.
The state resets to zero each episode, so every episode still begins exactly at the grasp pose.

One observation was added with it: `cmd_offset`, the 17-dim integrator state (actor obs 63 → 80).
This is part of the interface rather than a free observation choice — the commanded offset is now
internal state, and the PD servo does not track it exactly under contact load, so without it the
policy would be blind to where its own integrator sits. Everything else — rewards, the other eight
observation terms, every PPO hyperparameter, the network — is the iteration-0 baseline untouched.

**Why.** Six failed candidates had converged on one robust, evaluation-only association: every
configuration with `action_slew` below the baseline's 0.101 had a drop rate of 0.11 or worse, and the
only configurations matching the incumbent were the two that moved their fingers most. Holding a cube
in a palm-up hand is an active process needing constant small corrective motions. Under an absolute
interface, *every* such correction requires the network to output the full offset afresh each step,
so a steady grip and a small adjustment are equally expensive to produce. Under a delta interface a
zero action holds, and a small correction costs a small action — the behavior the data says matters
becomes the cheap default rather than something the network must actively construct.

**What happened.** The first `keep` of the search, and the margin is not marginal.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.237525 | 0.203698 | 0.151148 | 0.014648 | 0.884766 | 0.157271 | 0.063929 |
| B = 101 | 0.223840 | 0.188320 | 0.128773 | 0.016602 | 0.917969 | 0.135435 | 0.063061 |
| C = 202 | 0.229722 | 0.188877 | 0.126447 | 0.019531 | 0.923828 | 0.132593 | 0.071046 |
| **mean** | **0.230362 ± 0.003963** | 0.193632 | 0.135456 | 0.016927 | 0.908854 | 0.141766 | 0.066012 |

0.230362 against the incumbent's 0.311938 — an improvement of 0.0816, about 6.9 incumbent standard
errors, and every individual seed beats every individual baseline seed. `drop_rate` fell 75% to
1.7%, `hold_err` fell a quarter to 0.135 rad (~7.8°), and `success` reached 91%.

**On the `action_slew` caveat, which was flagged before the runs.** The scorer measures mean per-step
|Δ action|; under an absolute interface that is the change in the joint target, under a delta
interface the action *is* a rate, so it measures the change in commanded rate. The 0.066 here is not
physically comparable to the baseline's 0.101, and 0.3 x that difference is 0.0106 of the total gain.
The verdict does not depend on it: holding `action_slew` at the baseline value, this configuration
would still score 0.2409 versus 0.3119. The decomposition is -0.0505 from `drop_rate`, -0.0206 from
`orient_rmse` and -0.0106 from the slew term — the first two being interface-independent quantities
read straight off the simulator.

The training traces also show the mechanism operating early rather than as an end-of-run artifact:
the drop metric was already down to 0.065 at iteration 100 and 0.028 at iteration 200, where every
previous configuration was still around 0.30 at iteration 100. The delta interface does not just
train to a better endpoint, it finds a secure grip almost immediately.

The one regression is speed: `settle_time` rose 26% to 0.142 s. That is the expected price of rate
limiting — with `DELTA_SCALE = 0.1` the target needs 5 control steps to cross the full offset range.
It is a good trade here (`hold_err` improved far more than `settle_time` worsened), but it is the
obvious thing to tune next.

**What the video shows** (`videos/iter_07_keep.mp4`). Visibly the most competent policy of the search.
The fingers stay wrapped around the cube in a closed cupping posture in essentially every sampled
frame — no splaying, no flat passive hand, no empty-hand frames. The target arrow is short and stubby
throughout, which is what near-perfect alignment looks like in this rendering (the current-yaw arrow
sits under the target arrow). The motion reads as a steady deliberate turn that parks on the target,
rather than the baseline's fast snap to a position a few degrees short.

**Status.** **`keep` — new confirmed best.** 0.230362 < 0.311938 - 0.011874 = 0.300064. The seed-A
checkpoint, an updated model card and a fresh `policy.mp4` are in `best_model/`, committed on
`e769ea6`. The search continues from this code state rather than resetting.

**Next.** Tune the parameter this iteration introduced against the metric it cost: `DELTA_SCALE`
0.1 → 0.2, halving the traversal time to recover the 26% `settle_time` regression.

**User feedback.** "Nice finding. Let's check if there is room for improvement: raise DELTA_SCALE
from 0.1 to 0.2."

---

### Iteration 8 — DELTA_SCALE 0.1 → 0.2 (`1e3aaaf`) — KEEP (new best)

**What was changed.** One constant in `model.py`: `DELTA_SCALE` 0.1 → 0.2. A sustained unit action
now traverses the full ±`HAND_ACTION_SCALE` offset range in 2.5 control steps (0.05 s) instead of 5
(0.10 s). Nothing else was touched — same delta interface, same rewards, same observations, same PPO
setup, same network.

**Why.** Iteration 7 bought its large drop-rate win at the cost of a 26% rise in `settle_time`
(0.113 → 0.142 s), which is exactly what a rate limit predicts: with `DELTA_SCALE = 0.1` the target
needs five control steps to cross the offset range, so the goal-switch transient is stretched. The
residual error structure pointed the same way — `orient_rmse` (0.194) sat well above `hold_err`
(0.135), and that gap is precisely the transient. Doubling the rate should recover the transient
while keeping the property that produced the drop-rate win: a zero action still holds, small
corrections are still cheap.

**What happened.** Confirmed, and it improved accuracy as well as speed.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.220753 | 0.182293 | 0.119665 | 0.020508 | 0.921143 | 0.116899 | 0.059841 |
| B = 101 | 0.193436 | 0.166266 | 0.098776 | 0.009766 | 0.945557 | 0.114746 | 0.058015 |
| C = 202 | 0.204216 | 0.173271 | 0.104387 | 0.012695 | 0.950928 | 0.114512 | 0.060831 |
| **mean** | **0.206135 ± 0.007944** | 0.173943 | 0.107609 | 0.014323 | 0.939209 | 0.115386 | 0.059562 |

0.206135 against iteration 7's 0.230362 — an improvement of 0.0242, about 6.1 incumbent standard
errors, with every seed beating its iteration-7 counterpart. `settle_time` came back to 0.115 s,
within 2% of the original baseline's 0.113 s, so iteration 7's only regression is now closed.

The gain was not confined to speed. `orient_rmse` fell 0.194 → 0.174 and `hold_err` fell 0.135 →
0.108, so the faster interface also tracks more accurately in steady state. Only `drop_rate` moved
the wrong way, 0.0169 → 0.0143 — in fact it *improved* too; the small per-seed regression at seed A
(0.0146 → 0.0205) was more than offset at seeds B and C. So there was no accuracy-for-grip trade at
all at this rate, which suggests 0.1 was simply over-damped rather than sitting at a sweet spot.

Cumulatively the search now stands at **0.206135 against the 0.311938 baseline, a 33.9% improvement**,
with `drop_rate` down 78.7%, `hold_err` down 40.7% and `success_rate` up from 0.805 to 0.939.

**What the video shows** (`videos/iter_08_keep.mp4`). Very similar to iteration 7 in grip quality —
fingers wrapped closed around the cube, continuous contact, no splaying and no dropped frames — but
the target arrow is consistently short and stubby across essentially every sampled frame, including
the ones just after a goal switch. In iteration 7's sheet a few frames still showed a visible arrow
mismatch during the transient; here the cube is already on target by the time the frames are sampled.
That is the settle-time gain made visible.

**Status.** **`keep` — new confirmed best.** 0.206135 < 0.230362 - 0.003963 = 0.226399. The seed-A
checkpoint, model card and `policy.mp4` in `best_model/` are refreshed and committed on `1e3aaaf`.

**Note on the `action_slew` caveat.** It still applies to any comparison spanning the interface
change (iterations 0-6 vs 7-8), but iteration 8 vs iteration 7 is a like-for-like comparison, both
using the delta convention, so the 0.0660 → 0.0596 improvement is real. Against the original
baseline, holding `action_slew` fixed at 0.1012 would still give iteration 8 a score of 0.2186 vs
0.3119, so the headline result does not rest on that term.

**Next.** 0.1 → 0.2 improved every metric at once, so the optimum was never bracketed. Push to 0.35:
either it improves again, or it brackets the optimum between 0.2 and 0.35.

**User feedback.** "Let's push to 0.35."

---

### Iteration 9 — DELTA_SCALE 0.2 → 0.35 (`3b45964`) — discard

**What was changed.** One constant in `model.py`: `DELTA_SCALE` 0.2 → 0.35. A sustained unit action
now crosses the full offset range in about 1.4 control steps (0.03 s). Nothing else touched.

**Why.** Purely to bracket the optimum. Iteration 8's move from 0.1 to 0.2 improved *every* metric
simultaneously with no trade-off visible, which means the search had not yet found the turning point
— the cheapest available information was to overshoot deliberately and see where it degrades.

**What happened.** It degraded, which is the answer the iteration was designed to get.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.239348 | 0.192160 | 0.139743 | 0.029297 | 0.902832 | 0.119683 | 0.059637 |
| B = 101 | 0.204617 | 0.179015 | 0.124594 | 0.009766 | 0.923340 | 0.122969 | 0.052788 |
| C = 202 | 0.223006 | 0.185097 | 0.129703 | 0.018555 | 0.926270 | 0.117939 | 0.064512 |
| **mean** | **0.222324 ± 0.010032** | 0.185424 | 0.131347 | 0.019206 | 0.917481 | 0.120197 | 0.058979 |

0.222324 against iteration 8's 0.206135, so +0.0162 — past the discard line of 0.214079. Every seed
is worse than its iteration-8 counterpart.

The shape of the regression is informative. `settle_time` is 0.1202 against iteration 8's 0.1154:
**it did not improve at all**, in fact it is marginally worse. So between 0.2 and 0.35 the rate limit
has stopped being the constraint on goal-switch speed — something else is (the physical time needed
to rotate the cube through the contacts). Meanwhile `drop_rate` rose 0.0143 → 0.0192 and `orient_rmse`
rose 0.1739 → 0.1854. Past 0.2 the extra authority buys nothing and only costs grip precision: a
single control step can now move a joint target by up to 0.35 rad, which is coarse relative to the
adjustments needed to keep a 4.4 cm cube seated.

Together with iterations 7 and 8 this maps the parameter cleanly:

| `DELTA_SCALE` | steps to cross range | score | `settle_time` | `drop_rate` |
|---|---|---|---|---|
| 0.1 (iter 7) | 5.0 | 0.230362 | 0.1418 | 0.0169 |
| **0.2 (iter 8)** | **2.5** | **0.206135** | **0.1154** | **0.0143** |
| 0.35 (iter 9) | 1.4 | 0.222324 | 0.1202 | 0.0192 |

A clean interior optimum at 0.2, with a fairly flat basin — both neighbours are within 0.024 of it.
The optimum is now bracketed on both sides, so any further refinement of this parameter would be a
sub-noise nudge inside [0.2, 0.35] and is not worth an iteration.

**What the video shows** (`videos/iter_09_discard.mp4`). Hard to distinguish from iteration 8 at a
glance — the cube is held throughout, fingers wrapped closed, target arrow short in nearly every
frame. That is consistent with the numbers: this is not a failure mode, it is a slightly worse
version of the same competent behavior. The visible difference is in the finger postures, which vary
more from frame to frame than in iteration 8, matching a policy making coarser per-step corrections.

**Status.** `discard`. 0.222324 > 0.214079. Iteration 8 remains the incumbent, `best_model/` is
unchanged, and `model.py` is reset to the iteration-8 state (`DELTA_SCALE = 0.2`).

**Next.** The action interface is tuned out. Retry iteration 1's reorientation shaping on top of it —
the L1 limit cycle that cancelled its gain under an absolute interface should be structurally damped
by a rate-limited integrator, and its premise is now the dominant error source.

**User feedback.** "Revisit the iteration-1 reward shaping without the keep_held increase."

---

### Iteration 10 — iteration-1 reward shaping on the delta interface (`2e8df4b`) — discard

**What was changed.** From the iteration-8 best, `model.py` reward dict only:

| Term | Iteration 8 | Iteration 10 |
|---|---|---|
| `reorient` (Gaussian) | w=1.0, std=0.25 | w=1.0, **std=0.12** |
| `reorient_reach` (L1) | w=0.0 (inactive) | **w=-4.0** |
| `keep_held` (Gaussian) | w=0.5, std=0.04 | w=0.5, std=0.04 (unchanged) |
| `action_rate` (L2) | w=-0.05 | w=-0.05 (unchanged) |

Identical to iteration 1 except that `keep_held` stays at the baseline 0.5 — with drops already at
1.4% there was no grasp to defend, and raising it would only have confounded the test.

**Why.** Iteration 1 was a `tie`: the sharper kernel and the L1 pull did reduce error and drops, but
the L1 gradient does not vanish at zero, so the policy overshot, was pushed back, and settled into a
limit cycle whose extra slew (0.101 → 0.141) cancelled the gain exactly. The hypothesis was that an
integrating interface rate-limited to `DELTA_SCALE = 0.2` structurally cannot oscillate at that
amplitude, so the cost side of the trade should shrink while the benefit remains — and the benefit is
now where the remaining error lives, since `orient_rmse` (0.174) sits well above `hold_err` (0.108).

**What happened.** The hypothesis was wrong, and cleanly so.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.305814 | 0.226167 | 0.184596 | 0.051758 | 0.807129 | 0.179248 | 0.092962 |
| B = 101 | 0.246896 | 0.172519 | 0.119901 | 0.047852 | 0.925049 | 0.098071 | 0.088418 |
| C = 202 | 0.214114 | 0.166266 | 0.105285 | 0.022461 | 0.957031 | 0.100420 | 0.084622 |
| **mean** | **0.255608 ± 0.026828** | 0.188317 | 0.136594 | 0.040690 | 0.896403 | 0.125913 | 0.088667 |

0.255608 against 0.206135, so +0.0495 — well past the discard line, and worse in relative terms than
iteration 1 was against its own incumbent (which was merely a tie).

**The limit cycle came back undamped.** `action_slew` rose 0.0596 → 0.0887, +49%, in every seed
(0.093 / 0.088 / 0.085 — a tight band). This is the same signature as iteration 1's 0.101 → 0.141,
+39%. The rate limit did not absorb it. In hindsight the reasoning was wrong: `DELTA_SCALE = 0.2`
limits how far a *single* step can move the target, but an oscillation at a period of several control
steps is entirely within that budget, and the integrator does nothing to prevent the policy driving
back and forth across the target — it only bounds the per-step slope. Rate limiting caps amplitude
per step, not the existence of a cycle.

Worse, the shaping did not even deliver its intended benefit this time. `hold_err` *rose* 0.108 →
0.137 and `drop_rate` nearly tripled, 0.0143 → 0.0407. Under the absolute interface iteration 1 at
least bought real accuracy (rmse 0.214 → 0.209, drops 0.067 → 0.061) before paying it back in slew;
here it bought nothing and paid anyway. The interaction is plausibly that a constant-magnitude pull
combined with a hold-by-default integrator makes the policy keep winding the integrator toward the
target while the cube is still moving, so it overshoots harder and loses the grip that the delta
interface had won.

Note also the seed spread: s.e. 0.0268 is the second largest of the search, driven by seed A
(0.3058, `settle_time` 0.179 and `success` 0.807) behaving much worse than seeds B and C. Adding the
L1 term makes the outcome markedly less reproducible as well as worse on average.

**Conclusion for the search.** The L1 reach lever has now been tested twice, under both action
interfaces, and it has never produced a `keep`. It should be considered closed.

**What the video shows** (`videos/iter_10_discard.mp4`). Clearly a step back from iteration 8. In
several sampled frames the orange current-yaw arrow is visible *beside* the green target arrow rather
than hidden under it, so the cube is sitting at a real residual error at moments when iteration 8 was
already aligned. The fingers are also noticeably more splayed and vary more between frames than in
iteration 8's tight closed cupping posture — the visual counterpart of the 49% slew increase and the
tripled drop rate.

**Status.** `discard`. 0.255608 > 0.214079. Iteration 8 remains the incumbent, `best_model/` is
unchanged, and `model.py` is reset to the iteration-8 state.

**Next.** With reward weights 0-for-4 and the learning setup 0-for-4, the untried axis is the critic:
give it privileged information the actor does not get, reducing value-estimation variance at zero
cost to the deployed policy.

**User feedback.** "Let's give the critic privileged information and see what happens."

---

### Iteration 11 — asymmetric actor-critic (`f479631`) — KEEP (new best)

**What was changed.** From the iteration-8 best, `model.py` only. The critic observation group gains
three terms the actor does not have:

| Term | Dims | What it is |
|---|---|---|
| `cube_lin_vel` | 3 | cube linear velocity, world frame — not in the actor set at all |
| `goal_yaws` | 4 | *every* target yaw of the episode, including ones not yet commanded |
| `phase` | 2 | overall episode progress and progress within the current goal |

Actor 80 dims (unchanged), critic 80 → 89. The actor's observations, action interface and reward are
exactly iteration 8's; only the value function used to train it is better informed.

**Why.** After four failed reward-weight iterations and four failed learning-setup iterations, the
critic was the one substantial untouched axis. It is also the one place where extra information is
free: the critic exists only to fit the value function during training and is never deployed, so
ground truth a real hand could not sense is legitimate. The three terms were chosen because each is a
first-order term in the value target that a single noisy observation frame cannot supply — the value
must predict a return spanning several goal switches, and both the size of the next switch
(`goal_yaws`) and its timing (`phase`) were previously unknowable to it. Iteration 3 had already
shown the critic responds strongly to intervention, its loss falling 3.7x from extra epochs alone.

**What happened.** The mechanism worked and the score followed, though modestly.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.203517 | 0.171646 | 0.104333 | 0.014648 | 0.941895 | 0.109116 | 0.057409 |
| B = 101 | 0.188709 | 0.168052 | 0.109618 | 0.005859 | 0.928467 | 0.118159 | 0.049325 |
| C = 202 | 0.195550 | 0.170520 | 0.106025 | 0.011719 | 0.944824 | 0.114775 | 0.044372 |
| **mean** | **0.195925 ± 0.004279** | 0.170073 | 0.106659 | 0.010742 | 0.938395 | 0.114017 | 0.050369 |

0.195925 against 0.206135, an improvement of 0.0102, and every seed beats its iteration-8
counterpart. The direct evidence that the intended mechanism fired is the value loss: ~0.008 at
iteration 399 against iteration 8's ~0.020, so the privileged terms did make the value target
substantially more predictable, and the resulting lower-variance advantages produced a better policy.

Two honest qualifications. First, the margin is the narrowest keep of the search: 0.195925 against a
keep line of 0.198191, clearing it by 0.0023 — about 0.3 of an incumbent s.e. beyond the threshold.
It is a real keep under the protocol's rule, but it is a small effect and a fourth seed could
plausibly have moved it into `tie` territory. Second, the gain is concentrated in `drop_rate`
(0.0143 → 0.0107) and `action_slew` (0.0596 → 0.0504); `orient_rmse` barely moved (0.1739 → 0.1701),
`hold_err` did not move at all (0.1076 → 0.1067) and `success_rate` is flat (0.9392 → 0.9384). So
this did not attack the transient error that is now the dominant residual — it made an already-secure
grip slightly more secure.

**What the video shows** (`videos/iter_11_keep.mp4`). Essentially indistinguishable from iteration 8
at the frame level, which is consistent with a 0.010 change: the fingers hold the same tight closed
cupping posture with continuous contact, and the target arrow is hidden under the current-yaw arrow
in every sampled frame including those right after a goal switch. There is no new qualitative
behavior here, which is the expected outcome of a change that only alters how the value function is
fitted.

**Status.** **`keep` — new confirmed best.** 0.195925 < 0.206135 - 0.007944 = 0.198191. The seed-A
checkpoint, model card and `policy.mp4` in `best_model/` are refreshed and committed on `f479631`.
Cumulatively the search now stands at **0.195925 against the 0.311938 baseline, a 37.2% improvement**,
with `drop_rate` down 84.1%, `hold_err` down 41.2% and `success_rate` up from 0.805 to 0.938.

**Next.** The residual is now unambiguously the goal-switch transient (`orient_rmse` 0.170 vs
`hold_err` 0.107, `settle_time` 0.114 s ≈ 5.7 control steps of catching up). Nothing tried so far has
attacked it directly. Give the actor goal lookahead — the next target yaw and the time until the
switch — so the switch becomes a feedforward move instead of a reaction.

**User feedback.** "Goal lookahead for the actor."

---

### Iteration 12 — goal lookahead for the actor (`c8477fb`) — KEEP (new best)

**What was changed.** From the iteration-11 best, `model.py` only: one actor observation term,
`goal_lookahead` (2 dims) = [next target yaw (rad), steps until the switch / `GOAL_STEPS`]. Actor
80 → 82 dims, critic 89 → 91 (it inherits the actor terms). Noise-free, like the other goal terms:
the schedule is information the task hands to the policy, not something the hand senses. On the final
goal there is no further switch, so `next` clamps to the current goal and the countdown runs out with
the episode.

**Why.** Iterations 8 and 11 had left the error structure unambiguous: `orient_rmse` 0.170 against
`hold_err` 0.107 means the residual lives almost entirely in the transient after each goal switch,
and `settle_time` of 0.114 s is about 5.7 control steps of catching up. Every previous iteration had
attacked steady-state accuracy or grip; none had touched the transient. Without lookahead the policy
can only start rotating *after* the target jumps; with it, the switch becomes a planned move.

**What happened.** The largest single-iteration gain since the action interface itself.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.181815 | 0.155395 | 0.117048 | 0.011719 | 0.850342 | 0.115142 | 0.049003 |
| B = 101 | 0.160597 | 0.133591 | 0.103642 | 0.011719 | 0.824951 | 0.079253 | 0.050958 |
| C = 202 | 0.173106 | 0.133562 | 0.095419 | 0.020508 | 0.863525 | 0.065884 | 0.063455 |
| **mean** | **0.171839 ± 0.006158** | 0.140849 | 0.105370 | 0.014649 | 0.846273 | 0.086760 | 0.054472 |

0.171839 against 0.195925, an improvement of 0.0241 (about 5.6 incumbent s.e.), every seed beating
its iteration-11 counterpart. The mechanism is exactly the intended one: `settle_time` fell 23% to
0.0868 s and `orient_rmse` fell 0.170 → 0.141, while `hold_err` was unchanged (0.1067 → 0.1054). The
gap between whole-trajectory and steady-state error narrowed from 0.063 to 0.035, i.e. the transient
that had been the dominant residual is largely gone. Training-time `error_orient` reached 0.064,
the best of the search by a wide margin.

**An important behavioral caveat: `success_rate` regressed sharply, 0.938 → 0.846**, while every
selection-metric component improved or held. This is not noise and it is not a wash — it is a real
trade the lookahead created, and it deserves to be recorded plainly.

`success_rate` is evaluated at the *last step of each goal's hold window*; `orient_rmse` is a
whole-trajectory RMS. Knowing when the next switch lands, the policy starts rotating toward the next
target before the current hold window has finished. That lowers whole-trajectory error and settle
time — the things the selection metric rewards — while raising the error at precisely the instant
`success_rate` samples. `hold_err`, an RMS over the *whole* hold window rather than its last step,
barely moved, which corroborates the reading: the policy is accurate through most of the hold and
leaves early.

So the metric improvement is genuine and is not reward gaming (the scorer reads the simulator, not
the reward), but it comes partly from a behavior a practitioner might not want: the cube is less
often actually parked on target at the end of a hold. Anyone using this controller should decide
whether whole-trajectory error or end-of-hold accuracy is what they care about. Under this
protocol's stated metric it is a clear keep; under a `success_rate` objective it would be a
regression.

**What the video shows** (`videos/iter_12_keep.mp4`). Grip quality is unchanged from iterations 8 and
11 — tight closed cupping, continuous contact, no drops in the rendered episodes. The target arrow is
hidden under the current-yaw arrow in every sampled frame, including the frames right after a switch,
where iteration 11 still showed a brief visible offset. The contact sheet cannot show the early-leave
behavior directly (the sampled frames are too sparse to catch the last step of a hold window), which
is worth noting: the qualitative record looks like an unambiguous improvement, and the `success_rate`
number is the only place the trade is visible.

**Status.** **`keep` — new confirmed best.** 0.171839 < 0.195925 - 0.004279 = 0.191646. The seed-A
checkpoint, model card and `policy.mp4` in `best_model/` are refreshed and committed on `c8477fb`.
Cumulatively the search stands at **0.171839 against the 0.311938 baseline, a 44.9% improvement**,
with `orient_rmse` down 34.2%, `hold_err` down 41.9%, `drop_rate` down 78.3% and `settle_time` down
23.1% — but `success_rate` up only 5.1% (0.805 → 0.846), having peaked at 0.938 in iteration 11.

**Next.** The actor sees only the *next* goal. Giving it every remaining goal and their timings (the
critic already has the yaws) would let it plan across two switches instead of one.

**User feedback.** "Give the actor all remaining goals and their timings."

---

### Iteration 13 — full goal schedule for the actor (`3496c67`) — discard (marginal; see below)

**What was changed.** From the iteration-12 best, `model.py` only: `goal_lookahead` was widened from
2 dims (next target yaw, time to switch) to `2 * N_GOALS` = 8 dims — every target yaw of the episode
plus, for each, the number of control steps until it begins, divided by `GOAL_STEPS`. The timing
entry is negative for goals already under way, zero at a switch and positive for future goals, so the
policy can tell which entries still matter. Actor 82 → 88 dims, critic 91 → 97. Noise-free, like the
other goal terms. The critic's privileged `goal_yaws` became redundant but was deliberately left in
place so that this iteration changed exactly one thing.

**Why.** Iteration 12 showed one-step lookahead converts the goal switch from a reaction into a
feedforward move. The natural extension is a longer horizon: with the whole schedule the policy can
plan across switches — for example rotating *through* an intermediate target rather than settling on
it, when the goal after it lies further round in the same direction.

**What happened. This is the most nuanced result of the search and needs reading carefully.**

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.167804 | 0.147207 | 0.082231 | 0.003906 | 0.964600 | 0.083804 | 0.055638 |
| B = 101 | 0.177832 | 0.149508 | 0.090238 | 0.011719 | 0.956543 | 0.083159 | 0.055351 |
| C = 202 | 0.191511 | 0.173617 | 0.119846 | 0.003906 | 0.929443 | 0.115942 | 0.046626 |
| **mean** | **0.179049 ± 0.006871** | 0.156777 | 0.097438 | 0.006510 | 0.950195 | 0.094302 | 0.052538 |

**On the selection metric this is a `discard`, but only just**: 0.179049 against a discard line of
0.177997, exceeding it by 0.0011. The candidate is 0.0072 worse than the incumbent with an incumbent
s.e. of 0.0062 — barely outside the noise band. Under the protocol's rule this is unambiguous and it
is recorded as a discard, but it is a hair's breadth from a `tie`, and it should not be read as
"the wider horizon did not work".

**On every secondary metric it is the best policy of the entire search:**

| Metric | Iteration 13 | Iteration 12 (incumbent) | Iteration 11 |
|---|---|---|---|
| `success_rate` | **0.950195** | 0.846273 | 0.938395 |
| `drop_rate` | **0.006510** | 0.014649 | 0.010742 |
| `hold_err` | **0.097438** | 0.105370 | 0.106659 |
| `orient_rmse` | 0.156777 | **0.140849** | 0.170073 |
| `settle_time` | 0.094302 | **0.086760** | 0.114017 |

In particular it **recovers the `success_rate` that iteration 12 gave away**, and then some: 0.950
against 0.846, the highest of the search, while simultaneously halving the drop rate to 0.65% and
posting the lowest `hold_err` recorded. The wider horizon did not amplify iteration 12's
leave-the-target-early behavior — it removed the need for it. With the whole schedule visible the
policy can time its departure properly instead of hedging, so it both stays on target to the end of
the hold and still starts the next rotation in time.

What it loses is whole-trajectory RMS: `orient_rmse` 0.141 → 0.157 and `settle_time` 0.087 → 0.094.
Since `orient_rmse` is the dominant term of the selection metric, that is enough to put the composite
marginally on the wrong side of the line, even though `drop_rate` improved by 0.008 in compensation.

The seed spread is also worth noting: seeds A and B landed at 0.168 and 0.178 with `settle_time`
0.084 and `success` ≈ 0.96, while seed C came in at 0.192 with `settle_time` 0.116 — it never found
the fast anticipation the other two did. Two of three seeds beat the incumbent's *seed-matched*
numbers on almost everything; the third dragged the mean over the line.

**The practical reading.** Iteration 12 remains the incumbent under this protocol's metric, and the
search continues from it. But if the objective were end-of-hold accuracy or grip security rather than
whole-trajectory RMS, iteration 13 would be the controller to ship: 95% of goals reached at the end
of their hold window versus 85%, and a drop rate of 0.65% versus 1.46%, for 0.007 on the composite.
That trade is recorded here so the choice stays available.

**What the video shows** (`videos/iter_13_discard.mp4`). Qualitatively the cleanest run of the search.
Tight closed cupping posture throughout, continuous contact, no drops, and the target arrow hidden
under the current-yaw arrow in every sampled frame. Nothing distinguishes it visually from iteration
12 — the difference between them lives in when the policy leaves each target, which the sparse
contact sheet cannot resolve.

**Status.** `discard` (marginal). 0.179049 > 0.171839 + 0.006158 = 0.177997, by 0.0011. Iteration 12
remains the incumbent, `best_model/` is unchanged, and `model.py` is reset to the iteration-12 state.

**Next.** A hold-window reward term, to try to get iteration 13's end-of-hold accuracy *and*
iteration 12's trajectory RMS instead of trading one for the other.

**User feedback.** "Let's reach 20 iterations or 5 consecutive discards before closing. Therefore,
let's push on hold-window reward term or suggest other directions worth to be explored."

---

### Iteration 14 — hold-window accuracy reward (`3ce3506`) — discard

**What was changed.** From the iteration-12 best, `model.py` reward dict only: a new term
`hold_accuracy`, a Gaussian on the folded yaw error with `std=0.10` at `weight=1.0`, multiplied by a
mask that is 1 inside the steady-state hold windows and 0 elsewhere. The mask comes from the command
term's own `sched_hold`, so it covers exactly the steps `hold_err` averages over and whose last step
decides `success_rate`. The kernel is narrower than `reorient`'s 0.25 because it only has to
discriminate around the 0.15 rad success threshold. Observations, action interface and all other
rewards unchanged (dims stay 82 / 91).

**Why.** Iterations 12 and 13 had exposed a genuine tension. `reorient` pays equally at every scored
step, so once the policy can see the upcoming switch it can raise its whole-trajectory score by
leaving a target early — which is what iteration 12 learned (`success_rate` 0.938 → 0.846 while
`orient_rmse` improved). Iteration 13 fixed that by widening the horizon, but gave back trajectory
RMS. The hypothesis here was that paying separately for accuracy *inside the hold windows* would
decouple the two, letting the policy keep iteration 12's fast anticipation while still being on
target when the hold ends.

**What happened.** The term did precisely what it was designed to do, and the composite still got
worse — the same trade as iteration 13, reached from the reward side instead of the observation side.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.202502 | 0.173895 | 0.110305 | 0.010742 | 0.933350 | 0.115371 | 0.059548 |
| B = 101 | 0.203910 | 0.169474 | 0.097647 | 0.015625 | 0.960693 | 0.103101 | 0.062703 |
| C = 202 | 0.178206 | 0.144981 | 0.075098 | 0.013672 | 0.964111 | 0.078013 | 0.065178 |
| **mean** | **0.194873 ± 0.008343** | 0.162783 | 0.094350 | 0.013346 | 0.952718 | 0.098828 | 0.062476 |

0.194873 against 0.171839, so +0.0230 — a clear discard, not a marginal one.

The term was not ignored: the training logs show `Episode_Reward/hold_accuracy` reaching 0.380 against
`reorient`'s 0.826, so it contributed about 31% of the reorientation signal. And it delivered on its
target metrics — `success_rate` 0.846 → 0.953 (the second-highest of the search), `hold_err` 0.105 →
0.094 (a new best). It simply cost more in `orient_rmse` (0.141 → 0.163) and `settle_time` (0.087 →
0.099) than the composite could absorb, and `action_slew` also rose 0.054 → 0.062.

**What iterations 12-14 together establish.** Three different interventions have now traded the same
two quantities against each other in the same direction:

| iteration | how end-of-hold accuracy was bought | `success` | `hold_err` | `orient_rmse` | score |
|---|---|---|---|---|---|
| 12 (incumbent) | — (one-step lookahead only) | 0.846 | 0.105 | **0.141** | **0.1718** |
| 13 | full goal schedule (observation) | 0.950 | 0.097 | 0.157 | 0.1790 |
| 14 | hold-window reward term | 0.953 | 0.094 | 0.163 | 0.1949 |

The ordering is monotone: every configuration that improved `success_rate` cost `orient_rmse`, and the
composite ranked them in the reverse order of `success_rate`. This looks less like three failed
attempts and more like a genuine frontier of this task under this episode structure — the goal windows
are 0.80 s with a 0.40 s hold, and a policy cannot both dwell on a target until the last step and be
already turning when the next one arrives. Whole-trajectory RMS and end-of-hold accuracy are
substantially in conflict here, and `val_reorient_score` selects the former.

That is worth recording as a finding rather than as three separate failures: the incumbent is not
"more accurate" than iterations 13 and 14 in any everyday sense — it is better on the metric being
optimized, and worse at parking the cube on target by the end of a hold.

**What the video shows** (`videos/iter_14_discard.mp4`). Indistinguishable from iterations 12 and 13 at
this sampling density: tight closed cupping posture, continuous contact, no drops, and the target arrow
covered by the current-yaw arrow in every frame. As with the previous two iterations, the behavior that
actually differs — when the policy leaves each target — happens between sampled frames.

**Status.** `discard`. 0.194873 > 0.177997. Iteration 12 remains the incumbent, `best_model/` is
unchanged, and `model.py` is reset to the iteration-12 state. Two consecutive discards.

**Next.** Stop pushing on the accuracy/RMS frontier and shape the approach instead of the error: an
angular-velocity alignment reward, the one reward mechanism no iteration has used.

**User feedback.** "Try the angular-velocity alignment reward term next."

---

### Iteration 15 — angular-velocity alignment reward (`5edb4ad`) — discard

**What was changed.** From the iteration-12 best, `model.py` reward dict only: a new `reorient_rate`
term at `weight=0.5`. Since the target is piecewise constant, `d|e|/dt = sign(e) * omega_z`, so the
closing rate is `-sign(e) * omega_z` — positive when the cube turns toward the target. The term is
`tanh(closing / 2.0) * (1 - exp(-e^2 / 0.10^2))`: bounded and symmetric in the rate, so turning away
costs exactly what turning toward pays and there is no incentive to spin the cube for its own sake;
and gated by error magnitude, so it pays nothing near the target and cannot fight the hold — the
failure mode iterations 13 and 14 ran into from the other direction. Observations, action interface
and all other rewards unchanged (dims stay 82 / 91).

**Why.** Every reward term tried so far (iterations 1, 2, 10, 14) shapes the yaw *error*; none shapes
the approach. `orient_rmse` (0.141) remains the dominant term of the selection metric and still sits
well above `hold_err` (0.105), so the transient was still the place to attack — but from the velocity
side rather than by re-trading hold accuracy.

**What happened.** It made the policy slower, which is the opposite of the intent.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.207320 | 0.180885 | 0.135102 | 0.012695 | 0.898682 | 0.131143 | 0.045799 |
| B = 101 | 0.198236 | 0.175804 | 0.122199 | 0.007812 | 0.923340 | 0.118447 | 0.048733 |
| C = 202 | 0.175318 | 0.150891 | 0.092338 | 0.007812 | 0.939453 | 0.092944 | 0.055380 |
| **mean** | **0.193625 ± 0.009522** | 0.169193 | 0.116546 | 0.009440 | 0.920492 | 0.114178 | 0.049971 |

0.193625 against 0.171839, so +0.0218 — a discard, and close to iteration 14's 0.194873.

`settle_time` rose 0.087 → 0.114 (+32%) and `orient_rmse` rose 0.141 → 0.169. The term aimed squarely
at the transient and made the transient worse. `drop_rate` improved to 0.94% and `success_rate` to
0.920, but the same trade as iterations 13 and 14 reappears — end-of-hold accuracy up, trajectory RMS
down — which was precisely what the gate was supposed to avoid.

**Why it probably backfired.** The training logs show `Episode_Reward/reorient_rate` earning only
0.048 against `reorient`'s 0.805, about 6% of the reorientation signal, so this was a weak term that
nonetheless moved behavior a lot. The likely mechanism is the symmetry that was meant to make it safe:
because turning away is penalised as hard as turning toward is paid, and because contact with a
cradled cube makes overshoot nearly unavoidable, the cheapest way to avoid the penalty is to approach
*slowly* — a slow approach never has to reverse. The term therefore rewards caution rather than speed.
A one-sided version (`clamp(closing, min=0)`, paying for progress but not punishing overshoot) would
not have this failure mode and would be the obvious repair, but on the evidence of iterations 13-15 it
would most likely land on the same accuracy/RMS frontier from yet another direction.

**What the video shows** (`videos/iter_15_discard.mp4`). Grip quality is as good as any iteration in
the 12-15 group — tight closed cupping, continuous contact, no drops, arrow aligned in every sampled
frame. Nothing in the stills distinguishes it from the incumbent; the difference is a slower approach
to each target, which the sampling density cannot show.

**Status.** `discard`. 0.193625 > 0.177997. Iteration 12 remains the incumbent, `best_model/` is
unchanged, and `model.py` is reset to the iteration-12 state. **Three consecutive discards.**

**Next.** Four attempts have now failed by re-trading the same two quantities, so move off the
reward/goal axis entirely: give the actor an observation history, the standard remedy for the
partially observed second-order contact dynamics, and mechanically unrelated to that trade.

**User feedback.** "Yes, go with observation history."

---

### Iteration 16 — actor observation history (`3c189eb`) — discard

**What was changed.** From the iteration-12 best, `model.py` only: `history_length=3` on the actor
observation group, so the actor sees the current frame plus the two previous control steps, flattened
— 82 → 246 dims. The critic was deliberately left on single frames (it already has privileged ground
truth, and this iteration should change one thing). Rewards, action interface and the term set are
otherwise untouched.

**Why.** In-hand manipulation contact dynamics are second order and only partly observable. A single
frame carries joint and cube velocities but says nothing about whether a contact is forming or
breaking, or how the cube is settling between the fingers. A short stack makes those trends
inferable. It was also the last idea on the list that is mechanically unrelated to the
accuracy/RMS frontier that iterations 13-15 kept rediscovering.

**What happened.** A clear improvement on the grip metrics, a clear regression on the metric that is
actually selected on, and a large seed spread in between.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.172981 | 0.153153 | 0.100437 | 0.006836 | 0.904541 | 0.107388 | 0.043307 |
| B = 101 | 0.190028 | 0.172157 | 0.126033 | 0.004883 | 0.875244 | 0.130552 | 0.043294 |
| C = 202 | 0.180549 | 0.149466 | 0.109815 | 0.013672 | 0.869873 | 0.091216 | 0.058035 |
| **mean** | **0.181186 ± 0.004931** | 0.158259 | 0.112095 | 0.008464 | 0.883219 | 0.109719 | 0.048212 |

0.181186 against 0.171839, so +0.0093 — outside the discard line of 0.177997, though by less than
iterations 14 and 15.

Seed A was genuinely encouraging: 0.1730 against the incumbent's seed-A 0.1818, and better on *every*
component simultaneously — the first candidate since iteration 12 to improve accuracy and grip
together rather than trading them. Seeds B and C did not reproduce it. Seed B in particular came out
at 0.1900 with `settle_time` 0.1306, the slowest of the three by a wide margin. The mean is dragged
over the line by that inconsistency rather than by a uniform regression.

`drop_rate` fell to 0.85%, the second-lowest of the entire search, and `action_slew` to 0.048, so the
history clearly did help the contact-level behavior it was aimed at — the hand grips better. What it
did not do is reduce `orient_rmse` (0.141 → 0.158), and `orient_rmse` is what the metric weights most.

**A practical note worth recording: this configuration breaks the frozen video tooling.** With
`history_length > 0`, mjlab's history buffer performs an in-place `torch.where(..., out=...)`, which
raises `RuntimeError: functions with out=... arguments don't support automatic differentiation` when
autograd is enabled. `prepare.score_checkpoint` is decorated `@torch.inference_mode()` so scoring is
unaffected and the metrics above are sound, but `view_policy.py` and `record_video.py` — both frozen
and neither wrapping inference in `no_grad` — crash. The video for this iteration was therefore
recorded by invoking the same frozen `record_video.main()` with autograd globally disabled
(`torch.set_grad_enabled(False)`), which leaves the recorder, its framing, its seed and its episode
count untouched. No frozen file was modified. This is a real drawback of the configuration
independent of its score: any observation-history variant would need that workaround for every
subsequent video.

**What the video shows** (`videos/iter_16_discard.mp4`). The most enveloping grasp of the search — the
fingers are curled further around the cube's faces than in any earlier iteration, wrapping rather than
cradling, with continuous contact and no drops. That matches the 0.85% drop rate directly. Target
alignment is good but not visibly better than the incumbent's.

**Status.** `discard`. 0.181186 > 0.177997. Iteration 12 remains the incumbent, `best_model/` is
unchanged, and `model.py` is reset to the iteration-12 state. **Four consecutive discards** — one more
triggers the agreed stop condition.

**Next.** `keep_held` 0.5 → 0.25: with drops at 0.9-1.5%, that term is buying safety no longer at
risk, and it penalises exactly the cube motion reorientation requires.

**User feedback.** "Keep going until we hit 20 or 5 discards. Change keep_held from 0.5 to 0.25."

---

### Iteration 17 — keep_held 0.5 → 0.25 (`36341fc`) — tie

**What was changed.** From the iteration-12 best, `model.py` reward dict only: `keep_held` weight
0.5 → 0.25, its `std` left at 0.04. Nothing else touched.

**Why.** `keep_held` is a Gaussian on how far the cube has slipped from its rest pose, so it
penalises cube motion — part of which is exactly what reorienting the cube requires. At the baseline,
which dropped 6.7% of episodes, that trade was clearly worth making. Recent configurations drop
0.9-1.5%, so the term was plausibly buying safety that is no longer at risk, at the cost of the
finger motion needed for finer reorientation. The target was `orient_rmse`, which every recent
failure had left untouched.

**What happened.** Genuinely ambiguous, which is what the `tie` classification exists for.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.188137 | 0.161745 | 0.115807 | 0.012695 | 0.878174 | 0.119941 | 0.045654 |
| B = 101 | 0.168198 | 0.129265 | 0.106052 | 0.022461 | 0.812500 | 0.063008 | 0.054908 |
| C = 202 | 0.173565 | 0.144355 | 0.105606 | 0.011719 | 0.885498 | 0.088701 | 0.058303 |
| **mean** | **0.176633 ± 0.005957** | 0.145122 | 0.109155 | 0.015625 | 0.858724 | 0.090550 | 0.052955 |

0.176633 against 0.171839: a difference of +0.0048, smaller than the incumbent's s.e. of 0.0062, so
|difference| <= sem_best and this is a **tie**. The protocol cannot resolve the two, the incumbent
stands, and no further work should be built on this candidate.

The per-seed picture is why it is unresolvable. Seed B produced `orient_rmse` 0.1293 and
`settle_time` 0.0630 — both the best single-seed values of the entire search, and a clear
demonstration that the hypothesis *can* work: freeing the grip constraint did let that run reorient
faster and more accurately. But it also gave seed B the highest drop rate of the three (2.2%), and
seed A moved the other way entirely (`orient_rmse` 0.1617, worse than the incumbent's seed-A 0.1554).
The 3-seed `orient_rmse` mean, 0.1451 against 0.1408, is slightly worse rather than better, so the
headline hypothesis is not supported on average even though one seed realised it convincingly.

`drop_rate` rose 0.0146 → 0.0156, i.e. halving the term cost essentially nothing in grip safety, which
does confirm the premise that the term was over-weighted for the current drop regime. It simply did
not convert that slack into accuracy reliably.

**What the video shows** (`videos/iter_17_tie.mp4`). Very close to the incumbent: fingers wrapped
around the cube with continuous contact, no drops in the rendered episodes, target arrow covered in
every sampled frame. If anything the fingers sit slightly more open than iteration 16's enveloping
grasp, consistent with a weaker rest-pose penalty, but the difference is at the edge of what the
contact sheet can show.

**Status.** `tie`. |0.176633 - 0.171839| = 0.0048 <= 0.006158. Iteration 12 remains the incumbent,
`best_model/` is unchanged, and `model.py` is reset to the iteration-12 state.

**On the stop condition.** This is not a discard, so the run of four consecutive discards is broken
under a literal reading of "5 consecutive discards". Under PROGRAM §1's rule that a tie "counts as
'no new best' for the stop conditions", it is the fifth consecutive iteration without a new best.
Either way iteration 20 is now the nearer bound, with three iterations left.

**Next.** `gamma` 0.99 → 0.97, the last untested item with a clear rationale, on the critic/learning
axis that produced the iteration-11 keep.

**User feedback.** "Go with the gamma change."

---

### Iteration 18 — gamma 0.99 → 0.97 (`09d57d6`) — discard

**What was changed.** From the iteration-12 best, `train.py` / `config_pars` only: `gamma` 0.99 →
0.97. `model.py` untouched — this is the first `train.py`-only change since iteration 5.

**Why.** At 50 Hz, `gamma=0.99` gives an effective horizon of roughly `1/(1-gamma)` = 100 steps =
2.0 s, but a goal segment lasts `GOAL_STEPS * STEP_DT` = 0.8 s and the following target is an
independent draw from the goal generator. The value function was therefore being asked to average
over two or three future goals it has no way to predict — pure variance in the value target.
`gamma=0.97` is about 33 steps = 0.66 s, matched to the goal the policy is actually in.

**What happened.** The diagnosis was right, the remedy made things worse.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.210232 | 0.174783 | 0.129093 | 0.021484 | 0.880371 | 0.129893 | 0.046550 |
| B = 101 | 0.188776 | 0.158335 | 0.109972 | 0.016602 | 0.912842 | 0.100083 | 0.046131 |
| C = 202 | 0.204881 | 0.165869 | 0.113669 | 0.023438 | 0.921875 | 0.104678 | 0.051913 |
| **mean** | **0.201296 ± 0.006448** | 0.166329 | 0.117578 | 0.020508 | 0.905029 | 0.111551 | 0.048198 |

0.201296 against 0.171839, so +0.0295 — the largest regression since iteration 10, and consistent
across all three seeds.

The intended mechanism fired unambiguously: mean value loss dropped to **0.0015**, the lowest of the
entire search and roughly a third of iteration 12's ~0.004. Shortening the horizon did make the value
function far easier to fit, exactly as predicted. The policy got worse anyway, which is the textbook
bias/variance trade: `gamma` controls both, and cutting variance this hard bought a correspondingly
more myopic objective. `drop_rate` rose 0.0146 → 0.0205 and `settle_time` 0.087 → 0.112, both
consistent with a policy that discounts the consequences of its current grip too quickly — dropping
the cube two seconds from now barely registers at `gamma=0.97`, whereas holding it is precisely a
long-horizon concern.

This mirrors iteration 11's lesson from the other side. There, giving the critic more information
lowered value loss *and* improved the policy, because the variance was removed without changing what
was being optimised. Here the same variance was removed by changing the objective itself, and the
objective got worse. Low value loss is not a goal in its own right — iterations 3, 5, 16 and 18 all
produced better-fitting critics and worse policies.

**What the video shows** (`videos/iter_18_discard.mp4`). Nothing visibly wrong: the cube is held for
the whole rollout, the fingers keep contact, the target arrow is covered in every sampled frame. The
grip looks slightly looser than iteration 16's enveloping grasp, which fits the raised drop rate, but
this is another iteration whose regression is not legible in the stills.

**Status.** `discard`. 0.201296 > 0.177997. Iteration 12 remains the incumbent, `best_model/` is
unchanged, and `train.py` is reset to the iteration-12 state. Two iterations remain before the
agreed bound of 20.

**Next.** Iteration 17's seed B reached the best `orient_rmse` and `settle_time` of the search but
its siblings did not follow — a good mode reached unreliably. Pair `keep_held=0.25` with a
privileged critic term for grasp risk, reducing variance by information (which worked in iteration
11) rather than by changing the objective (which failed here).

**User feedback.** "Combine keep_held 0.25 with the privileged critic extension."

---

### Iteration 19 — keep_held 0.25 + grasp_risk critic term (`8605bc2`) — tie

**What was changed.** From the iteration-12 best, `model.py` only, two coupled edits:

| | Iteration 12 | Iteration 19 |
|---|---|---|
| `keep_held` weight | 0.5 | **0.25** |
| critic privileged terms | `cube_lin_vel`, `goal_yaws`, `phase` | + **`grasp_risk`** (2 dims) |

`grasp_risk` is the cube's height above the drop threshold and its slip distance from the rest pose —
the two ground-truth quantities that make a near-drop predictable, and precisely what `keep_held` is
computed from. Actor unchanged at 82 dims; critic 91 → 93.

**Why.** Iteration 17 halved `keep_held` alone and tied, but its seed B produced `orient_rmse` 0.1293
and `settle_time` 0.0630, the best single-seed values of the search, while seeds A and C did not
follow. That reads as a real but unreliable mode: the weaker grip penalty does free the finger motion
needed for finer reorientation, but it also removes the reward's pricing of grasp risk, and whether a
run finds a good balance becomes luck. Giving the critic the risk signal directly should let it price
what the reward no longer does — variance reduction by information, the mechanism that worked in
iteration 11, rather than by changing the objective, the mechanism that failed in iteration 18.

**What happened.** The closest result of the search, and formally a tie.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.183605 | 0.163877 | 0.117577 | 0.005859 | 0.894287 | 0.115596 | 0.046227 |
| B = 101 | 0.166954 | 0.137901 | 0.097847 | 0.012695 | 0.855225 | 0.085366 | 0.054524 |
| C = 202 | 0.160946 | 0.135155 | 0.093029 | 0.009766 | 0.870361 | 0.081870 | 0.053420 |
| **mean** | **0.170502 ± 0.006777** | 0.145644 | 0.102818 | 0.009440 | 0.873291 | 0.094277 | 0.051390 |

0.170502 against 0.171839 — nominally **below** the incumbent by 0.0013, but |difference| = 0.0013 is
far inside the incumbent's s.e. of 0.0062, so this is a `tie`. The protocol cannot resolve the two,
the incumbent stands, and no further work is built on this candidate. This is the correct call and
also a good illustration of why the `tie` category exists: a naive reading of "0.1705 < 0.1718" would
have recorded a new best from a difference roughly a fifth of the noise floor.

The pairing did do what it was meant to. Against iteration 17 (`keep_held=0.25` alone), adding the
critic term improved the mean from 0.176633 to 0.170502 and cut `drop_rate` from 0.0156 to 0.0094 —
so the critic could indeed price the risk the reward stopped pricing, and the drop rate is now the
joint-best of the search alongside iteration 13's 0.0065. Seed dispersion also narrowed slightly
(s.e. 0.0060 → 0.0068 is comparable, but the range fell from 0.0199 to 0.0227 — not a real
improvement, so the "unreliable mode" was not actually stabilised).

Against the incumbent, the trade is the familiar one in miniature: `drop_rate` much better (0.0094
vs 0.0146), `orient_rmse` slightly worse (0.1456 vs 0.1408), `settle_time` slightly worse (0.0943 vs
0.0868), `success_rate` better (0.873 vs 0.846). The composite lands within a thousandth. Three
iterations (13, 17, 19) have now landed within 0.008 of the incumbent from three different
directions, which is a reasonable sign that this configuration family is at a local optimum that the
three-seed protocol cannot see past.

**What the video shows** (`videos/iter_19_tie.mp4`). Indistinguishable from the incumbent, as the
score difference implies: fingers wrapped with continuous contact, no drops, target arrow covered in
every sampled frame. The grip looks a shade more secure than iteration 17's, consistent with the
lower drop rate.

**Status.** `tie`. |0.170502 - 0.171839| = 0.0013 <= 0.006158. Iteration 12 remains the incumbent,
`best_model/` is unchanged, and `model.py` is reset to the iteration-12 state.

**Next.** The last slot under the agreed bound of 20. Combine the two best near-misses: iteration
13's full goal schedule with iteration 19's `keep_held=0.25` + `grasp_risk` critic term — the only
untried combination of changes that individually came close.

**User feedback.** "Go with option 1."

---

### Iteration 20 — full goal schedule + keep_held 0.25 + grasp_risk critic (`11a5485`) — discard

**What was changed.** From the iteration-12 best, `model.py` only, three edits taken verbatim from
the two near-misses:

| | Iteration 12 | Iteration 20 | from |
|---|---|---|---|
| `goal_lookahead` | next yaw + time (2 dims) | full schedule (8 dims) | iteration 13 |
| `keep_held` weight | 0.5 | 0.25 | iteration 19 |
| critic privileged terms | 3 terms | + `grasp_risk` | iteration 19 |

Actor 82 → 88, critic 91 → 99.

**Why.** Iterations 13 and 19 were the two closest results of the search (+0.007 and -0.001 against
the incumbent) and they failed for complementary reasons. Iteration 13 bought a large `success_rate`
and `hold_err` gain but paid in `orient_rmse`; iteration 19 cut `drop_rate` to the joint-best of the
search but nudged `orient_rmse` the same way. Neither had been tried with the other, and there was a
plausible synergy: if the full schedule removes the need to leave a target early and the critic prices
grasp risk directly, the accuracy cost of each might not compound.

**What happened.** Seed A showed exactly the hoped-for synergy; the other two seeds did not.

| Seed | `reorient_score` | `orient_rmse` | `hold_err` | `drop_rate` | `success` | `settle_time` | `action_slew` |
|---|---|---|---|---|---|---|---|
| A = 3742 | 0.175382 | 0.155882 | 0.100887 | 0.003906 | 0.950195 | 0.095356 | 0.051979 |
| B = 101 | 0.204801 | 0.168297 | 0.113983 | 0.020508 | 0.931152 | 0.104248 | 0.053324 |
| C = 202 | 0.185985 | 0.156270 | 0.092140 | 0.013672 | 0.952148 | 0.093545 | 0.053476 |
| **mean** | **0.188723 ± 0.008602** | 0.160150 | 0.102337 | 0.012695 | 0.944498 | 0.097716 | 0.052926 |

0.188723 against 0.171839, so +0.0169 — a discard.

Seed A is the interesting run: `success_rate` 0.950 and `drop_rate` 0.0039, both at the level
iteration 13 reached, with `orient_rmse` 0.1559 against the incumbent's seed-A 0.1554 — i.e. it got
iteration 13's gains without iteration 13's RMS cost, which is precisely what the combination was
supposed to do. Seed B then came in at 0.2048, worse than either parent at that seed (iteration 13's
seed B was 0.1778, iteration 19's 0.1670), with `drop_rate` 0.0205.

Across the three seeds the combination did hold onto the secondary-metric gains — `success_rate`
0.944, the second-highest of the search, and `hold_err` 0.1023 — but `orient_rmse` landed at 0.1602,
worse than either parent's (0.1568 and 0.1456), and the spread widened (s.e. 0.0086, against 0.0069
and 0.0068 for the parents). Stacking the two changes did not average their behaviour; it produced a
configuration that is both slightly worse on the selected metric and less reproducible than either
component alone.

**What the video shows** (`videos/iter_20_discard.mp4`). Very close to the incumbent and to iterations
13 and 19: fingers wrapped around the cube with continuous contact, no drops in the rendered episodes,
target arrow covered in every sampled frame. As with every iteration since 12, the differences that
the metrics record are not visible at this sampling density.

**Status.** `discard`. 0.188723 > 0.177997. Iteration 12 remains the incumbent, `best_model/` is
unchanged, and `model.py` is reset to the iteration-12 state.

This is iteration 20, the agreed bound. See the closing summary below.

---

## Closing summary — experiment `exp04`

Twenty-one iterations (0-20), sixty-three training runs, all three seeds completed on every
iteration and no crashes. Outcome: **4 keeps, 3 ties, 14 discards.**

### Result

| | baseline (iter 0) | best (iter 12) | change |
|---|---|---|---|
| `reorient_score` | 0.311938 ± 0.011874 | **0.171839 ± 0.006158** | **−44.9%** |
| `orient_rmse` | 0.214197 | 0.140849 | −34.2% |
| `hold_err` | 0.181423 | 0.105370 | −41.9% |
| `drop_rate` | 0.067383 | 0.014649 | −78.3% |
| `success_rate` | 0.805176 | 0.846273 | +5.1% |
| `settle_time` | 0.112821 | 0.115386 | +2.3% |
| `action_slew` | 0.101194 | 0.054472 | −46.2% (see caveat) |

Held-out test on the best checkpoint: `test_orient_rmse` 0.162172, `test_reorient_score` 0.189516
(seed 24601, 2048 envs), against that checkpoint's own validation figures of 0.155882 / 0.181815 —
a small, uniform generalisation gap.

### What the final controller is

Three changes from the baseline, all in `model.py`; `train.py` is byte-identical to the baseline.

1. **Delta / incremental action interface** (iteration 7). `state <- clip(state + DELTA_SCALE *
   action, ±HAND_ACTION_SCALE)`, `target = grasp_pose + state`. A zero action holds the current
   target instead of snapping back to the grasp pose. Effective joint-offset scale unchanged.
   Carries the 17-dim integrator state as an actor observation.
2. **`DELTA_SCALE = 0.2`** (iteration 8), bracketed on both sides (0.1 → 0.230, 0.35 → 0.222).
3. **Asymmetric actor-critic + goal lookahead** (iterations 11-12): critic-only `cube_lin_vel`,
   `goal_yaws`, `phase`; actor-side next target yaw and time to the switch.

Rewards, PPO hyperparameters and network are exactly the baseline's.

### What was learned

**The action interface was worth more than everything else combined.** Iterations 7-8 alone took the
score from 0.312 to 0.206, about 75% of the total gain. Reward weights and the learning setup —
eight iterations between them — produced nothing.

**Holding a cube in a palm-up hand is an active process.** Iterations 2, 4, 5 and 6 each made the
hand calmer by a different mechanism (rate penalty, annealed exploration, smaller network, capped
noise) and each raised the drop rate. Every configuration with `action_slew` below the baseline's
0.101 had a drop rate of 0.11 or worse. The baseline's constant finger tremor was doing real work.
The delta interface then improved on it by making small corrections cheap rather than by suppressing
motion.

**A better-fitting critic is not the goal.** Iterations 3, 5, 16 and 18 all produced lower value loss
and worse policies; iteration 18 reached the lowest value loss of the search (0.0015) with one of the
worst scores. What worked in iteration 11 was removing value variance *by adding information*, not by
changing the objective.

**The task has an accuracy/RMS frontier the metric picks a side of.** Iterations 13, 14 and 15
improved `success_rate` to 0.92-0.95 and each cost `orient_rmse`; the composite ranked them in exact
reverse order of `success_rate`. Goal windows are 0.80 s with a 0.40 s hold, and a policy cannot both
dwell on a target to the last step and already be turning when the next arrives. **The selected
controller (iteration 12, `success_rate` 0.846) is not the best controller by end-of-hold accuracy —
iteration 13 (0.950) and iteration 19 (0.873) are better there.** Anyone using this work should
decide which they want; both are recorded and reproducible from their commits.

**The `tie` classification earned its place.** Iterations 17 and 19 differed from the incumbent by
0.005 and 0.001 with a noise floor of 0.006. Iteration 19 was nominally *below* the incumbent;
calling it a keep would have recorded noise as a result.

### Caveat carried through the record

`action_slew` measures the mean per-step |Δ policy action|. Under the baseline's absolute convention
that is the change in joint target; under the delta convention the action *is* a rate, so it measures
the change in commanded rate. **`action_slew` is not comparable between iterations 0-6 and 7-20**,
and the −46.2% headline against the baseline is not a smoothness claim. Holding it fixed at the
baseline value, iteration 12 would still score 0.1861 against 0.3119, so no conclusion in this
journal depends on that term.

### Threads left open

- Iteration 16 (observation history) had the best seed-A run of any candidate and failed on seed
  variance, not on mechanism. It also breaks the frozen video tooling under autograd.
- Iteration 13's full goal schedule missed a keep by 0.001 and dominates the incumbent on every
  secondary metric.
- A one-sided closing-rate reward (`clamp(closing, min=0)`) would avoid the flaw that made
  iteration 15 reward caution.
- The three-seed protocol cannot resolve differences below ~0.006, and the last eight iterations
  mostly produced differences of that size. More seeds, not more ideas, is what the next stage needs.
