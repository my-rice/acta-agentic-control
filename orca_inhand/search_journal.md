# Search Journal — Orcahand In-Hand Reorientation (autonomous)

**Run tag:** `exp01` — branch `orca_inhand_auto/exp01`
**Seeds (from `prepare.py`):** A = `prepare.SEED` = **3742**, B = `prepare.CONFIRM_SEEDS[0]` = **101**, C = `prepare.CONFIRM_SEEDS[1]` = **202**.
**Selection metric:** `val_reorient_score = val_orient_rmse + 1.0 * val_drop_rate + 0.3 * val_action_slew` (minimize), 3-seed mean, decided against the incumbent with the `keep` / `tie` / `discard` rule of PROGRAM.md §1.
**Budget:** 21 iterations (0..20), three training runs each.

> **Rendering note (machine constraint, not a protocol change).** `MUJOCO_GL=egl` cannot
> initialise on this host: PyOpenGL 3.1.10 finds `libEGL.so.1` but there is no
> `libGL.so`/`libOpenGL.so` installed, so `mujoco.egl` fails at import. All videos are
> therefore rendered with `MUJOCO_GL=osmesa` (software rasteriser), which works. Framing,
> seed (`EVAL_SEED`) and episode count are untouched, so the videos stay comparable.
> `record_video.py`'s contact sheet needs `ffprobe`, which is not installed either; the
> 5x3 sheet is rebuilt by hand with `ffmpeg` at `checkpoints/video_grid.png`.

---

## Iteration 0 — baseline (status: `baseline`, and the incumbent best)

**What was changed.** Nothing. `model.py` and `train.py` are exactly as the branch starts
(commit `e00ba38`), so every later candidate has a clean reference.

**What happened.** Three runs, one per seed, one at a time.

| seed | `val_reorient_score` |
|---|---|
| A = 3742 | 0.308984 |
| B = 101 | 0.313511 |
| C = 202 | 0.329547 |

**mean = 0.317347 +/- 0.006238 (s.e.)**. Sub-metrics (3-seed means):
`orient_rmse` 0.214490 rad, `hold_err` 0.181710 rad, `drop_rate` 0.073568,
`success_rate` 0.809082, `settle_time` 0.113159 s, `action_slew` 0.097632 (~2.44 rad/s).

The seed spread is small (s.e. 0.0062, ~2% of the mean), so the noise floor for this
protocol is about +/-0.006 — a candidate has to beat 0.3111 to count as a `keep`.

**Where the score comes from.** `orient_rmse` is 0.2145 of the 0.3173 total (68%),
`drop_rate` contributes 0.0736 (23%) and `0.3 * action_slew` only 0.0293 (9%). The
reorientation error is the bottleneck by a wide margin.

**Behaviour (from the video).** `videos/iter_00_baseline.mp4` (and this is also the
current best policy's video, `best_model/policy.mp4`, since the baseline is the
incumbent). The hand keeps the cube cradled in the palm for both rendered episodes —
no drop, no squeeze-out. The green (target) and orange (current) yaw arrows sit almost
on top of each other for most of each goal window, and visibly separate only in the few
frames right after a goal switch, which matches the very short `settle_time` (0.11 s).
What the video does *not* show is any decisive, large in-hand rotation: the fingers
shuffle and re-seat around the cube, nudging it a few degrees at a time, and the cube's
yaw ends up "close enough" rather than on target. That is the signature of the numbers:
error crosses the 0.15 rad success threshold quickly, then stalls at an RMS of ~0.18 rad
(~10 deg) instead of converging to zero.

**Next change and why.** The bottleneck is the residual steady-state error, not the
speed of the response and not smoothness. `hold_err` (0.182) is nearly as large as
`orient_rmse` (0.214), so most of the cost is accumulated *while holding*, after the
policy has already got close. The only shaping pressure on that error is the Gaussian
kernel `exp(-e^2/std^2)` with `std=0.25`, whose gradient goes to zero as `e -> 0`: once
the cube is within ~10 deg there is almost nothing left pulling it in, and the residual
error is cheaper to tolerate than to fix. Iteration 1 therefore enables the
`reorient_reach` L1 term with weight **-2.0** (the lever the protocol leaves inactive at
0.0). L1 has a constant-magnitude gradient at every distance, including arbitrarily close
to zero, so it should keep pulling the cube onto the target through the hold windows.
Expected effect: `hold_err` and hence `orient_rmse` fall; the risk is a more aggressive
policy that squeezes or spins the cube out of the hand, which would show up as a higher
`drop_rate` and/or `action_slew`, so both are watched.

---

## Iteration 1 — enable the L1 `reorient_reach` penalty at -2.0 (status: `discard`)

**What was changed.** In `model.py`, the `reorient_reach` reward term (the L1 folded-yaw
penalty, `|e|`) was switched on from weight `0.0` to **`-2.0`**. Commit `b6350d9`. One
change, nothing else touched.

**Why.** Iteration 0 showed the cost is dominated by residual orientation error
(`orient_rmse` 0.2145 of a 0.3173 total) and that the error persists through the hold
windows (`hold_err` 0.182). The only term shaping that error was the Gaussian kernel,
whose gradient vanishes as the error goes to zero, so the last ~10 deg had almost no
pressure on it. L1 has a constant-magnitude gradient everywhere, so the expectation was a
lower `hold_err` and hence a lower `orient_rmse`.

**What happened.**

| seed | `val_reorient_score` | vs baseline |
|---|---|---|
| A = 3742 | 0.342622 | +0.034 |
| B = 101 | 0.352828 | +0.039 |
| C = 202 | 0.290633 | -0.039 |

**mean = 0.328694 +/- 0.019257 (s.e.)** against the incumbent 0.317347 +/- 0.006238.
`0.328694 > 0.317347 + 0.006238`, so this is a **discard**.

The sub-metrics say why, and they are consistent across seeds even though the composite
is not: `action_slew` rose from 0.097632 to **0.123412** (+26%), `hold_err` from 0.181710
to 0.189339, and `success_rate` fell from 0.809 to 0.784. `orient_rmse` was flat
(0.215173 vs 0.214490) — the term bought *no* accuracy at all and paid for it in
smoothness. The seed spread also tripled (s.e. 0.0193 vs 0.0062), i.e. the constant-
gradient penalty makes training less stable, not just worse on average.

**What the video shows.** `videos/iter_01_discard.mp4` versus the incumbent
`best_model/policy.mp4`. The difference is obvious in the contact sheet: where the
baseline keeps all four fingers curled around the cube and re-seats them in small
increments, this policy repeatedly flings the index and middle fingers wide open, away
from the cube, and then slaps them back. In several frames the cube is visibly tilted
rather than sitting flat on the palm. It is pawing at the cube instead of cradling and
turning it. That is exactly the +26% `action_slew`, and it explains the worse drops on
seeds A and B: a constant penalty on `|e|` at every step makes *any* motion that might
reduce the error worth attempting, including motions that break the grasp.

**Decision.** `discard`. The repository is reset to the baseline commit before the next
candidate; the incumbent best remains iteration 0 at 0.317347 +/- 0.006238.

**Next change and why.** The lesson is that the far-field error and the near-field error
want *different* shaping, and a single constant-gradient penalty applied to both makes
the policy reckless. Looking again at where the error lives: `success_rate` is 0.81 while
`orient_rmse` is 0.215 rad — most goals *do* land inside the 0.15 rad threshold, so the
RMS is dominated by a minority of hard goals that need a large rotation and never get
there. With `std = 0.25`, a 0.6 rad error earns `exp(-5.8) ~ 0.003`: the reward is flat
out there, so the policy has no incentive to attempt the big rotations at all, and it is
optimal to sit still and collect `keep_held`. Iteration 2 therefore reshapes the
reorientation kernel itself into a **two-scale (coarse + fine) Gaussian**:
`0.5 * exp(-e^2/0.45^2) + 0.5 * exp(-e^2/0.10^2)`, same total weight 1.0 and the same
maximum of 1.0 at zero error. The coarse lobe gives a real, bounded gradient out at
0.4-0.8 rad where the current kernel is flat, so the hard goals become worth attempting;
the fine lobe puts a sharp peak inside the success threshold so precision still pays.
Unlike L1 the reward stays bounded and its gradient still fades at the extremes, which
should avoid the flailing seen here. Expected effect: `orient_rmse` and `settle_time`
fall on the hard goals, `success_rate` rises; watch `drop_rate` and `action_slew` for the
same recklessness this iteration showed.
