## Benchmark

### Model

- **Platform:** Orcahand v2 (right hand): a fixed-base dexterous hand simulated in MuJoCo (via the `mjlab` framework).
- **Nominal physical model:** 17 actuated revolute joints (1 wrist + 4 thumb + 3 on each of the four fingers), each driven by a MuJoCo position (PD) servo; the hand is welded at the wrist (no arm, no floating base, no object). Contacts are globally disabled, so the dynamics are a smooth articulated tree under gravity.
- **State:** joint positions and velocities of the 17 joints.
- **Inputs:** joint-position targets (offsets from home) for the 17 joints, applied at 50 Hz.
- **Outputs:** measured joint positions of the 17 joints, scored against the reference.

---

### Task

- **Type:** contact-free joint-space tracking of a time-varying reference.
- **Reference:** each episode sweeps, with smooth min-jerk transitions, through a random permutation of a fixed set of named hand poses, holding briefly at each before moving to the next.
- **Named poses (17-D joint-angle vectors, frozen):** `open` (flat hand / home), `fist`, and a finger-count series — `one` (index finger only; also readable as a `point` gesture), `two`, `three`, `four`, `five` (all four fingers up with the thumb splayed out).
- **Initial condition:** the hand starts each episode from a random pose near the home configuration.
- **Physical Setup:** simulation timestep `0.004 s`, control decimation `5` → **50 Hz** control; episode length is one full pose sweep (a short hold at each pose plus a min-jerk transition between consecutive poses).

---

### Controller

A reinforcement-learning policy (PPO) outputs joint-position targets on top of the low-level PD servos.

The agent may tune three levels:

1. **Low-level control**: the PD gains (stiffness `HAND_KP`, damping `HAND_KD`) and the action scale (how much joint motion one unit of policy output commands).

2. **Reward and observations**: the reward terms that drive training and what the policy observes.

3. **Learning**: the PPO hyperparameters, the actor/critic network, and the exploration (action-distribution) parameters.

---

### Evaluation

Each candidate is evaluated by rolling out the trained policy deterministically on a fixed-seed batch of episodes.

The primary metric is **`track_score`** (to be minimized) = `track_rmse + lambda * hold_vel_rmse`: the whole-trajectory RMS joint tracking error (`track_rmse`, radians, over every control step) plus a steady-state smoothness penalty (`hold_vel_rmse`, the RMS joint velocity during the holds, rad/s, where the reference is static so any motion is unwanted). Both are read straight from the simulator (measured joint positions and velocities against the reference) so the metric does not depend on the training reward.

Three further quantities are only reported for context but not evaluated for selection:

- **`hold_rmse`**: tracking accuracy during the steady-state hold windows;
- **`settle_time`**: how long the hand takes to converge after each pose transition;
- **`success_rate`**: the fraction of poses reached within the success threshold.

Selection uses a validation batch to decide which candidates to keep; a separate, held-out batch is used only for the final report.
