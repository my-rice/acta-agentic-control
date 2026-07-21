## Benchmark

### Model

- **Platform:** Orcahand v2 (right hand): a fixed-base dexterous hand simulated in MuJoCo (via the `mjlab` framework).
- **Nominal physical model:** 17 actuated revolute joints (1 wrist + 4 thumb + 3 on each of the four fingers), each driven by a MuJoCo position (PD) servo. The hand is welded at the wrist and mounted **palm-up**, so gravity cradles a manipulated object in the fingers. **Contacts are enabled** — this is a contact-rich manipulation task.
- **Object:** a single free-floating rigid **cube** (3.6 cm edge) resting in the palm. It has 4-fold rotational symmetry about the vertical axis.
- **State:** joint positions/velocities of the 17 joints, plus the cube's pose (position + orientation) and velocity.
- **Inputs:** joint-position targets (offsets from a cupping grasp pose) for the 17 joints, applied at 50 Hz.
- **Outputs:** the cube's measured orientation, scored against the goal.

---

### Task

- **Type:** contact-rich **in-hand reorientation** — rotate the held cube about the vertical (palm-normal) axis to a target yaw, without dropping it.
- **Goal:** each episode the cube is respawned in the palm at a random yaw, and the policy is given a schedule of target yaw angles (piecewise-constant) it must rotate the cube to and hold. Because the cube is symmetric every 90°, the yaw error is folded modulo 90° (so the error magnitude is at most 45°); target yaws are sampled within about ±34°.
- **Initial condition:** the hand starts each episode in a fixed cupping **grasp pose** (a small random jitter), holding the settled cube.
- **Physical setup:** simulation timestep `0.005 s`, control decimation `4` → **50 Hz** control; each episode is a short settle window followed by a sequence of reorientation goals.

---

### Controller

A reinforcement-learning policy (PPO) outputs joint-position target offsets on top of the low-level PD servos (a zero action holds the grasp).

The agent may tune three levels:

1. **Low-level control**: the PD gains (stiffness `HAND_KP`, damping `HAND_KD`) and the action scale (how much joint motion one unit of policy output commands).
2. **Reward and observations**: the reward terms that drive training (reorientation, keeping the object held, smoothness) and what the policy observes (joint state, cube pose/velocity, target and yaw error).
3. **Learning**: the PPO hyperparameters, the actor/critic network, and the exploration (action-distribution) parameters.

The actuator torque limit, armature, friction loss, the palm-up mounting, the cube, and the grasp pose are frozen hardware/task settings the agent cannot change.

---

### Evaluation

Each candidate is evaluated by rolling out the trained policy deterministically on a fixed-seed batch of episodes.

The primary metric is **`reorient_score`** (to be minimized) = `orient_rmse + lambda * drop_rate`:

- **`orient_rmse`**: the RMS folded yaw error (radians) between the cube and its target, over every scored control step;
- **`drop_rate`**: the fraction of episodes in which the cube fell out of the hand (dropped below the palm) at any point.

Both are read straight from the simulator (measured cube pose vs. target), so the metric does not depend on the training reward.

Three further quantities are reported for context but not used for selection:

- **`hold_err`**: yaw error restricted to the steady-state hold windows of each goal;
- **`success_rate`**: the fraction of goals reached within the success threshold (and not dropped);
- **`settle_time`**: how long the hand takes to reorient below the threshold after a goal switch.

Selection uses a validation batch to decide which candidates to keep; a separate, held-out batch is used only for the final report. Because this is a contact-rich, high-variance task, a promising candidate is re-confirmed at extra training seeds before it is trusted.
