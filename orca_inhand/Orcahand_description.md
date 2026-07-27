## Benchmark

### Model

- **Platform:** the Orcahand v2 (right hand), a fixed-base dexterous hand simulated in MuJoCo (via the `mjlab` framework).
- **Nominal physical model:** 17 actuated revolute joints (1 wrist + 4 thumb + 3 on each of the four fingers), each driven by a MuJoCo position (PD) servo. The hand is welded at the wrist and mounted palm-up, so gravity cradles a manipulated object in the fingers.
- **Object:** a single free-floating rigid red cube resting in the palm.
- **State:** joint positions/velocities of the 17 joints, plus the cube's pose (position + orientation) and velocity.
- **Inputs:** joint-position targets (offsets from a cupping grasp pose) for the 17 joints, applied at 50 Hz.
- **Outputs:** the cube's measured orientation, scored against the goal.

---

### Task

- **Type:** contact-rich **in-hand reorientation**: rotate the held cube about the vertical (palm-normal) axis to a target yaw, without dropping it.
- **Goal:** each episode the cube is respawned in the palm at a random yaw, and the policy is given a schedule of target yaw angles (piecewise-constant) it must rotate the cube to and hold. Because the cube is symmetric every 90 degrees, the yaw error is folded modulo 90 degrees (so the error magnitude is at most 45 degrees); target yaws are sampled within about ±34 degrees.
- **Initial condition:** the hand starts each episode in a fixed cupping **grasp pose** (a small random jitter), holding the settled cube.
- **Physical setup:** simulation timestep `0.005 s`, control decimation `4`, that corresponds to **50 Hz** control; each episode is a short settle window followed by a sequence of reorientation goals.

---

### Controller

A reinforcement-learning policy (PPO) outputs joint-position target offsets on top of the low-level PD servos (a zero action holds the grasp).

The agent may tune two levels:

1. **Reward and observations**: the reward terms that drive training (reorientation, keeping the object held, smoothness) and what the policy observes (joint state, cube pose/velocity, target and yaw error).
2. **Learning**: the PPO hyperparameters, the actor/critic network, and the exploration (action-distribution) parameters.

The actuator gains, torque limits, armature, friction loss, the palm-up mounting, the cube, and the grasp pose of the task settings cannot be changed by the agent.

---

### Evaluation

Each candidate is evaluated by rolling out the trained policy deterministically on a fixed-seed batch of episodes.

The primary metric to minimize is

**`reorient_score`** = `orient_rmse + drop_lambda * drop_rate + smooth_lambda * action_slew`,

with `drop_lambda = 1.0` and `smooth_lambda = 0.3`:

- **`orient_rmse`**: the RMS folded yaw error (radians) between the cube and its target, over every scored control step;
- **`drop_rate`**: the fraction of episodes in which the cube fell out of the hand (dropped below the palm) at any point;
- **`action_slew`**: a control smoothness computed as the mean per-step, per-joint absolute change of the deterministic policy's action over the rollout (also reported as joint slew in rad/s).

All three are read straight from the simulator (measured cube pose, cube height, and the policy's own actions). The metric does not depend on the training reward.

Three further quantities are reported for context but not used for selection:

- **`hold_err`**: yaw error restricted to the steady-state hold windows of each goal;
- **`success_rate`**: the fraction of goals reached within the success threshold (and not dropped);
- **`settle_time`**: how long the hand takes to reorient below the threshold after a goal switch.

Selection uses a validation batch to decide which candidates to keep; a separate, held-out batch is used only for the final report. Because this is an high-variance task, every candidate is trained at three fixed training seeds and selected on the 3-seed mean.