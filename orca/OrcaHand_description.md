# OrcaHand Joint-Tracking Benchmark

## 1. System Description

The benchmark is a **fixed-base dexterous hand** performing a **contact-free
joint-space tracking** task in the MuJoCo simulator (via the `mjlab` framework):

- **Plant**: the right **OrcaHand** — 17 actuated revolute joints (1 wrist +
  4 thumb joints + 3 joints on each of the four fingers), each driven by a
  MuJoCo position (PD) servo. The hand is welded at the wrist; there is no arm,
  no floating base, and no object. **Contacts are globally disabled**, so the
  dynamics are a smooth articulated tree under gravity — the challenge is
  control, not contact.
- **State**: the joint positions and velocities of the 17 joints.
- **Task**: each episode the hand starts from a **random pose near the home
  configuration** and must track a **time-varying joint-space reference**. The
  reference sweeps, with smooth (min-jerk) transitions, through a
  **random permutation of a fixed set of named hand poses**, holding briefly at
  each one before moving to the next.
- **Named poses** (17-D joint-angle vectors, frozen): `open` (flat hand),
  `fist` (power grasp), `pinch`, `point`, `spread`, `tripod`. Because contacts
  are disabled, poses whose fingertips would overlap (fist, pinch) are perfectly
  valid reference targets.
- **Inputs**: joint-position targets (offsets from home) for the 17 joints,
  applied at 50 Hz.
- **Output being scored**: the measured joint positions versus the reference,
  over the whole trajectory.

```
      reference:   open ──▶ fist ──▶ pinch ──▶ point ──▶ spread ──▶ tripod
                    │hold│ move │hold│ move │hold│ move │ ...        (per episode,
   hand (random ────┘    the controller must track this moving joint target      random order)
   start pose)           and settle on each held pose
```

## 2. Physical Setup

- Simulation timestep `0.004 s`, control decimation `5` → **50 Hz** control.
- Episode length is the time to sweep the whole pose set: a short hold at each
  pose plus a min-jerk transition between consecutive poses.
- Gravity acts along `-z` and loads the fingers throughout; there is no ground
  plane and no object (the hand moves in free space).
- The **actuator torque limit and armature (reflected rotor inertia) are frozen
  hardware**. They are what make the task non-trivial even though the hand is
  fully actuated: the reference moves fast enough that the transitions partially
  saturate the torque and the armature limits the servo bandwidth, so a naive
  fixed-gain PD lags and overshoots on the moves. They live in `prepare.py`
  (not `model.py`) precisely so the controller cannot make tracking trivial by
  handing itself more actuator authority.

## 3. Controller

The controller is a **reinforcement-learning policy** (PPO, via `rsl_rl`) that
outputs joint-position targets, layered on top of the low-level **PD servos**.
The agentic tuning surface therefore spans three levels:

- **Low-level control** — the PD gains (`HAND_KP`, `HAND_KD`) and the action
  scale (`model.py`).
- **Reward / observations** — how the reference, the tracking error, and the
  motion smoothness are observed and rewarded (`model.py`).
- **Learning** — the PPO hyperparameters, the actor/critic network, and the
  exploration (action-distribution) parameters (`train.py`).

## 4. Evaluation

- **Metric (minimize)**: `track_rmse` — the **whole-trajectory RMS joint
  tracking error** (radians), accumulated over every control step of a
  deterministic, fixed-seed evaluation batch. It captures the transient tracking
  on the fast moves, which is where controllers differ.
- **Secondary (report only)**: `hold_rmse` (tracking RMSE restricted to the hold
  windows — steady-state accuracy), `settle_time` (mean time after a transition
  until the error first drops below the success threshold), and `success_rate`
  (fraction of held poses reached within the threshold).
- The metric is read directly off the simulator (measured joint positions vs.
  the reference), so it is **independent of the reward** the controller was
  trained with and cannot be reward-hacked. It is deterministic (fixed
  evaluation seed, contacts disabled, no observation noise, mean-action policy).
- A validation batch (`EVAL_SEED`) drives all keep/discard decisions; a separate
  held-out batch (`TEST_SEED`) is used only for final reporting.
