from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

# ---------------------------------------------------------------------------
# Paths.
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
CARTPOLE_XML = SCRIPT_DIR / "assets" / "cartpole" / "cartpole.xml"
assert CARTPOLE_XML.exists(), f"Missing cartpole model: {CARTPOLE_XML}"

RUN_POINTER = SCRIPT_DIR / "checkpoints" / "last_run.json"

# Simulation / control timing. The plant is stepped at SIM_TIMESTEP; the
# controller runs once per DECIMATION sim steps, i.e. every CONTROL_PERIOD
# seconds. DECIMATION is calibrated (at benchmark-design time) so that the
# baseline PARAMS in model.py land feasible with modest headroom; it is part of
# the task, NOT a tuning knob.
SIM_TIMESTEP = 0.01
DECIMATION = 2               # -> 50 Hz control.
CONTROL_PERIOD = DECIMATION * SIM_TIMESTEP   # 0.02 s.
CONTROL_PERIOD_MS = CONTROL_PERIOD * 1e3     # 20 ms real-time budget.

EPISODE_LENGTH_S = 10.0
SETTLE_WINDOW_S = 2.0        # the pole must stay upright for the final 2 s.
NUM_CONTROL_STEPS = round(EPISODE_LENGTH_S / CONTROL_PERIOD)     # 500.
NUM_SETTLE_STEPS = round(SETTLE_WINDOW_S / CONTROL_PERIOD)       # 100.

# Success definition (both must hold for EVERY step of the final settle window).
ANGLE_SUCCESS = 0.05         # |wrap(pole_angle)| within 0.05 rad of upright.
CART_SUCCESS_BOUND = 0.5     # |cart position| within 0.5 m of centre.
CART_LIMIT = 1.8             # rail half-length (model joint range); reference only.

# FROZEN evaluation cost weights for the reported `mean_cost` (integrated
# quadratic cost). These are deliberately INDEPENDENT of model.PARAMS so that
# reshaping the controller's own cost cannot inflate/deflate this number.
EVAL_Q = {"q_angle": 1.0, "q_cart": 0.1, "q_ctrl": 0.01}

# FROZEN failure charge for `cartpole_score`, in the same units as `mean_cost`.
# An initial condition that does not end up held upright is charged what doing
# nothing would have cost: the integrated EVAL_Q cost of a zero-control rollout
# from the first validation IC, measured once and frozen here rather than
# recomputed, so the metric cannot drift.  The __main__ sanity check re-measures
# it and fails loudly if the plant ever changes underneath this number.
FAIL_COST = 96.15

# Seeds.
IC_SEED = 4242               # validation initial conditions.
TEST_IC_SEED = 90210         # held-out initial conditions (test.py only).
MPPI_BASE_SEED = 1000        # per-IC seed for the controller's sampler.

N_VAL_ICS = 20
N_TEST_ICS = 40

# Initial-condition ranges: pole hanging DOWN (angle ~ pi) with a small
# perturbation to break the swing-direction symmetry; cart near centre; zero
# velocities. Fixed given the seed.
IC_ANGLE_DOWN = np.pi
IC_ANGLE_PERTURB = 0.15      # rad.
IC_CART_PERTURB = 0.10       # m.

# The SELECTION metric: one scalar, minimized, subject to the real-time gate.
#   cartpole_score = mean over ICs of [ cost_i + (1 - success_i) * FAIL_COST ]
#                  = mean_cost + (1 - success_rate) * FAIL_COST
# Each IC is charged its integrated quadratic cost, plus the do-nothing cost if
# the controller failed to hold the pole upright.  `success_rate` alone saturates
# at 1.0 for nearly every competent controller and then carries no signal, which
# is why it is no longer the headline; `mean_cost` alone would prefer a
# controller that gives up cheaply over one that commits to the catch.  There
# are no tie-breakers: `time_to_upright` is not a separate criterion because the
# integrated cost already charges for a slow swing-up.
VALIDATION_METRIC = "cartpole_score"   # minimize (subject to feasibility).


# ---------------------------------------------------------------------------
# Model + state helpers.
# ---------------------------------------------------------------------------

def build_model() -> mujoco.MjModel:
    """Compile the frozen standalone cart-pole MuJoCo model."""
    model = mujoco.MjModel.from_xml_path(str(CARTPOLE_XML))
    assert model.opt.timestep == SIM_TIMESTEP, (
        f"model timestep {model.opt.timestep} != SIM_TIMESTEP {SIM_TIMESTEP}"
    )
    return model


# Full-physics state layout for this model is [time, qpos(nq), qvel(nv)]
# (na = 0, no plugins). These offsets index into that vector.
def state_indices(model: mujoco.MjModel) -> dict[str, int]:
    return {
        "cart_pos": 1 + 0,
        "pole_angle": 1 + 1,
        "cart_vel": 1 + model.nq + 0,
        "pole_vel": 1 + model.nq + 1,
    }


def wrap_angle(theta: np.ndarray | float) -> np.ndarray | float:
    """Wrap an angle to (-pi, pi]; upright = 0, so this is the error from upright."""
    return (theta + np.pi) % (2.0 * np.pi) - np.pi


def build_ics(seed: int, n: int) -> np.ndarray:
    """Deterministic (n, 4) array of initial [cart_pos, pole_angle, cart_vel, pole_vel].

    Pole starts near straight down; cart near centre; velocities zero.
    """
    rng = np.random.default_rng(seed)
    cart_pos = rng.uniform(-IC_CART_PERTURB, IC_CART_PERTURB, size=n)
    angle = IC_ANGLE_DOWN + rng.uniform(-IC_ANGLE_PERTURB, IC_ANGLE_PERTURB, size=n)
    zeros = np.zeros(n)
    return np.stack([cart_pos, angle, zeros, zeros], axis=1)

def score_controller(
    build_controller,
    ics: np.ndarray,
    mppi_base_seed: int = MPPI_BASE_SEED,
) -> dict[str, float]:
    """Deterministic closed-loop scorer (the ground-truth composite metric).

    For each initial condition the controller is reset (its nominal plan cleared
    and its sampler reseeded deterministically), and driven closed-loop for
    EPISODE_LENGTH_S. Per step we time the `controller.plan(state)` call, then
    hold the returned control for DECIMATION sim steps.

    Returns a dict:
      * ``cartpole_score``      - the SELECTION metric (HEADLINE, minimize):
                                   ``mean_cost + (1 - success_rate) * FAIL_COST``
      * ``success_rate``        - fraction of ICs upright AND cart-bounded for the
                                   whole final settle window   (report, maximize)
      * ``mean_time_to_upright``- mean seconds until the pole settles upright for
                                   good (censored at EPISODE_LENGTH_S)  (minimize)
      * ``mean_cost``           - mean integrated FROZEN quadratic cost  (minimize)
      * ``mean_plan_time_ms``   - mean per-step wall-clock planning time
      * ``control_period_ms``   - the real-time budget
      * ``feasible``            - mean_plan_time_ms <= control_period_ms
    """
    model = build_model()
    data = mujoco.MjData(model)
    nstate = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

    controller = build_controller()

    successes = []
    times_to_upright = []
    costs = []
    plan_times = []  # per-step, pooled across all ICs.

    dt = CONTROL_PERIOD
    q = EVAL_Q

    for i, ic in enumerate(ics):
        controller.reset(seed=mppi_base_seed + i)

        # Reset the plant to this initial condition.
        mujoco.mj_resetData(model, data)
        data.qpos[0] = ic[0]
        data.qpos[1] = ic[1]
        data.qvel[0] = ic[2]
        data.qvel[1] = ic[3]
        data.ctrl[:] = 0.0
        mujoco.mj_forward(model, data)

        angles = np.empty(NUM_CONTROL_STEPS)
        carts = np.empty(NUM_CONTROL_STEPS)
        ctrls = np.empty(NUM_CONTROL_STEPS)

        state = np.empty(nstate)
        for t in range(NUM_CONTROL_STEPS):
            mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)

            t0 = time.perf_counter()
            u = float(controller.plan(state))
            plan_times.append(time.perf_counter() - t0)

            data.ctrl[0] = u
            for _ in range(DECIMATION):
                mujoco.mj_step(model, data)

            angles[t] = wrap_angle(data.qpos[1])
            carts[t] = data.qpos[0]
            ctrls[t] = u

        # --- Metrics for this IC (all read straight off the plant state). ---
        settle = slice(NUM_CONTROL_STEPS - NUM_SETTLE_STEPS, NUM_CONTROL_STEPS)
        upright = np.abs(angles[settle]) <= ANGLE_SUCCESS
        centred = np.abs(carts[settle]) <= CART_SUCCESS_BOUND
        successes.append(bool(np.all(upright & centred)))

        # Time until the pole settles upright for good: start of the final
        # contiguous in-threshold streak that reaches the episode end.
        out = np.abs(angles) > ANGLE_SUCCESS
        last_out = np.max(np.where(out)[0]) if out.any() else -1
        t_settle_step = last_out + 1  # 0..NUM_CONTROL_STEPS
        times_to_upright.append(min(t_settle_step * dt, EPISODE_LENGTH_S))

        cost = dt * float(
            np.sum(q["q_angle"] * angles**2
                   + q["q_cart"] * carts**2
                   + q["q_ctrl"] * ctrls**2)
        )
        costs.append(cost)

    controller.close()

    mean_plan_time_ms = float(np.mean(plan_times) * 1e3)
    # Per-IC, which is the definition: each IC costs its integrated quadratic
    # cost, plus the do-nothing charge if it was not held upright.  Equal to
    # mean_cost + (1 - success_rate) * FAIL_COST, computed this way so the code
    # reads like the definition.
    cartpole_score = float(np.mean([c + (0.0 if ok else FAIL_COST)
                                    for c, ok in zip(costs, successes)]))
    return {
        "cartpole_score": cartpole_score,
        "success_rate": float(np.mean(successes)),
        "mean_time_to_upright": float(np.mean(times_to_upright)),
        "mean_cost": float(np.mean(costs)),
        "mean_plan_time_ms": mean_plan_time_ms,
        "control_period_ms": float(CONTROL_PERIOD_MS),
        "feasible": bool(mean_plan_time_ms <= CONTROL_PERIOD_MS),
    }


# ---------------------------------------------------------------------------
# Visualization (inspection only — never part of the metric).
# ---------------------------------------------------------------------------

def rollout_with_viewer(
    build_controller,
    ics: np.ndarray,
    seed: int = MPPI_BASE_SEED,
) -> None:
    """Run the controller closed-loop in a live MuJoCo viewer, paced to real time.

    Mirrors `score_controller`'s stepping exactly (same DECIMATION and same per-IC
    seed `seed + i`), so what you watch is what gets scored. Purely for visual
    inspection — it does not compute or affect the metric. Requires a display.

    Args:
        build_controller: factory returning a fresh controller (e.g. model.build_controller).
        ics:  the initial-condition array to visualize (all, in order).
        seed: base sampler seed; IC ``i`` uses ``seed + i`` (as in the scorer).
    """
    import mujoco.viewer

    model = build_model()
    data = mujoco.MjData(model)
    nstate = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

    controller = build_controller()
    dt_target = CONTROL_PERIOD

    try:
        with mujoco.viewer.launch_passive(model, data) as v:
            for i in range(len(ics)):
                if not v.is_running():
                    break
                ic = ics[i]
                controller.reset(seed=seed + i)
                mujoco.mj_resetData(model, data)
                data.qpos[0], data.qpos[1] = ic[0], ic[1]
                data.qvel[0], data.qvel[1] = ic[2], ic[3]
                data.ctrl[:] = 0.0
                mujoco.mj_forward(model, data)
                v.sync()

                angles = np.empty(NUM_CONTROL_STEPS)
                carts = np.empty(NUM_CONTROL_STEPS)
                state = np.empty(nstate)
                steps = 0
                for t in range(NUM_CONTROL_STEPS):
                    if not v.is_running():
                        break
                    step_start = time.perf_counter()
                    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
                    data.ctrl[0] = float(controller.plan(state))
                    for _ in range(DECIMATION):
                        mujoco.mj_step(model, data)
                    angles[t] = wrap_angle(data.qpos[1])
                    carts[t] = data.qpos[0]
                    steps = t + 1
                    v.sync()
                    remaining = dt_target - (time.perf_counter() - step_start)
                    if remaining > 0:
                        time.sleep(remaining)

                if steps >= NUM_SETTLE_STEPS:
                    settle = slice(steps - NUM_SETTLE_STEPS, steps)
                    ok = np.all(
                        (np.abs(angles[settle]) <= ANGLE_SUCCESS)
                        & (np.abs(carts[settle]) <= CART_SUCCESS_BOUND)
                    )
                    print(f"[viewer] IC {i:2d}: success={bool(ok)}  "
                          f"final|angle|={abs(angles[steps - 1]):.3f} rad  "
                          f"final|cart|={abs(carts[steps - 1]):.3f} m", flush=True)
    finally:
        controller.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare / validate the cartpole benchmark.")
    parser.add_argument("--viewer", action="store_true",
                        help="Watch the controller run closed-loop in a live viewer.")
    args = parser.parse_args()

    if args.viewer:
        import model  # lazy: only needed to drive the viewer.

        ics = build_ics(IC_SEED, N_VAL_ICS)
        rollout_with_viewer(model.build_controller, ics, MPPI_BASE_SEED)
        return

    model = build_model()
    data = mujoco.MjData(model)
    idx = state_indices(model)
    nstate = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
    print(f"[prepare] model compiled: nq={model.nq} nv={model.nv} nu={model.nu} nstate={nstate}")
    print(f"[prepare] control: {1.0 / CONTROL_PERIOD:.0f} Hz, budget={CONTROL_PERIOD_MS:.1f} ms, "
          f"steps/episode={NUM_CONTROL_STEPS}, settle steps={NUM_SETTLE_STEPS}")
    print(f"[prepare] state indices: {idx}")

    ics = build_ics(IC_SEED, N_VAL_ICS)
    print(f"[prepare] built {len(ics)} validation ICs; "
          f"angle0[0]={ics[0, 1]:.3f} rad (down=pi), cart0[0]={ics[0, 0]:.3f} m")

    # Zero-control sanity rollout from the first IC (the pole should NOT swing up).
    data.qpos[0], data.qpos[1] = ics[0, 0], ics[0, 1]
    mujoco.mj_forward(model, data)
    q = EVAL_Q
    cost = 0.0
    for _ in range(NUM_CONTROL_STEPS):
        data.ctrl[0] = 0.0
        for _ in range(DECIMATION):
            mujoco.mj_step(model, data)
        theta = wrap_angle(data.qpos[1])
        cost += CONTROL_PERIOD * (q["q_angle"] * theta**2 + q["q_cart"] * data.qpos[0] ** 2)
    # FAIL_COST is frozen, so verify the plant still produces the value it was
    # measured from.  A silent change here would rescale the selection metric.
    if abs(cost - FAIL_COST) > 0.5:
        raise SystemExit(
            f"[prepare] FATAL: zero-control cost {cost:.2f} no longer matches the "
            f"frozen FAIL_COST {FAIL_COST}. The plant or EVAL_Q changed; "
            f"cartpole_score is not comparable with anything recorded before.")
    print(f"[prepare] zero-control final |angle|={abs(wrap_angle(data.qpos[1])):.3f} rad, "
          f"integrated cost={cost:.2f}  OK")


if __name__ == "__main__":
    main()
