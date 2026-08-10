"""Visualize the cart-pole MPPI controller: live viewer or headless mp4.

The rollout mirrors `prepare.score_controller` exactly (same DECIMATION, same
per-IC sampler seed `MPPI_BASE_SEED + i`), so what you watch is what gets scored.
This script is a viewing utility only: it never computes or affects the metric.

Run:
    # Headless mp4 of the current controller on the first validation ICs
    # (this is the per-iteration video the PROGRAM.md loop records):
    MUJOCO_GL=egl uv run python view_policy.py --render videos/iter_00_baseline.mp4

    # Same, on the held-out test ICs:
    MUJOCO_GL=egl uv run python view_policy.py --render out.mp4 --ics test

    # Live viewer (needs a display):
    uv run python view_policy.py --viewer
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np

import prepare
from model import build_controller

RENDER_WIDTH = 1280
RENDER_HEIGHT = 720

# Framing for the offline video: a front view wide enough to hold the whole rail
# (+/-1.8 m) with the pole fully upright (cart at z = 1 m, pole 1 m long).
CAM_LOOKAT = (0.0, 0.0, 1.25)
CAM_DISTANCE = 3.6
CAM_AZIMUTH = 90.0
CAM_ELEVATION = -6.0


def make_camera() -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = CAM_LOOKAT
    cam.distance = CAM_DISTANCE
    cam.azimuth = CAM_AZIMUTH
    cam.elevation = CAM_ELEVATION
    return cam


def build_ics(which: str) -> np.ndarray:
    """Validation ICs (the scored ones) or the held-out test ICs."""
    if which == "val":
        return prepare.build_ics(prepare.IC_SEED, prepare.N_VAL_ICS)
    if which == "test":
        return prepare.build_ics(prepare.TEST_IC_SEED, prepare.N_TEST_ICS)
    raise ValueError(f"unknown IC set {which!r}; choose 'val' or 'test'")


def render_video(out_path: str, ics: np.ndarray, num_ics: int, seed: int) -> None:
    """Roll out the controller headless and stream an mp4 of the first `num_ics` ICs."""
    import mediapy as media

    model = prepare.build_model()
    # Offscreen framebuffer size (visual only — the asset XML stays untouched and
    # the dynamics are unaffected).
    model.vis.global_.offwidth = RENDER_WIDTH
    model.vis.global_.offheight = RENDER_HEIGHT

    data = mujoco.MjData(model)
    nstate = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)

    controller = build_controller()
    camera = make_camera()
    fps = round(1.0 / prepare.CONTROL_PERIOD)
    ics = ics[:num_ics]

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    n_frames = 0
    try:
        with mujoco.Renderer(model, height=RENDER_HEIGHT, width=RENDER_WIDTH) as renderer, \
             media.VideoWriter(out_path, shape=(RENDER_HEIGHT, RENDER_WIDTH), fps=fps) as writer:
            for i, ic in enumerate(ics):
                controller.reset(seed=seed + i)
                mujoco.mj_resetData(model, data)
                data.qpos[0], data.qpos[1] = ic[0], ic[1]
                data.qvel[0], data.qvel[1] = ic[2], ic[3]
                data.ctrl[:] = 0.0
                mujoco.mj_forward(model, data)

                angles = np.empty(prepare.NUM_CONTROL_STEPS)
                carts = np.empty(prepare.NUM_CONTROL_STEPS)
                state = np.empty(nstate)
                for t in range(prepare.NUM_CONTROL_STEPS):
                    mujoco.mj_getState(model, data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
                    data.ctrl[0] = float(controller.plan(state))
                    for _ in range(prepare.DECIMATION):
                        mujoco.mj_step(model, data)
                    angles[t] = prepare.wrap_angle(data.qpos[1])
                    carts[t] = data.qpos[0]

                    renderer.update_scene(data, camera=camera)
                    writer.add_image(renderer.render())
                    n_frames += 1

                settle = slice(prepare.NUM_CONTROL_STEPS - prepare.NUM_SETTLE_STEPS,
                               prepare.NUM_CONTROL_STEPS)
                ok = np.all((np.abs(angles[settle]) <= prepare.ANGLE_SUCCESS)
                            & (np.abs(carts[settle]) <= prepare.CART_SUCCESS_BOUND))
                print(f"[view] IC {i:2d}: success={bool(ok)}  "
                      f"final|angle|={abs(angles[-1]):.3f} rad  "
                      f"final|cart|={abs(carts[-1]):.3f} m", flush=True)
    finally:
        controller.close()

    print(f"[view] wrote {n_frames} frames -> {out_path} ({fps} fps)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Viewer / offline video of the cart-pole controller.")
    ap.add_argument("--render", metavar="OUT.mp4", default=None,
                    help="headless: render an mp4 of the controller instead of a live viewer")
    ap.add_argument("--viewer", action="store_true",
                    help="live MuJoCo viewer paced to real time (needs a display)")
    ap.add_argument("--ics", choices=["val", "test"], default="val",
                    help="which initial-condition batch to roll out (default: the scored one)")
    ap.add_argument("--num-ics", type=int, default=3,
                    help="how many initial conditions to record with --render (default: 3)")
    args = ap.parse_args()

    ics = build_ics(args.ics)

    if args.render:
        render_video(args.render, ics, args.num_ics, prepare.MPPI_BASE_SEED)
        return

    if args.viewer:
        prepare.rollout_with_viewer(build_controller, ics, prepare.MPPI_BASE_SEED)
        return

    ap.error("choose one of --render OUT.mp4 or --viewer")


if __name__ == "__main__":
    main()
