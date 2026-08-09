from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np

import prepare


def pose_qpos(model: mujoco.MjModel, scale: float) -> dict[str, np.ndarray]:
    """Map each named pose to a full qpos vector (home = qpos0), scaled."""
    out: dict[str, np.ndarray] = {}
    for name in prepare.POSE_NAMES:
        q = model.qpos0.copy()
        for jn, val in prepare.POSES[name].items():
            adr = model.joint(jn).qposadr[0]  # all hand joints are 1-DoF hinges
            q[adr] = val * scale
        out[name] = q
    return out


def minjerk(a: float) -> float:
    return 6 * a**5 - 15 * a**4 + 10 * a**3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pose-scale", type=float, default=prepare.POSE_SCALE)
    ap.add_argument("--hold", type=float, default=1.2, help="seconds held at each pose")
    ap.add_argument("--move", type=float, default=0.6, help="seconds per transition")
    ap.add_argument("--check", action="store_true", help="headless: print + exit")
    args = ap.parse_args()

    model = prepare.get_hand_spec().compile()
    data = mujoco.MjData(model)
    poses = pose_qpos(model, args.pose_scale)

    print(f"[ref] pose_scale={args.pose_scale}  poses={list(prepare.POSE_NAMES)}")
    if args.check:
        for name, q in poses.items():
            nz = {model.joint(j).name: round(float(q[model.joint(j).qposadr[0]]), 2)
                  for j in range(model.njnt)
                  if abs(q[model.joint(j).qposadr[0]]) > 1e-6}
            print(f"  {name:7s}: {nz if nz else '(home / all zero)'}")
        print("[ref] OK — pose mapping valid, no missing joints.")
        return

    fps = 60.0
    hold_frames = int(args.hold * fps)
    move_frames = int(args.move * fps)
    names = list(prepare.POSE_NAMES)

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance = 0.6
        v.cam.elevation = -20.0
        v.cam.azimuth = 90.0
        data.qpos[:] = poses[names[0]]
        mujoco.mj_forward(model, data)
        i = 0
        while v.is_running():
            cur, nxt = names[i % len(names)], names[(i + 1) % len(names)]
            q_from, q_to = poses[cur], poses[nxt]
            # hold current
            print(f"[ref] pose: {cur}")
            for _ in range(hold_frames):
                if not v.is_running():
                    break
                data.qpos[:] = q_from
                mujoco.mj_forward(model, data)
                v.sync()
                time.sleep(1.0 / fps)
            # min-jerk move to next
            for f in range(move_frames):
                if not v.is_running():
                    break
                s = minjerk((f + 1) / move_frames)
                data.qpos[:] = q_from + (q_to - q_from) * s
                mujoco.mj_forward(model, data)
                v.sync()
                time.sleep(1.0 / fps)
            i += 1


if __name__ == "__main__":
    import mujoco.viewer  # noqa: E402 (only needed for the live path)
    main()
