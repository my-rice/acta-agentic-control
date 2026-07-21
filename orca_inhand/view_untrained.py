"""Visualize an UNTRAINED policy on the in-hand reorientation task.

No checkpoint required — this is a wiring / physics sanity check: does the cube
sit in the palm, do the fingers move, does the scene look right? Actions are
either all-zero (holds the grasp) or uniform random.

Two modes, same as view_policy.py:

  * Interactive viewer (needs a display):
        uv run python view_untrained.py --policy zero
        uv run python view_untrained.py --policy random
  * Headless offline video (works on a server):
        MUJOCO_GL=egl uv run python view_untrained.py --policy random --render untrained.mp4
"""

from __future__ import annotations

import argparse
import os

import torch

import prepare
from model import build_controller
from view_policy import _frame_camera, make_native_viewer


def build_env(num_envs: int, device: str, render_mode: str | None = None):
    env_cfg = prepare.build_env_cfg(build_controller())
    env_cfg.seed = prepare.EVAL_SEED
    env_cfg.scene.num_envs = num_envs
    env_cfg.observations["actor"].enable_corruption = False
    env_cfg.commands["reorient"].debug_vis = True  # show current/target arrows.
    _frame_camera(env_cfg)

    env = prepare.ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
    env = prepare.RslRlVecEnvWrapper(env, clip_actions=None)
    return env


def make_policy(kind: str, action_dim: int, num_envs: int, device: str, scale: float):
    """Return a callable obs -> action for an untrained policy."""
    zero = torch.zeros((num_envs, action_dim), device=device)
    if kind == "zero":
        return lambda obs: zero
    # random: fresh uniform actions in [-scale, scale] each step.
    return lambda obs: (2.0 * torch.rand((num_envs, action_dim), device=device) - 1.0) * scale


def render_video(out_path: str, kind: str, num_envs: int, device: str,
                 episodes: int, scale: float) -> None:
    import mediapy as media

    env = build_env(num_envs, device, render_mode="rgb_array")
    policy = make_policy(kind, env.num_actions, num_envs, device, scale)
    frames = []
    obs, _ = env.reset()
    for _ in range(episodes * prepare.TRAJ_STEPS):
        obs, _, _, _ = env.step(policy(obs))
        frame = env.unwrapped.render()
        if frame is not None:
            frames.append(frame)
    env.close()

    fps = round(1.0 / prepare.STEP_DT)
    from pathlib import Path
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    media.write_video(out_path, frames, fps=fps)
    print(f"[untrained] '{kind}' policy: wrote {len(frames)} frames -> {out_path} ({fps} fps)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", choices=["zero", "random"], default="zero")
    ap.add_argument("--num-envs", type=int, default=1, help="hands shown in the scene")
    ap.add_argument("--device", default=prepare.DEVICE, help="torch device")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="random-action amplitude (before HAND_ACTION_SCALE)")
    ap.add_argument("--viewer", choices=["auto", "native", "viser"], default="auto")
    ap.add_argument("--render", metavar="OUT.mp4", default=None,
                    help="headless: render an mp4 instead of a live viewer")
    ap.add_argument("--episodes", type=int, default=2, help="episodes to render (--render)")
    args = ap.parse_args()

    if args.render:
        render_video(args.render, args.policy, args.num_envs, args.device,
                     args.episodes, args.scale)
        return

    env = build_env(args.num_envs, args.device, render_mode=None)
    policy = make_policy(args.policy, env.num_actions, args.num_envs, args.device, args.scale)

    backend = args.viewer
    if backend == "auto":
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        backend = "native" if has_display else "viser"
    print(f"[untrained] launching {backend} viewer, '{args.policy}' policy (num_envs={args.num_envs})")

    if backend == "native":
        make_native_viewer(env, policy).run()
    else:
        from mjlab.viewer import ViserPlayViewer
        ViserPlayViewer(env, policy, checkpoint_manager=None).run()
    env.close()


if __name__ == "__main__":
    main()
