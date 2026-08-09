from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import prepare
from model import build_controller
from train import build_agent_cfg


def build_env_and_policy(num_envs: int, checkpoint: str | None, device: str,
                         render_mode: str | None = None):
    if checkpoint is None:
        if not prepare.RUN_POINTER.exists():
            raise FileNotFoundError(
                f"No run pointer at {prepare.RUN_POINTER}. Run `train.py` first."
            )
        checkpoint = json.loads(prepare.RUN_POINTER.read_text())["checkpoint"]
    print(f"[view] checkpoint: {checkpoint}")

    env_cfg = prepare.build_env_cfg(build_controller())
    agent_cfg = build_agent_cfg()

    env_cfg.seed = prepare.EVAL_SEED          # same seeded poses as the eval.
    env_cfg.scene.num_envs = num_envs
    env_cfg.observations["actor"].enable_corruption = False  # clean, like eval.

    # Pin a stable camera on the hand's root body.
    vc = env_cfg.viewer
    vc.origin_type = type(vc).OriginType.WORLD
    vc.entity_name = None
    vc.body_name = None
    vc.distance = 0.6
    vc.lookat = (-0.015, 0.115, -0.02)   # centre of the hand + tower bounding box.
    vc.elevation = -5.0
    vc.azimuth = 270.0
    vc.width, vc.height = 1280, 720

    env = prepare.ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
    env = prepare.RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = prepare.ManipulationOnPolicyRunner(env, asdict(agent_cfg), None, device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    return env, policy


def pin_pose_order(env, order: tuple[str, ...]) -> None:
    """Replay a FIXED pose order instead of the per-episode random permutation.

    Viewing only. `prepare.JointTrackingCommand._resample_command` draws a fresh
    permutation on every episode reset; this overrides that method on the live
    instance, so `prepare.py` (and therefore training / eval / scoring, which all
    keep the random order) is untouched.
    """
    import torch

    unknown = [n for n in order if n not in prepare.POSE_NAMES]
    if unknown:
        raise ValueError(f"Unknown pose(s) {unknown}; choose from {prepare.POSE_NAMES}")
    if len(order) != prepare.N_WAYPOINTS:
        raise ValueError(f"Need exactly {prepare.N_WAYPOINTS} poses, got {len(order)}")

    term = env.unwrapped.command_manager.get_term("joint_ref")
    idx = torch.tensor([prepare.POSE_NAMES.index(n) for n in order], device=term.device)

    def _fixed(env_ids) -> None:
        term.waypoints[env_ids] = term.poses[idx].unsqueeze(0).expand(len(env_ids), -1, -1)
        term.time_steps[env_ids] = 0
        term._compute_ref()

    term._resample_command = _fixed
    print(f"[view] pose order pinned: {' -> '.join(order)}")


def render_video(out_path: str, checkpoint: str | None, device: str, episodes: int,
                 pose_order: tuple[str, ...] | None = None) -> None:
    """Roll out the policy headless and write an mp4 of env 0."""
    from pathlib import Path

    import mediapy as media

    env, policy = build_env_and_policy(
        num_envs=1, checkpoint=checkpoint, device=device, render_mode="rgb_array"
    )
    if pose_order:
        pin_pose_order(env, pose_order)
    frames = []
    obs, _ = env.reset()
    for _ in range(episodes * prepare.TRAJ_STEPS):
        obs, _, _, _ = env.step(policy(obs))
        frame = env.unwrapped.render()
        if frame is not None:
            frames.append(frame)
    env.close()

    fps = round(1.0 / prepare.STEP_DT)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    media.write_video(out_path, frames, fps=fps)
    print(f"[view] wrote {len(frames)} frames -> {out_path} ({fps} fps)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-envs", type=int, default=1, help="hands shown in the scene")
    ap.add_argument("--checkpoint", default=None, help="override checkpoint path")
    ap.add_argument("--device", default=prepare.DEVICE, help="torch device")
    ap.add_argument("--viewer", choices=["auto", "native", "viser"], default="auto")
    ap.add_argument("--check", action="store_true",
                    help="headless wiring test: build + step a few times, no window")
    ap.add_argument("--render", metavar="OUT.mp4", default=None,
                    help="headless: render an mp4 of the policy instead of a live viewer")
    ap.add_argument("--episodes", type=int, default=2, help="episodes to render (--render)")
    ap.add_argument("--pose-order", nargs="+", metavar="POSE", default=None,
                    help=f"replay a fixed pose order instead of the random permutation; "
                         f"all of {' '.join(prepare.POSE_NAMES)} exactly once (viewing only)")
    args = ap.parse_args()
    pose_order = tuple(args.pose_order) if args.pose_order else None

    if args.render:
        render_video(args.render, args.checkpoint, args.device, args.episodes, pose_order)
        return

    env, policy = build_env_and_policy(args.num_envs, args.checkpoint, args.device)
    if pose_order:
        pin_pose_order(env, pose_order)

    if args.check:
        obs, _ = env.reset()
        for i in range(5):
            obs, _, _, _ = env.step(policy(obs))
        print(f"[view] OK — stepped 5 times, obs shape {tuple(obs.shape)}, "
              f"num_envs {env.unwrapped.num_envs}. Wiring is good.")
        env.close()
        return

    backend = args.viewer
    if backend == "auto":
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        backend = "native" if has_display else "viser"
    print(f"[view] launching {backend} viewer (num_envs={args.num_envs})")

    from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

    if backend == "native":
        NativeMujocoViewer(env, policy).run()
    else:
        ViserPlayViewer(env, policy, checkpoint_manager=None).run()
    env.close()


if __name__ == "__main__":
    main()
