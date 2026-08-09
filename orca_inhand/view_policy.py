"""Visualize a trained in-hand reorientation policy.

Two modes:

  * Interactive viewer (needs a display):
        uv run python view_policy.py
  * Headless offline video (works on a server; used by the HITL loop to show
    the current best policy):
        uv run python view_policy.py --render best_model/policy.mp4

By default the checkpoint is the most recent run's (from checkpoints/last_run.json);
pass --checkpoint to override (e.g. best_model/model.pt).
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import prepare
from model import build_controller
from train import build_agent_cfg


def _resolve_checkpoint(checkpoint: str | None) -> str:
    if checkpoint is None:
        if not prepare.RUN_POINTER.exists():
            raise FileNotFoundError(
                f"No run pointer at {prepare.RUN_POINTER}. Run `train.py` first."
            )
        checkpoint = json.loads(prepare.RUN_POINTER.read_text())["checkpoint"]
    return checkpoint


def _frame_camera(env_cfg) -> None:
    """Frame the palm-up hand + cube for viewing / rendering."""
    vc = env_cfg.viewer
    vc.origin_type = type(vc).OriginType.ASSET_ROOT
    vc.entity_name = "robot"
    vc.body_name = None
    vc.distance = 0.36
    vc.lookat = (0.0, 0.16, 0.0)
    vc.elevation = -35.0   # 3/4 top view: the cube's top face (its yaw) is visible.
    vc.azimuth = 90.0


def make_native_viewer(env, policy):
    """NativeMujocoViewer with the world coordinate-frame triad turned off."""
    import mujoco
    from mjlab.viewer import NativeMujocoViewer

    class _NoFrameViewer(NativeMujocoViewer):
        def _setup_camera(self) -> None:
            super()._setup_camera()
            assert self.viewer is not None
            self.viewer.opt.frame = mujoco.mjtFrame.mjFRAME_NONE.value

    return _NoFrameViewer(env, policy)


def build_env_and_policy(num_envs: int, checkpoint: str | None, device: str,
                         render_mode: str | None = None):
    checkpoint = _resolve_checkpoint(checkpoint)
    print(f"[view] checkpoint: {checkpoint}")

    env_cfg = prepare.build_env_cfg(build_controller())
    agent_cfg = build_agent_cfg()

    env_cfg.seed = prepare.EVAL_SEED          # same seeded goals as the eval.
    env_cfg.scene.num_envs = num_envs
    env_cfg.observations["actor"].enable_corruption = False  # clean, like eval.
    env_cfg.commands["reorient"].debug_vis = True  # show current/target arrows.
    _frame_camera(env_cfg)

    env = prepare.ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
    env = prepare.RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = prepare.ManipulationOnPolicyRunner(env, asdict(agent_cfg), None, device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    return env, policy


def render_video(out_path: str, checkpoint: str | None, device: str, episodes: int) -> None:
    """Roll out the policy headless and write an mp4 of env 0."""
    import mediapy as media

    env, policy = build_env_and_policy(
        num_envs=1, checkpoint=checkpoint, device=device, render_mode="rgb_array"
    )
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
    print(f"[view] wrote {len(frames)} frames -> {out_path} ({fps} fps)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-envs", type=int, default=1, help="hands shown in the scene")
    ap.add_argument("--checkpoint", default=None, help="override checkpoint path")
    ap.add_argument("--device", default=prepare.DEVICE, help="torch device")
    ap.add_argument("--viewer", choices=["auto", "native", "viser"], default="auto")
    ap.add_argument("--render", metavar="OUT.mp4", default=None,
                    help="headless: render an mp4 of the policy instead of a live viewer")
    ap.add_argument("--episodes", type=int, default=2, help="episodes to render (--render)")
    ap.add_argument("--check", action="store_true",
                    help="headless wiring test: build + step a few times, no window")
    args = ap.parse_args()

    if args.render:
        render_video(args.render, args.checkpoint, args.device, args.episodes)
        return

    env, policy = build_env_and_policy(args.num_envs, args.checkpoint, args.device)

    if args.check:
        obs, _ = env.reset()
        for _ in range(5):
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

    if backend == "native":
        make_native_viewer(env, policy).run()
    else:
        from mjlab.viewer import ViserPlayViewer
        ViserPlayViewer(env, policy, checkpoint_manager=None).run()
    env.close()


if __name__ == "__main__":
    main()
