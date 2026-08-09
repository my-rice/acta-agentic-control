from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import prepare
from model import build_controller
from train import build_agent_cfg


def build_env_and_policy(num_envs: int, checkpoint: str | None, device: str):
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

    # Pin a stable camera on the hand's root body. The default viewer config
    # asks for an ASSET_BODY tracking camera without a body name, which crashes
    # mjlab's native viewer at setup — so set a valid origin + a hand-scale
    # framing (the hand is ~0.2 m, the default 5 m distance is far too zoomed out).
    vc = env_cfg.viewer
    vc.origin_type = type(vc).OriginType.ASSET_ROOT
    vc.entity_name = "robot"
    vc.body_name = None
    vc.distance = 0.6
    vc.lookat = (0.0, 0.0, 0.0)
    vc.elevation = -20.0
    vc.azimuth = 90.0

    env = prepare.ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=None)
    env = prepare.RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = prepare.ManipulationOnPolicyRunner(env, asdict(agent_cfg), None, device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    return env, policy


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--num-envs", type=int, default=1, help="hands shown in the scene")
    ap.add_argument("--checkpoint", default=None, help="override checkpoint path")
    ap.add_argument("--device", default=prepare.DEVICE, help="torch device")
    ap.add_argument("--viewer", choices=["auto", "native", "viser"], default="auto")
    ap.add_argument("--check", action="store_true",
                    help="headless wiring test: build + step a few times, no window")
    args = ap.parse_args()

    env, policy = build_env_and_policy(args.num_envs, args.checkpoint, args.device)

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
