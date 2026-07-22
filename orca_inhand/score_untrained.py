"""Score untrained baselines (zero-action, random) on the FROZEN eval metric.

Replicates prepare.score_checkpoint's measurement loop exactly, but drives the
env with a fixed policy callable instead of a loaded checkpoint. This establishes
the metric's FLOOR: if a do-nothing policy already scores like the trained one,
the metric is not discriminative (the grasp passively solves the task).
"""
from __future__ import annotations

import argparse

import torch

import prepare
from model import build_controller


def score_policy(policy_kind: str, seed: int, num_envs: int, scale: float) -> dict:
    env_cfg = prepare.build_env_cfg(build_controller())
    env_cfg.seed = seed
    env_cfg.scene.num_envs = num_envs
    env_cfg.observations["actor"].enable_corruption = False

    env = prepare.ManagerBasedRlEnv(cfg=env_cfg, device=prepare.DEVICE, render_mode=None)
    env = prepare.RslRlVecEnvWrapper(env, clip_actions=None)

    action_dim = env.num_actions
    zero = torch.zeros((num_envs, action_dim), device=prepare.DEVICE)
    if policy_kind == "zero":
        policy = lambda obs: zero
    else:  # random
        policy = lambda obs: (2.0 * torch.rand((num_envs, action_dim), device=prepare.DEVICE) - 1.0) * scale

    command = env.unwrapped.command_manager.get_term("reorient")
    cube = env.unwrapped.scene["cube"]
    origins_z = env.unwrapped.scene.env_origins[:, 2]
    horizon = int(env.unwrapped.max_episode_length)

    TRAJ_STEPS = prepare.TRAJ_STEPS
    err = torch.zeros(TRAJ_STEPS, num_envs, device=prepare.DEVICE)
    dropped = torch.zeros(TRAJ_STEPS, num_envs, device=prepare.DEVICE)
    filled = torch.zeros(TRAJ_STEPS, dtype=torch.bool, device=prepare.DEVICE)

    obs, _ = env.reset()
    for _ in range(horizon):
        obs, _, _, _ = env.step(policy(obs))
        t = int(command.time_steps[0].item())
        err[t] = prepare.folded_yaw_error(cube.data.root_link_quat_w, command.target_yaw).abs()
        dropped[t] = (cube.data.root_link_pos_w[:, 2] - origins_z < prepare.DROP_HEIGHT).float()
        filled[t] = True
    env.close()

    valid = filled.nonzero().flatten()
    err = err[valid]; dropped = dropped[valid]
    scored = command.sched_scored[valid]
    hold = command.sched_hold[valid]
    goal = command.sched_goal[valid]

    orient_rmse = float(err[scored].square().mean().sqrt().item())
    hold_err = float(err[hold].square().mean().sqrt().item()) if bool(hold.any()) else float("nan")
    drop_rate = float((dropped[scored].sum(dim=0) > 0).float().mean().item())

    successes, settle_times = [], []
    thr = prepare.SUCCESS_THRESHOLD
    goal_list = goal.tolist()
    for g in range(prepare.N_GOALS):
        idx = [i for i, gg in enumerate(goal_list) if gg == g]
        if not idx:
            continue
        seg = err[idx]
        seg_drop = dropped[idx].sum(dim=0) > 0
        end_err = seg[-1]
        successes.append(float(((end_err < thr) & (~seg_drop)).float().mean().item()))
        below = seg < thr
        reached = below.any(dim=0)
        first = torch.where(reached, below.float().argmax(dim=0),
                            torch.full_like(reached, seg.shape[0], dtype=torch.long))
        settle_times.append(float((first.float() * prepare.STEP_DT).mean().item()))

    reorient_score = orient_rmse + prepare.DROP_LAMBDA * drop_rate
    return {
        "reorient_score": reorient_score, "orient_rmse": orient_rmse, "hold_err": hold_err,
        "drop_rate": drop_rate,
        "success_rate": float(sum(successes) / len(successes)) if successes else float("nan"),
        "settle_time": float(sum(settle_times) / len(settle_times)) if settle_times else float("nan"),
        # Extra diagnostics: mean error at the FIRST scored step (= how aligned the
        # cube already is right after settle, before any reorientation).
        "first_scored_err_mean": float(err[scored][0].mean().item()),
        "first_scored_err_rms": float(err[scored][0].square().mean().sqrt().item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["zero", "random"], default="zero")
    ap.add_argument("--seed", type=int, default=prepare.EVAL_SEED)
    ap.add_argument("--num-envs", type=int, default=prepare.EVAL_NUM_ENVS)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()

    r = score_policy(args.policy, args.seed, args.num_envs, args.scale)
    print(f"\n=== UNTRAINED '{args.policy}' policy (scale={args.scale}) on eval seed={args.seed}, envs={args.num_envs} ===")
    for k, v in r.items():
        print(f"  {k:22s}: {v:.6f}")


if __name__ == "__main__":
    main()
