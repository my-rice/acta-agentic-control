"""Sweep the action-rate (smoothness) penalty: for each (weight, seed) train a
budgeted PPO run, score it on the FROZEN eval, and measure the chatter of the
deterministic policy. Prints reorient_score AND smoothness metrics side by side
so we can see the task/smoothness trade-off directly.

Usage:
  ./.venv/bin/python tune_smoothness.py --weights -0.001 -0.02 -0.05 --seed 3742
  ./.venv/bin/python tune_smoothness.py --weights -0.02 --seeds 3742 101 202   # variance guard
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import torch

import prepare
import train
from model import build_controller
from train import build_agent_cfg


@torch.inference_mode()
def measure_chatter(env_cfg, agent_cfg, ckpt, seed, num_envs=256) -> dict:
    env_cfg = prepare.copy.deepcopy(env_cfg)
    env_cfg.seed = seed
    env_cfg.scene.num_envs = num_envs
    env_cfg.observations["actor"].enable_corruption = False
    env = prepare.ManagerBasedRlEnv(cfg=env_cfg, device=prepare.DEVICE, render_mode=None)
    env = prepare.RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = prepare.ManipulationOnPolicyRunner(env, asdict(agent_cfg), None, prepare.DEVICE)
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=prepare.DEVICE)
    policy = runner.get_inference_policy(device=prepare.DEVICE)

    acts = []
    obs, _ = env.reset()
    for _ in range(prepare.TRAJ_STEPS):
        a = policy(obs)
        obs, _, _, _ = env.step(a)
        acts.append(a.detach().clone())
    env.close()

    A = torch.stack(acts)          # (T, N, 17)
    dA = A[1:] - A[:-1]
    sign = torch.sign(dA)
    reversal = float((sign[1:] * sign[:-1] < 0).float().mean().item())
    scale = prepare.HAND_ACTION_SCALE
    return {
        "act_abs_mean": float(A.abs().mean().item()),
        "act_abs_p95": float(A.abs().flatten().quantile(0.95).item()),
        "dact_abs_mean": float(dA.abs().mean().item()),
        "slew_rad_s": float(dA.abs().mean().item() * scale / prepare.STEP_DT),
        "reversal_rate": reversal,
    }


def run_one(weight: float, seed: int) -> dict:
    controller = build_controller()
    controller["rewards"]["action_rate"].weight = weight
    env_cfg = prepare.build_env_cfg(controller)
    agent_cfg = build_agent_cfg()

    prepare.SEED = seed  # train_once reads module-level SEED.
    log_dir = prepare.make_log_dir(f"smooth_ar{weight}_s{seed}")
    ckpt = prepare.train_once(env_cfg, agent_cfg, log_dir)

    val = prepare.score_checkpoint(env_cfg, agent_cfg, ckpt, prepare.EVAL_SEED, prepare.EVAL_NUM_ENVS)
    chat = measure_chatter(env_cfg, agent_cfg, ckpt, prepare.EVAL_SEED)
    return {"weight": weight, "seed": seed, "checkpoint": ckpt, **val, **chat}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=float, nargs="+", default=[-0.02, -0.05])
    ap.add_argument("--seeds", type=int, nargs="+", default=[3742])
    ap.add_argument("--out", default="smoothness_sweep.json")
    args = ap.parse_args()

    results = []
    for w in args.weights:
        for s in args.seeds:
            print(f"\n########## action_rate weight={w}  seed={s} ##########", flush=True)
            r = run_one(w, s)
            results.append(r)
            with open(args.out, "w") as f:
                json.dump(results, f, indent=2)
            print(f"[done] w={w} s={s} reorient_score={r['reorient_score']:.4f} "
                  f"reversal={r['reversal_rate']:.3f} slew={r['slew_rad_s']:.2f}", flush=True)

    print("\n\n================ SUMMARY ================", flush=True)
    hdr = f"{'weight':>8} {'seed':>5} | {'score':>7} {'rmse':>6} {'drop':>6} {'succ':>6} {'hold':>6} | {'reversal':>8} {'|a|p95':>7} {'slew':>6}"
    print(hdr); print("-" * len(hdr))
    for r in results:
        print(f"{r['weight']:>8} {r['seed']:>5} | {r['reorient_score']:>7.4f} {r['orient_rmse']:>6.3f} "
              f"{r['drop_rate']:>6.3f} {r['success_rate']:>6.3f} {r['hold_err']:>6.3f} | "
              f"{r['reversal_rate']:>8.3f} {r['act_abs_p95']:>7.3f} {r['slew_rad_s']:>6.2f}", flush=True)


if __name__ == "__main__":
    main()
