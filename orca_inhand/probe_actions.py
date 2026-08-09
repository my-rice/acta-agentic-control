"""Measure the action signal that drives best_model, to quantify the finger
vibration: magnitude, step-to-step change (chatter), and high-freq content."""
import prepare, train
from model import build_controller
from train import build_agent_cfg
from dataclasses import asdict
import torch

train.config_pars["hidden_dims"] = (512, 256, 128)
env_cfg = prepare.build_env_cfg(build_controller())
agent_cfg = build_agent_cfg()
env_cfg.seed = prepare.EVAL_SEED
N = 256
env_cfg.scene.num_envs = N
env_cfg.observations["actor"].enable_corruption = False
env = prepare.ManagerBasedRlEnv(cfg=env_cfg, device=prepare.DEVICE, render_mode=None)
env = prepare.RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = prepare.ManipulationOnPolicyRunner(env, asdict(agent_cfg), None, prepare.DEVICE)
runner.load("best_model/model.pt", load_cfg={"actor": True}, strict=True, map_location=prepare.DEVICE)
policy = runner.get_inference_policy(device=prepare.DEVICE)

acts = []
obs, _ = env.reset()
for _ in range(prepare.TRAJ_STEPS):
    a = policy(obs)                 # exactly what drives the sim (should be deterministic mean)
    obs, _, _, _ = env.step(a)
    acts.append(a.detach().clone())
env.close()

A = torch.stack(acts)               # (T, N, 17), raw policy output in [-clip, clip]
dA = A[1:] - A[:-1]                 # step-to-step change
scale = prepare.HAND_ACTION_SCALE   # offset(rad) = scale * action
print(f"\n=== action stats over {A.shape[0]} steps x {N} envs x 17 joints (ACTION_SCALE={scale}) ===")
print(f"  |action|      mean={A.abs().mean():.3f}  p95={A.abs().flatten().quantile(0.95):.3f}  max={A.abs().max():.3f}")
print(f"  applied offset(rad) mean={(A.abs().mean()*scale):.4f}  p95={(A.abs().flatten().quantile(0.95)*scale):.4f}")
print(f"  |dA| step-to-step  mean={dA.abs().mean():.3f}  p95={dA.abs().flatten().quantile(0.95):.3f}  max={dA.abs().max():.3f}")
print(f"  offset change/step(rad) mean={(dA.abs().mean()*scale):.4f}  (at 50Hz -> {(dA.abs().mean()*scale*50):.3f} rad/s)")
# sign-flip rate = chatter: fraction of steps where a joint reverses direction
sign = torch.sign(dA)
flips = (sign[1:] * sign[:-1] < 0).float().mean()
print(f"  direction-reversal rate per joint-step = {flips:.3f}  (0.5 = pure alternating chatter)")
# policy std actually in use
dist = runner.alg.actor.distribution if hasattr(runner.alg.actor,'distribution') else None
try:
    print(f"  policy action std (exp of log_std_param, clamped): {torch.exp(torch.clamp(runner.alg.actor.distribution.log_std_param, -4, 1)).mean().item():.3f}")
except Exception as e:
    print(f"  (std introspection skipped: {e})")
