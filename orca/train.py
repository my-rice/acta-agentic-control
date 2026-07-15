"""MODIFIABLE single-run trainer for the Orcahand grasp-regulation benchmark.

Analogue of ASIA's `train.py`: a *single* budgeted training run (NOT a search
loop — the agent is the loop). Edit `config_pars` below to tune the PPO
algorithm, the actor/critic network, and the action distribution. Structural
changes to the controller (rewards, observations, actions, PD gains) live in
`model.py`.

The compute budget (num_envs / num_steps_per_env / max_iterations) and the
evaluation protocol are FROZEN in `prepare.py` and are enforced regardless of
what is set here, so runs remain comparable and bounded.

Run:
    uv run python train.py            # trains, then scores on the frozen eval set
Selection metric printed: `val_pose_error` (MINIMIZE).
"""

from __future__ import annotations

import json

import prepare
from model import build_controller

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

# ---------------------------------------------------------------------------
# Tunable hyperparameters (the experimentation surface for train.py).
# ---------------------------------------------------------------------------

config_pars = {
    # PPO algorithm.
    "learning_rate": 1e-3,
    "schedule": "adaptive",          # "adaptive" | "fixed"
    "gamma": 0.99,
    "lam": 0.95,
    "entropy_coef": 0.0,
    "desired_kl": 0.01,
    "clip_param": 0.2,
    "num_learning_epochs": 5,
    "num_mini_batches": 4,
    "max_grad_norm": 1.0,
    "value_loss_coef": 1.0,
    # Actor / critic network.
    "hidden_dims": (512, 256, 128),
    "activation": "elu",
    "obs_normalization": True,
    # Action distribution (log-std clamped; see model.ClampedLogStdGaussian).
    "init_std": 1.0,
    "log_std_min": -4.0,
    "log_std_max": 1.0,
    # Grouping name for logs/checkpoints.
    "experiment_name": "orcahand_tracking",
}


def build_agent_cfg() -> RslRlOnPolicyRunnerCfg:
    actor = RslRlModelCfg(
        hidden_dims=tuple(config_pars["hidden_dims"]),
        activation=config_pars["activation"],
        obs_normalization=config_pars["obs_normalization"],
        distribution_cfg={
            "class_name": "model:ClampedLogStdGaussian",
            "init_std": config_pars["init_std"],
            "std_type": "log",
            "log_std_min": config_pars["log_std_min"],
            "log_std_max": config_pars["log_std_max"],
        },
    )
    critic = RslRlModelCfg(
        hidden_dims=tuple(config_pars["hidden_dims"]),
        activation=config_pars["activation"],
        obs_normalization=config_pars["obs_normalization"],
    )
    algorithm = RslRlPpoAlgorithmCfg(
        learning_rate=config_pars["learning_rate"],
        schedule=config_pars["schedule"],
        gamma=config_pars["gamma"],
        lam=config_pars["lam"],
        entropy_coef=config_pars["entropy_coef"],
        desired_kl=config_pars["desired_kl"],
        clip_param=config_pars["clip_param"],
        num_learning_epochs=config_pars["num_learning_epochs"],
        num_mini_batches=config_pars["num_mini_batches"],
        max_grad_norm=config_pars["max_grad_norm"],
        value_loss_coef=config_pars["value_loss_coef"],
    )
    # num_steps_per_env / max_iterations / seed are overwritten by the frozen
    # budget in prepare.train_once, but we set them so the cfg is self-consistent.
    return RslRlOnPolicyRunnerCfg(
        actor=actor,
        critic=critic,
        algorithm=algorithm,
        experiment_name=config_pars["experiment_name"],
        num_steps_per_env=prepare.NUM_STEPS_PER_ENV,
        max_iterations=prepare.MAX_ITERATIONS,
        seed=prepare.SEED,
        logger="tensorboard",
        upload_model=False,
    )


def main() -> dict:
    print("New Run started")

    controller = build_controller()
    env_cfg = prepare.build_env_cfg(controller)
    agent_cfg = build_agent_cfg()

    log_dir = prepare.make_log_dir(config_pars["experiment_name"])
    checkpoint = prepare.train_once(env_cfg, agent_cfg, log_dir)

    result = prepare.score_checkpoint(
        env_cfg, agent_cfg, checkpoint, prepare.EVAL_SEED, prepare.EVAL_NUM_ENVS
    )

    # Persist a pointer so test.py can score the same checkpoint.
    prepare.RUN_POINTER.parent.mkdir(parents=True, exist_ok=True)
    prepare.RUN_POINTER.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "log_dir": str(log_dir),
                "val": result,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("")
    print("Cross-validation summary (frozen eval set)")
    print(f"val_track_rmse : {result['track_rmse']:.6f}")   # <- selection metric (minimize)
    print(f"val_hold_rmse  : {result['hold_rmse']:.6f}")
    print(f"val_settle_time: {result['settle_time']:.6f}")
    print(f"val_success    : {result['success_rate']:.6f}")
    return result


if __name__ == "__main__":
    main()
