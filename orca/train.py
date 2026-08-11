from __future__ import annotations

import argparse
import json

import prepare
from model import build_controller

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

# ---------------------------------------------------------------------------
# Tunable hyperparameters
# ---------------------------------------------------------------------------

config_pars = {
    # PPO algorithm.
    "learning_rate": 1e-3,
    "schedule": "adaptive",          # "adaptive" | "fixed"
    # Short credit horizon: tracking is near-myopic (an action affects the error
    # for ~10 control steps), while the pose order is a fresh random permutation
    # the policy cannot see. Discounting 100 steps ahead therefore buys mostly
    # unpredictable future reward, i.e. advantage variance.
    "gamma": 0.95,
    "lam": 0.95,
    # Reach is solved by the L1 term and the large KL step, so the entropy
    # bonus now buys exploration the policy no longer needs. It was holding
    # the action std near 0.5 rad, far above the ~0.13 rad residual error
    # being chased, which leaves the track_pos kernel (std 0.15) saturated.
    "entropy_coef": 0.0005,
    # The adaptive schedule servos the learning rate to this KL, so it is the
    # real cap on how far the policy can move per iteration. The runs are
    # compute-limited (the error is still falling at iteration 399), so spend
    # the frozen budget on larger steps.
    "desired_kl": 0.06,
    "clip_param": 0.2,
    "num_learning_epochs": 5,
    "num_mini_batches": 4,
    "max_grad_norm": 1.0,
    "value_loss_coef": 1.0,
    # Actor / critic network.
    "hidden_dims": (512, 256, 128),
    "activation": "elu",
    "obs_normalization": True,
    # Action distribution of model.ClampedLogStdGaussian
    "init_std": 0.5,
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


def main(seed: int | None = None) -> dict:
    print("New Run started")

    if seed is not None:
        allowed = (prepare.SEED,) + tuple(prepare.CONFIRM_SEEDS)
        if seed not in allowed:
            raise ValueError(f"seed {seed} is not in the allowed set {allowed}")
        prepare.SEED = seed
    train_seed = prepare.SEED
    print(f"train_seed      : {train_seed}")

    controller = build_controller()
    env_cfg = prepare.build_env_cfg(controller)
    agent_cfg = build_agent_cfg()

    log_dir = prepare.make_log_dir(config_pars["experiment_name"])
    checkpoint = prepare.train_once(env_cfg, agent_cfg, log_dir)

    result = prepare.score_checkpoint(
        env_cfg, agent_cfg, checkpoint, prepare.EVAL_SEED, prepare.EVAL_NUM_ENVS
    )

    # Persist a pointer so test.py can score the same checkpoint. The per-seed
    # copy lets the loop find a given seed's run regardless of which seed ran last.
    prepare.RUN_POINTER.parent.mkdir(parents=True, exist_ok=True)
    pointer = json.dumps(
        {
            "checkpoint": str(checkpoint),
            "log_dir": str(log_dir),
            "train_seed": train_seed,
            "val": result,
        },
        indent=2,
    )
    prepare.RUN_POINTER.write_text(pointer, encoding="utf-8")
    (prepare.RUN_POINTER.parent / f"last_run_s{train_seed}.json").write_text(
        pointer, encoding="utf-8"
    )

    print("")
    print("Cross-validation summary (frozen eval set)")
    print(f"train_seed      : {train_seed}")
    print(f"val_track_score : {result['track_score']:.6f}")   # <- selection metric (minimize)
    print(f"val_track_rmse  : {result['track_rmse']:.6f}")
    print(f"val_hold_rmse   : {result['hold_rmse']:.6f}")
    print(f"val_hold_vel_rmse: {result['hold_vel_rmse']:.6f}")
    print(f"val_settle_time : {result['settle_time']:.6f}")
    print(f"val_success     : {result['success_rate']:.6f}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="One PPO training run at one training seed."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Training seed. Must be prepare.SEED or one of prepare.CONFIRM_SEEDS. "
            "Defaults to prepare.SEED."
        ),
    )
    main(seed=parser.parse_args().seed)
