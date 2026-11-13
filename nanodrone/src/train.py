"""
Training for one fold. Loads an XML/JSON system, builds a REN controller, vmaps differentiable
MJX rollouts over a batch, and optimises with Optax under a chosen robust objective.
Saves the best-validation checkpoint as an Equinox .eqx file with a .meta.json file for metadata.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import time
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import mujoco
import numpy as np
import optax
from mujoco import mjx
from tqdm.auto import tqdm

from src.jax_models import Controller
from src.jax_rollout import RolloutConfig, rollout
from src.robust_objectives import (
    empirical_cvar_loss,
    empirical_cvar_weights,
    chunked_rollout_costs,
    extremal_value_and_grad,
    mean_loss,
    objective_is_extremal,
    softmax_loss,
    worst_case_loss,
)
from src.system_configs import (
    apply_mjx_model_options,
    SystemSpec,
    load_system_spec,
)
from src.workflow_utils import (
    actuator_ctrl_bounds,
    build_data_init,
    build_rollout_config,
    controller_input_dim_from_blocks,
    policy_ctrl_bounds,
    require_explicit_task,
    resolve_task_references,
    sample_initial_conditions,
    sample_qvel_disturbances,
)

Array = jax.Array


@dataclass(frozen=True)
class TrainConfig:
    xml_path: str = str(Path(__file__).resolve().parents[1] / "assets/mjcf/crazyflies4_medium.xml")
    system_config_path: str | None = None
    seed: int = 3
    n_train: int = 256
    n_valid: int = 256
    validation_period: int = 50
    save_path: str | None = None

    epochs: int | None = None
    learning_rate: float | None = None
    std_ini_override: float | None = None
    n_xi_override: int | None = None
    l_override: int | None = None
    batch_size: int = 128
    grad_accum_steps: int = 1

    std_ini_param: float | None = None
    use_sp: bool | None = None
    pre_stab_K: float | None = None

    objective: str = "mean"
    cvar_alpha: float = 0.10
    softmax_beta: float = 2.0

    output_amplification: float | None = None
    psi_u_inner_output_gain: float | None = None

    controller_input_clip: float = 1.0
    control_squash: bool | None = None
    control_clip: bool | None = None
    control_margin: float = 0.05
    alpha_terminal: float | None = None
    grad_clip_norm: float | None = 1.0

    resample_train_batch: bool = False
    max_wall_time_seconds: float | None = None
    resume_from_checkpoint: str | None = None
    start_epoch: int = 0
    progress_path: str | None = None
    learning_curve_path: str | None = None
    initial_elapsed_training_seconds: float = 0.0
    progress_configured_fold_time_budget_seconds: float | None = None
    early_stopping_epsilon: float | None = 1e-4
    early_stopping_patience: int = 10


def load_training_system(config: TrainConfig) -> SystemSpec:
    return load_system_spec(config.system_config_path)


def build_objective_fn(config: TrainConfig) -> Callable[[Array], Array]:
    if config.objective == "mean":
        return lambda costs: mean_loss(costs)
    if config.objective == "cvar":
        return lambda costs: empirical_cvar_loss(costs, config.cvar_alpha)
    if config.objective == "softmax":
        return lambda costs: softmax_loss(costs, config.softmax_beta)
    if config.objective == "worst_case":
        return lambda costs: worst_case_loss(costs)
    raise ValueError(f"Unknown objective '{config.objective}'.")


def build_loss_fn(
    static_controller: Controller,
    *,
    mjx_model: Any,
    data_template: Any,
    rollout_config: RolloutConfig,
    t_end: int,
    ctrl_dim: int,
    x_prediction0: Array,
    objective_fn: Callable[[Array, Array], Array],
) -> tuple[
    Callable[[dict[str, Array], tuple[Array, Array] | Array], Array],
    Callable[[Any, Array, Array], Array],
]:
    xi_dim = static_controller.psi_u.n_xi

    def single_rollout_loss(
        controller_params: Any,
        x_real0: Array,
        qvel_disturbances: Array,
    ) -> Array:
        controller = eqx.combine(controller_params, static_controller)
        data_init = build_data_init(
            data_template,
            x_real0,
            x_prediction0,
            xi_dim=xi_dim,
            ctrl_dim=ctrl_dim,
            policy_ctrl_dim=int(rollout_config.ctrl_low.shape[0]),
            dof_per_entity=rollout_config.dof_per_entity,
            qpos_dim_per_entity=rollout_config.qpos_dim_per_entity,
            qvel_dim_per_entity=rollout_config.qvel_dim_per_entity,
        )
        return rollout(
            controller,
            mjx_model,
            data_init,
            t_end,
            rollout_config,
            qvel_disturbances,
        )

    vmapped_rollout = jax.vmap(
        lambda x_real0, qvel_disturbances, controller_params: single_rollout_loss(
            controller_params, x_real0, qvel_disturbances
        ),
        in_axes=(0, 0, None),
    )

    def loss_fn(
        trainable: dict[str, Array],
        batch: tuple[Array, Array],
    ) -> Array:
        batch_x0, batch_qvel_disturbances = batch
        losses = vmapped_rollout(
            batch_x0,
            batch_qvel_disturbances,
            trainable["controller"],
        )
        return objective_fn(losses)

    return loss_fn, single_rollout_loss


def _tree_all_finite(tree) -> Array:
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.asarray(True)
    finite = jnp.asarray(True)
    for leaf in leaves:
        if leaf is not None:
            finite = finite & jnp.all(jnp.isfinite(leaf))
    return finite


def _apply_if_finite(
    trainable: Any,
    opt_state: Any,
    grads: Any,
    value: Array,
    optimizer: optax.GradientTransformation,
) -> tuple[Any, Any]:
    """Apply an optimizer update, but skip it when the value or gradients are non-finite."""
    finite = jnp.isfinite(value) & _tree_all_finite(grads)

    def apply_update(args):
        trainable_in, opt_state_in = args
        updates, opt_state_out = optimizer.update(grads, opt_state_in, trainable_in)
        return optax.apply_updates(trainable_in, updates), opt_state_out

    return jax.lax.cond(
        finite,
        apply_update,
        lambda args: args,
        (trainable, opt_state),
    )


def make_grad_step(
    loss_fn: Callable[[Any, Any], Array],
) -> Callable[[Any, Any], tuple[Array, Any]]:
    """JIT the value/gradient of ``loss_fn`` on one micro-batch without touching the optimizer.

    Returning the gradient rather than an applied update lets the caller accumulate gradients
    across several micro-batches at a fixed ``trainable`` before a single optimizer step.
    """

    @jax.jit
    def grad_step(trainable, batch):
        return jax.value_and_grad(loss_fn)(trainable, batch)

    return grad_step


def make_apply_step(
    optimizer: optax.GradientTransformation,
) -> Callable[[Any, Any, Any, Array], tuple[Any, Any]]:
    """JIT a single optimizer update, skipping non-finite gradients or values."""

    @jax.jit
    def apply_step(trainable, opt_state, grads, value):
        return _apply_if_finite(trainable, opt_state, grads, value, optimizer)

    return apply_step


def make_extremal_train_step(
    single_rollout_cost: Callable[[Any, Array, Array], Array],
    optimizer: optax.GradientTransformation,
    *,
    objective: str,
    beta: float,
    microbatch: int,
    alpha: float = 0.1,
) -> Callable[[Any, Any, Array, Array], tuple[Any, Any, Array]]:
    """One optimizer step for a full-design objective (cvar / softmax / worst_case).

    Evaluates the objective over the full design set, chunked into ``microbatch``-sized
    pieces, and applies the exact value/gradient from :func:`extremal_value_and_grad`.
    """

    @jax.jit
    def train_step(trainable, opt_state, design_x0, design_disturbances):
        value, grad_controller = extremal_value_and_grad(
            single_rollout_cost,
            trainable["controller"],
            design_x0,
            design_disturbances,
            objective=objective,
            beta=beta,
            microbatch=microbatch,
            alpha=alpha,
        )
        grads = {"controller": grad_controller}
        trainable, opt_state = _apply_if_finite(trainable, opt_state, grads, value, optimizer)
        return trainable, opt_state, value

    return train_step


def make_eval_step(loss_fn: Callable[[Any, Any], Array]) -> Callable[[Any, Any], Array]:
    @jax.jit
    def eval_step(trainable, batch):
        return loss_fn(trainable, batch)

    return eval_step


def make_cvar_eval_step(
    single_rollout_cost: Callable[[Any, Array, Array], Array],
    *,
    alpha: float,
    microbatch: int,
) -> Callable[[Any, Any], tuple[Array, Array]]:
    """One global validation CVaR and derived boundary."""
    @jax.jit
    def eval_step(trainable, batch):
        costs = chunked_rollout_costs(
            single_rollout_cost, trainable["controller"], *batch, microbatch=microbatch
        )
        weights, boundary = empirical_cvar_weights(costs, alpha)
        return jnp.sum(weights * costs), boundary

    return eval_step


def _jsonify(value: Any) -> Any:
    """Convert arrays, dataclasses, and paths into JSON-friendly values."""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if is_dataclass(value):
        return _jsonify(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    try:
        arr = jnp.asarray(value)
        return arr.tolist()
    except Exception:
        return str(value)


def save_controller_atomic(save_path: Path, controller: Any) -> None:
    temporary = Path(str(save_path) + ".tmp")
    eqx.tree_serialise_leaves(temporary, controller)
    temporary.replace(save_path)


def save_metadata(save_path: Path, metadata: dict[str, Any]) -> None:
    from src.paper_metrics import checkpoint_sha256
    metadata = {**metadata, "checkpoint_sha256": checkpoint_sha256(save_path)}
    meta_path = Path(str(save_path) + ".meta.json")
    temporary = Path(str(meta_path) + ".tmp")
    from campaign.utils.artifacts import task_relative_text
    with open(temporary, "w", encoding="utf-8") as f:
        f.write(task_relative_text(json.dumps(_jsonify(metadata), indent=2)))
    temporary.replace(meta_path)


def training_config_metadata(config: TrainConfig, spec: SystemSpec) -> dict[str, Any]:
    """Serialize training args with the resolved system name."""
    metadata = asdict(config)
    metadata["sys_model"] = spec.name
    if config.objective == "cvar":
        metadata["cvar_implementation"] = "exact_full_design_v1"
    return metadata


def write_training_progress(
    config: TrainConfig,
    *,
    save_path: Path,
    last_epoch: int | None,
    elapsed_this_invocation: float,
    status: str,
    best_val: float | None = None,
    steps_per_epoch: int | None = None,
    global_step: int | None = None,
) -> None:
    if config.progress_path is None:
        return
    elapsed_total = float(config.initial_elapsed_training_seconds) + float(elapsed_this_invocation)
    last_step = None if global_step is None else int(global_step)
    next_step = None if global_step is None else int(global_step) + 1
    payload = {
        "last_epoch": None if last_epoch is None else int(last_epoch),
        "next_epoch": None if last_epoch is None else int(last_epoch) + 1,
        "steps_per_epoch": None if steps_per_epoch is None else int(steps_per_epoch),
        "global_step": last_step,
        "completed_optimizer_updates": 0 if next_step is None else next_step,
        "last_step": last_step,
        "next_step": next_step,
        "elapsed_training_seconds": elapsed_total,
        "configured_fold_time_budget_seconds": (
            None
            if config.progress_configured_fold_time_budget_seconds is None
            else float(config.progress_configured_fold_time_budget_seconds)
        ),
        "checkpoint_path": str(save_path),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "status": str(status),
        "start_epoch": int(config.start_epoch),
        "resume_from_checkpoint": config.resume_from_checkpoint,
        "best_val": best_val,
    }
    path = Path(config.progress_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    from campaign.utils.artifacts import task_relative_text
    tmp_path.write_text(task_relative_text(json.dumps(_jsonify(payload), indent=2)), encoding="utf-8")
    tmp_path.replace(path)


def append_learning_curve_point(
    config: TrainConfig,
    *,
    epoch: int,
    elapsed_this_invocation: float,
    train_loss: float | None,
    val_loss: float | None,
    best_val: float | None,
    status: str,
    global_step: int,
    step_in_epoch: int,
    steps_per_epoch: int,
    validation_cvar_boundary: float | None = None,
) -> None:
    if config.learning_curve_path is None:
        return
    elapsed_total = float(config.initial_elapsed_training_seconds) + float(elapsed_this_invocation)
    payload = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "step_in_epoch": int(step_in_epoch),
        "steps_per_epoch": int(steps_per_epoch),
        "elapsed_training_seconds": elapsed_total,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "best_val": best_val,
        "validation_cvar_boundary": validation_cvar_boundary,
        "status": str(status),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "start_epoch": int(config.start_epoch),
        "resume_from_checkpoint": config.resume_from_checkpoint,
    }
    # Skipped nonfinite updates/validation checks must still produce valid JSONL.
    for name in ("train_loss", "val_loss", "best_val", "validation_cvar_boundary"):
        value = payload[name]
        if value is not None and not np.isfinite(value):
            payload[name] = None
    path = Path(config.learning_curve_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_jsonify(payload), allow_nan=False) + "\n")


def resolve_training_values(config: TrainConfig, spec: SystemSpec) -> dict[str, Any]:
    """Merge the configured overrides with JSON defaults for training and rollout knobs."""
    return {
        "learning_rate": spec.learning_rate if config.learning_rate is None else config.learning_rate,
        "epochs": spec.epochs if config.epochs is None else config.epochs,
        "std_ini": spec.std_ini if config.std_ini_override is None else config.std_ini_override,
        "n_xi": spec.n_xi if config.n_xi_override is None else config.n_xi_override,
        "l": spec.l if config.l_override is None else config.l_override,
        "std_ini_param": spec.std_ini_param if config.std_ini_param is None else config.std_ini_param,
        "pre_stab_K": spec.pre_stab_K if config.pre_stab_K is None else config.pre_stab_K,
        "use_sp": spec.use_sp if config.use_sp is None else config.use_sp,
        "output_amplification": (
            spec.output_amplification if config.output_amplification is None else config.output_amplification
        ),
        "psi_u_inner_output_gain": (
            spec.psi_u_inner_output_gain
            if config.psi_u_inner_output_gain is None
            else config.psi_u_inner_output_gain
        ),
        "controller_input_clip": config.controller_input_clip,
        "control_squash": True if config.control_squash is None else bool(config.control_squash),
        "control_clip": True if config.control_clip is None else bool(config.control_clip),
        "control_margin": config.control_margin,
        "alpha_terminal": 0.0 if config.alpha_terminal is None else config.alpha_terminal,
        "grad_clip_norm": config.grad_clip_norm,
    }


def make_optimizer(learning_rate: float, grad_clip_norm: float | None) -> optax.GradientTransformation:
    """Adam over the ``{"controller"}`` trainable pytree, with optional global-norm clipping."""
    if grad_clip_norm is None or grad_clip_norm <= 0.0:
        return optax.adam(learning_rate)
    return optax.chain(optax.clip_by_global_norm(float(grad_clip_norm)), optax.adam(learning_rate))


def train(config: TrainConfig) -> tuple[Controller, float]:
    """Train one controller and save the best validation checkpoint."""
    invocation_started_at = time.monotonic()
    if config.objective == "cvar":
        # Validate before compiling or evaluating any expensive rollouts.
        if not np.isfinite(config.cvar_alpha) or not 0.0 < config.cvar_alpha <= 1.0:
            raise ValueError("CVaR alpha must be finite and in (0, 1].")
        if config.n_train < 1 or config.n_valid < 1 or config.batch_size < 1:
            raise ValueError("CVaR n_train, n_valid, and batch_size must be positive.")
    deadline = None
    if config.max_wall_time_seconds is not None:
        max_wall_time_seconds = float(config.max_wall_time_seconds)
        if max_wall_time_seconds <= 0.0:
            raise ValueError("max_wall_time_seconds must be positive when provided.")
        deadline = time.monotonic() + max_wall_time_seconds
    early_stopping_enabled = config.early_stopping_epsilon is not None
    early_stopping_epsilon = 0.0
    early_stopping_patience = int(config.early_stopping_patience)
    if early_stopping_enabled:
        early_stopping_epsilon = float(config.early_stopping_epsilon)
        if early_stopping_epsilon < 0.0:
            raise ValueError("early_stopping_epsilon must be non-negative when provided.")
        if early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive when early stopping is enabled.")
    start_epoch = int(config.start_epoch)
    if start_epoch < 0:
        raise ValueError("start_epoch must be non-negative.")
    if int(config.grad_accum_steps) < 1:
        raise ValueError("grad_accum_steps must be a positive integer.")

    spec = load_training_system(config)
    resolved = resolve_training_values(config, spec)
    task = require_explicit_task(spec)

    x0 = spec.x0_array()
    xbar = spec.xbar_array(dtype=x0.dtype)
    Q = spec.Q(dtype=x0.dtype)

    save_path = Path(config.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    mj_model = mujoco.MjModel.from_xml_path(config.xml_path)
    spec.validate_against_mj_model(mj_model)
    apply_mjx_model_options(spec, mj_model)
    mjx_model = mjx.put_model(mj_model)
    data_template = mjx.make_data(mjx_model)
    actuator_ctrl_low, actuator_ctrl_high = actuator_ctrl_bounds(mj_model, dtype=x0.dtype)
    ctrl_low, ctrl_high = policy_ctrl_bounds(
        spec,
        actuator_ctrl_low,
        actuator_ctrl_high,
        dtype=x0.dtype,
    )

    qpos_idx = jnp.asarray(spec.resolve_qpos_idx(mj_model.nq), dtype=jnp.int32)
    qvel_idx = jnp.asarray(spec.resolve_qvel_idx(mj_model.nv), dtype=jnp.int32)
    task_base_dir = (
        Path(config.system_config_path).resolve().parent
        if config.system_config_path is not None
        else Path.cwd()
    )
    task_references = resolve_task_references(task, base_dir=task_base_dir, dtype=x0.dtype)
    rollout_config = build_rollout_config(
        system=spec,
        xbar=xbar,
        Q=Q,
        qpos_idx=qpos_idx,
        qvel_idx=qvel_idx,
        pre_stab_K=float(resolved["pre_stab_K"]),
        alpha_terminal=float(resolved["alpha_terminal"]),
        controller_input_clip=float(resolved["controller_input_clip"]),
        control_squash=bool(resolved["control_squash"]),
        control_clip=bool(resolved["control_clip"]),
        control_margin=float(resolved["control_margin"]),
        ctrl_low=ctrl_low,
        ctrl_high=ctrl_high,
        actuator_ctrl_low=actuator_ctrl_low,
        actuator_ctrl_high=actuator_ctrl_high,
        task=task,
        task_references=task_references,
    )

    key = jr.PRNGKey(config.seed)
    (
        key_model,
        key_train,
        key_valid,
        key_batch,
        key_train_disturbance,
        key_valid_disturbance,
        key_online_x0,
        key_online_disturbance,
    ) = jr.split(key, 8)

    init_mask = spec.init_noise_mask(dtype=x0.dtype)
    train_x0 = sample_initial_conditions(
        key_train,
        x0,
        std_ini=float(resolved["std_ini"]),
        n_samples=config.n_train,
        init_noise_mask=init_mask,
        n_agents=spec.n_agents,
        entity_state_dim=spec.entity_state_dim,
        quaternion_indices_per_entity=spec.quaternion_indices_per_entity,
    )
    valid_x0 = sample_initial_conditions(
        key_valid,
        x0,
        std_ini=float(resolved["std_ini"]),
        n_samples=config.n_valid,
        init_noise_mask=init_mask,
        n_agents=spec.n_agents,
        entity_state_dim=spec.entity_state_dim,
        quaternion_indices_per_entity=spec.quaternion_indices_per_entity,
    )
    train_qvel_disturbances = sample_qvel_disturbances(
        key_train_disturbance,
        spec,
        n_samples=config.n_train,
        t_end=int(spec.t_end),
        dtype=x0.dtype,
    )
    valid_qvel_disturbances = sample_qvel_disturbances(
        key_valid_disturbance,
        spec,
        n_samples=config.n_valid,
        t_end=int(spec.t_end),
        dtype=x0.dtype,
    )
    input_dim = controller_input_dim_from_blocks(
        state_dim=int(xbar.shape[0]),
        controller_inputs=task.controller_inputs,
    )

    controller = Controller(
        n=input_dim,
        m=int(spec.control_dim),
        n_xi=int(resolved["n_xi"]),
        l=int(resolved["l"]),
        key=key_model,
        use_sp=bool(resolved["use_sp"]),
        t_end_sp=int(spec.t_end),
        std_ini_param=float(resolved["std_ini_param"]),
        output_amplification=float(resolved["output_amplification"]),
        psi_u_inner_output_gain=float(resolved["psi_u_inner_output_gain"]),
    )
    if config.resume_from_checkpoint is not None:
        resume_path = Path(config.resume_from_checkpoint)
        if not resume_path.exists():
            raise FileNotFoundError(f"Missing resume checkpoint: {resume_path}")
        controller = eqx.tree_deserialise_leaves(str(resume_path), controller)

    controller_params, static_controller = eqx.partition(controller, eqx.is_inexact_array)

    objective_fn = build_objective_fn(config)
    loss_fn, single_rollout_cost = build_loss_fn(
        static_controller,
        mjx_model=mjx_model,
        data_template=data_template,
        rollout_config=rollout_config,
        t_end=int(spec.t_end),
        ctrl_dim=int(mj_model.nu),
        x_prediction0=xbar,
        objective_fn=objective_fn,
    )

    trainable = {"controller": controller_params}

    optimizer = make_optimizer(float(resolved["learning_rate"]), resolved.get("grad_clip_norm"))
    opt_state = optimizer.init(trainable)

    grad_step = make_grad_step(loss_fn)
    apply_step = make_apply_step(optimizer)
    eval_step = make_eval_step(loss_fn)
    validation_cvar_boundary = None
    if config.objective == "cvar":
        cvar_eval_step = make_cvar_eval_step(
            single_rollout_cost, alpha=config.cvar_alpha, microbatch=config.batch_size
        )

        def eval_step(trainable, batch):
            nonlocal validation_cvar_boundary
            value, boundary = cvar_eval_step(trainable, batch)
            validation_cvar_boundary = float(boundary) if np.isfinite(float(boundary)) else None
            return value

    best_val = jnp.inf
    best_trainable = {
        "controller": jax.tree_util.tree_map(lambda x: x.copy(), trainable["controller"]),
    }
    saved_best = False
    stale_validation_checks = 0
    last_val_loss: float | None = None

    n_train = int(train_x0.shape[0])
    batch_size = int(max(1, min(config.batch_size, n_train)))
    is_extremal_objective = objective_is_extremal(config.objective)

    micro_batches_per_epoch = -(-n_train // batch_size)
    grad_accum_steps = int(max(1, min(config.grad_accum_steps, micro_batches_per_epoch)))
    steps_per_epoch = 1 if is_extremal_objective else -(-micro_batches_per_epoch // grad_accum_steps)

    def _epoch_boundary_step(epoch_completed: int | None) -> int | None:
        """Global step index of the last step of a completed epoch (None if none completed)."""
        if epoch_completed is None:
            return None
        return (int(epoch_completed) + 1) * steps_per_epoch - 1

    extremal_train_step = None
    if is_extremal_objective:
        if config.objective == "cvar":
            print(
                "[train] objective='cvar': exact full-design CVaR, one update per epoch; "
                "batch_size controls memory only. resample_train_batch and grad_accum_steps "
                "are ignored."
            )
        if config.resample_train_batch:
            print(
                f"[train] objective='{config.objective}' is extremal: resample_train_batch "
                f"is ignored; the fixed design set of n_train={train_x0.shape[0]} samples is "
                f"used every step (micro-batch={batch_size})."
            )
        if int(config.grad_accum_steps) != 1:
            print(
                f"[train] objective='{config.objective}' is extremal: grad_accum_steps is "
                f"ignored; the objective already accumulates exact gradients over the full design "
                f"set with one optimizer step per epoch (micro-batch={batch_size})."
            )
        extremal_train_step = make_extremal_train_step(
            single_rollout_cost,
            optimizer,
            objective=config.objective,
            beta=float(config.softmax_beta),
            microbatch=batch_size,
            **({"alpha": float(config.cvar_alpha)} if config.objective == "cvar" else {}),
        )

    total_epochs = int(resolved["epochs"])
    if start_epoch > total_epochs:
        raise ValueError(f"start_epoch={start_epoch} exceeds configured epochs={total_epochs}.")

    def save_best_checkpoint(best_epoch: int | None, best_global_step: int | None):
        best_controller = eqx.combine(best_trainable["controller"], static_controller)
        save_controller_atomic(save_path, best_controller)
        save_metadata(
            save_path,
            {
                "train_config": training_config_metadata(config, spec),
                "system_config": spec.to_dict(),
                "resolved": {
                    **{k: _jsonify(v) for k, v in resolved.items()},
                    "validation_cvar_boundary": validation_cvar_boundary,
                    "best_epoch": best_epoch,
                    "best_global_step": best_global_step,
                    "best_optimizer_updates": 0 if best_global_step is None else best_global_step + 1,
                    "best_validation_loss": float(best_val),
                    "effective_batch_size": n_train if is_extremal_objective else min(n_train, batch_size * grad_accum_steps),
                    "batch_size": int(batch_size),
                    "grad_accum_steps": None if config.objective == "cvar" else int(grad_accum_steps),
                    "micro_batches_per_epoch": int(micro_batches_per_epoch),
                    "steps_per_epoch": int(steps_per_epoch),
                    "n_train": int(n_train),
                },
                "controller": {
                    "n": int(input_dim),
                    "m": int(spec.control_dim),
                    "n_xi": int(resolved["n_xi"]),
                    "l": int(resolved["l"]),
                    "use_sp": bool(resolved["use_sp"]),
                    "std_ini_param": float(resolved["std_ini_param"]),
                    "t_end_sp": int(spec.t_end),
                    "output_amplification": float(resolved["output_amplification"]),
                    "psi_u_inner_output_gain": float(resolved["psi_u_inner_output_gain"]),
                },
                "rollout": {
                    "task": task,
                    "task_references": [(name, value) for name, value in task_references],
                    "controller_input_clip": float(resolved["controller_input_clip"]),
                    "control_squash": bool(resolved["control_squash"]),
                    "control_clip": bool(resolved["control_clip"]),
                    "control_margin": float(resolved["control_margin"]),
                    "ctrl_low": ctrl_low,
                    "ctrl_high": ctrl_high,
                    "actuator_ctrl_low": actuator_ctrl_low,
                    "actuator_ctrl_high": actuator_ctrl_high,
                    "control_center": rollout_config.control_center,
                    "control_interface": spec.control_interface,
                    "qvel_disturbance": spec.qvel_disturbance,
                    "alpha_terminal": float(resolved["alpha_terminal"]),
                    "controller_input_dim": int(input_dim),
                    "grad_clip_norm": resolved["grad_clip_norm"],
                },
                "task": {
                    "x0": x0,
                    "xbar": xbar,
                    "Q": Q,
                    "t_end": int(spec.t_end),
                    "n_agents": int(spec.n_agents),
                    "std_ini": float(resolved["std_ini"]),
                    "init_noise_mask": init_mask,
                    "dof_per_entity": int(spec.dof_per_entity),
                    "qpos_dim_per_entity": int(spec.qpos_dim_per_entity_resolved),
                    "qvel_dim_per_entity": int(spec.qvel_dim_per_entity_resolved),
                    "qpos_idx": qpos_idx,
                    "qvel_idx": qvel_idx,
                    "pre_stab_K": float(resolved["pre_stab_K"]),
                    "alpha_terminal": float(resolved["alpha_terminal"]),
                },
                "resume": {
                    "resume_from_checkpoint": config.resume_from_checkpoint,
                    "start_epoch": int(start_epoch),
                },
            },
        )

    if config.resume_from_checkpoint is not None:
        val_loss = eval_step(
            trainable,
            (
                valid_x0,
                valid_qvel_disturbances,
            ),
        )
        if config.objective == "cvar" and not np.isfinite(float(val_loss)):
            raise ValueError("Resumed controller has nonfinite validation costs; CVaR is undefined.")
        best_val = val_loss
        best_trainable = {
            "controller": jax.tree_util.tree_map(lambda x: x.copy(), trainable["controller"]),
        }
        saved_best = bool(np.isfinite(float(best_val)) and save_path.exists())
        last_val_loss = float(val_loss)
        resume_epoch_completed = start_epoch - 1 if start_epoch > 0 else None
        resume_boundary_step = _epoch_boundary_step(resume_epoch_completed)
        if config.objective == "cvar":
            save_best_checkpoint(resume_epoch_completed, resume_boundary_step)
            saved_best = True
        elif not saved_best:
            best_controller = eqx.combine(best_trainable["controller"], static_controller)
            save_controller_atomic(save_path, best_controller)
            saved_best = True
        write_training_progress(
            config,
            save_path=save_path,
            last_epoch=resume_epoch_completed,
            elapsed_this_invocation=time.monotonic() - invocation_started_at,
            status="resumed",
            best_val=float(best_val),
            steps_per_epoch=steps_per_epoch,
            global_step=resume_boundary_step,
        )
        append_learning_curve_point(
            config,
            epoch=start_epoch - 1 if start_epoch > 0 else 0,
            elapsed_this_invocation=time.monotonic() - invocation_started_at,
            train_loss=None,
            val_loss=float(val_loss),
            best_val=float(best_val),
            status="resumed",
            validation_cvar_boundary=validation_cvar_boundary,
            global_step=resume_boundary_step if resume_boundary_step is not None else 0,
            step_in_epoch=steps_per_epoch - 1 if resume_boundary_step is not None else 0,
            steps_per_epoch=steps_per_epoch,
        )

    pbar = tqdm(range(start_epoch, total_epochs), desc="Training", unit="epoch")
    last_epoch_completed: int | None = start_epoch - 1 if start_epoch > 0 else None

    for epoch in pbar:
        if deadline is not None and time.monotonic() >= deadline:
            write_training_progress(
                config,
                save_path=save_path,
                last_epoch=last_epoch_completed,
                elapsed_this_invocation=time.monotonic() - invocation_started_at,
                status="timeout",
                best_val=None if not np.isfinite(float(best_val)) else float(best_val),
                steps_per_epoch=steps_per_epoch,
                global_step=_epoch_boundary_step(last_epoch_completed),
            )
            raise TimeoutError(
                f"Training wall-clock budget of {float(config.max_wall_time_seconds):.1f}s "
                f"expired before epoch {epoch}."
            )

        epoch_step_losses: list[float] = []
        epoch_last_global_step = _epoch_boundary_step(epoch)
        if is_extremal_objective:
            trainable, opt_state, train_loss = extremal_train_step(
                trainable,
                opt_state,
                train_x0,
                train_qvel_disturbances,
            )
            step_train_loss = float(train_loss)
            epoch_step_losses.append(step_train_loss)
            append_learning_curve_point(
                config,
                epoch=int(epoch),
                elapsed_this_invocation=time.monotonic() - invocation_started_at,
                train_loss=step_train_loss,
                val_loss=None,
                best_val=None if not np.isfinite(float(best_val)) else float(best_val),
                status="training",
                global_step=int(epoch) * steps_per_epoch,
                step_in_epoch=0,
                steps_per_epoch=steps_per_epoch,
            )
        else:
            if config.resample_train_batch:
                epoch_x0 = sample_initial_conditions(
                    jr.fold_in(key_online_x0, epoch),
                    x0,
                    std_ini=float(resolved["std_ini"]),
                    n_samples=n_train,
                    init_noise_mask=init_mask,
                    n_agents=spec.n_agents,
                    entity_state_dim=spec.entity_state_dim,
                    quaternion_indices_per_entity=spec.quaternion_indices_per_entity,
                )
                epoch_qvel_disturbances = sample_qvel_disturbances(
                    jr.fold_in(key_online_disturbance, epoch),
                    spec,
                    n_samples=n_train,
                    t_end=int(spec.t_end),
                    dtype=x0.dtype,
                )
            else:
                perm = jr.permutation(jr.fold_in(key_batch, epoch), n_train)
                epoch_x0 = train_x0[perm]
                epoch_qvel_disturbances = train_qvel_disturbances[perm]

            for step_in_epoch in range(steps_per_epoch):
                mb_start = step_in_epoch * grad_accum_steps
                mb_end = min(mb_start + grad_accum_steps, micro_batches_per_epoch)
                acc_grads = None
                acc_loss = None
                window_count = 0
                for mb_index in range(mb_start, mb_end):
                    lo = mb_index * batch_size
                    hi = min(lo + batch_size, n_train)
                    n_b = hi - lo
                    train_batch = (
                        epoch_x0[lo:hi],
                        epoch_qvel_disturbances[lo:hi],
                    )
                    loss_b, grads_b = grad_step(trainable, train_batch)
                    weight = float(n_b)
                    scaled_grads = jax.tree_util.tree_map(lambda g: g * weight, grads_b)
                    weighted_loss = loss_b * weight
                    if acc_grads is None:
                        acc_grads = scaled_grads
                        acc_loss = weighted_loss
                    else:
                        acc_grads = jax.tree_util.tree_map(jnp.add, acc_grads, scaled_grads)
                        acc_loss = acc_loss + weighted_loss
                    window_count += n_b
                inv = 1.0 / float(window_count)
                window_grads = jax.tree_util.tree_map(lambda g: g * inv, acc_grads)
                train_loss = acc_loss * inv
                trainable, opt_state = apply_step(trainable, opt_state, window_grads, train_loss)
                global_step = int(epoch) * steps_per_epoch + step_in_epoch
                epoch_last_global_step = global_step
                step_train_loss = float(train_loss)
                epoch_step_losses.append(step_train_loss)
                append_learning_curve_point(
                    config,
                    epoch=int(epoch),
                    elapsed_this_invocation=time.monotonic() - invocation_started_at,
                    train_loss=step_train_loss,
                    val_loss=None,
                    best_val=None if not np.isfinite(float(best_val)) else float(best_val),
                    status="training",
                    global_step=global_step,
                    step_in_epoch=step_in_epoch,
                    steps_per_epoch=steps_per_epoch,
                )
                if deadline is not None and time.monotonic() >= deadline:
                    write_training_progress(
                        config,
                        save_path=save_path,
                        last_epoch=last_epoch_completed,
                        elapsed_this_invocation=time.monotonic() - invocation_started_at,
                        status="timeout",
                        best_val=None if not np.isfinite(float(best_val)) else float(best_val),
                        steps_per_epoch=steps_per_epoch,
                        global_step=epoch_last_global_step,
                    )
                    raise TimeoutError(
                        f"Training wall-clock budget of {float(config.max_wall_time_seconds):.1f}s "
                        f"expired during epoch {epoch} (step_in_epoch={step_in_epoch})."
                    )

        last_epoch_completed = int(epoch)
        train_loss = sum(epoch_step_losses) / len(epoch_step_losses)

        should_validate = (epoch % config.validation_period == 0) or (
            epoch == int(resolved["epochs"]) - 1
        )
        stop_after_postfix = False
        current_val_for_curve: float | None = None

        if should_validate:
            val_loss = eval_step(
                trainable,
                (
                    valid_x0,
                    valid_qvel_disturbances,
                ),
            )

            current_val = float(val_loss)
            current_val_for_curve = current_val
            last_val_loss = current_val
            previous_best = float(best_val)
            improved = np.isfinite(current_val) and current_val < previous_best
            meaningful_improvement = improved
            if early_stopping_enabled and np.isfinite(previous_best):
                improvement = previous_best - current_val
                scale = max(abs(previous_best), 1.0)
                meaningful_improvement = improved and improvement > early_stopping_epsilon * scale

            if improved:
                best_val = val_loss
                best_trainable = {
                    "controller": jax.tree_util.tree_map(lambda x: x.copy(), trainable["controller"]),
                }
                save_best_checkpoint(int(epoch), epoch_last_global_step)
                saved_best = True
            write_training_progress(
                config,
                save_path=save_path,
                last_epoch=int(epoch),
                elapsed_this_invocation=time.monotonic() - invocation_started_at,
                status="training",
                best_val=float(best_val),
                steps_per_epoch=steps_per_epoch,
                global_step=epoch_last_global_step,
            )

            if early_stopping_enabled:
                if meaningful_improvement:
                    stale_validation_checks = 0
                else:
                    stale_validation_checks += 1

            if early_stopping_enabled and stale_validation_checks >= early_stopping_patience:
                print(
                    "early_stopping: "
                    f"stopped at epoch {epoch} after {stale_validation_checks} validation checks "
                    f"without > {early_stopping_epsilon:g} relative validation improvement."
                )
                stop_after_postfix = True

        pbar.set_postfix(
            train_loss=f"{float(train_loss):.6f}",
            last_val_loss="" if last_val_loss is None else f"{last_val_loss:.6f}",
            best_val=f"{float(best_val):.6f}",
            stale=stale_validation_checks if early_stopping_enabled else "",
            refresh=False,
        )
        if should_validate:
            append_learning_curve_point(
                config,
                epoch=int(epoch),
                elapsed_this_invocation=time.monotonic() - invocation_started_at,
                train_loss=None,
                val_loss=current_val_for_curve,
                best_val=None if not np.isfinite(float(best_val)) else float(best_val),
                status="training",
                validation_cvar_boundary=validation_cvar_boundary,
                global_step=epoch_last_global_step,
                step_in_epoch=steps_per_epoch - 1,
                steps_per_epoch=steps_per_epoch,
            )

        if stop_after_postfix:
            break

        if deadline is not None and time.monotonic() >= deadline:
            write_training_progress(
                config,
                save_path=save_path,
                last_epoch=last_epoch_completed,
                elapsed_this_invocation=time.monotonic() - invocation_started_at,
                status="timeout",
                best_val=None if not np.isfinite(float(best_val)) else float(best_val),
                steps_per_epoch=steps_per_epoch,
                global_step=_epoch_boundary_step(last_epoch_completed),
            )
            raise TimeoutError(
                f"Training wall-clock budget of {float(config.max_wall_time_seconds):.1f}s "
                f"expired after epoch {epoch}."
            )

    if not saved_best or not np.isfinite(float(best_val)) or not save_path.exists():
        raise RuntimeError(
            "Training did not produce a finite validation checkpoint. "
            f"No usable model was saved at {save_path}. "
            "Try a smaller learning rate/std_ini, mean objective first, or inspect rollout stability."
        )

    write_training_progress(
        config,
        save_path=save_path,
        last_epoch=last_epoch_completed,
        elapsed_this_invocation=time.monotonic() - invocation_started_at,
        status="complete",
        best_val=float(best_val),
        steps_per_epoch=steps_per_epoch,
        global_step=_epoch_boundary_step(last_epoch_completed),
    )
    best_controller = eqx.combine(best_trainable["controller"], static_controller)
    return best_controller, float(best_val)
