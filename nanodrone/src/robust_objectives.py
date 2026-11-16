"""
Robust training objectives. Each function reduces a 1D array of per-rollout costs to a scalar
that can be differentiated through. Supported: mean (empirical average), cvar (exact
empirical tail risk), softmax (log-mean-exp worst-case), worst_case (empirical maximum).
"""

from __future__ import annotations

from typing import Any, Callable
import math

import jax
import jax.numpy as jnp

Array = jax.Array


def mean_loss(costs: Array) -> Array:
    """Empirical average rollout cost."""
    costs = jnp.asarray(costs)
    return jnp.mean(costs)


def empirical_cvar_weights(costs: Array, alpha: float) -> tuple[Array, Array]:
    """Exact upper-tail weights and boundary cost; alpha is a static tail probability.

    Fractional boundary mass is shared uniformly across ties. The weights are a
    subgradient of min_tau [tau + mean(relu(costs - tau)) / alpha]. All samples
    must be real (unpadded); nonfinite samples invalidate the entire result.
    """
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0.0 < alpha <= 1.0:
        raise ValueError("CVaR alpha must be finite and in (0, 1].")
    costs = jnp.asarray(costs)
    if costs.ndim != 1 or costs.size == 0:
        raise ValueError("CVaR costs must be a nonempty 1D array.")
    costs = costs.astype(jnp.result_type(costs.dtype, jnp.float32))
    mass = alpha * costs.size
    boundary = jnp.sort(costs)[costs.size - math.ceil(mass)]
    above = costs > boundary
    tied = costs == boundary
    tie_count = jnp.maximum(jnp.sum(tied), 1)
    if mass <= 1.0:
        # This is exactly the maximum, also for alpha below the dtype's range.
        weights = tied.astype(costs.dtype) / tie_count
    else:
        remaining = jnp.asarray(mass, costs.dtype) - jnp.sum(above)
        weights = (above.astype(costs.dtype) + tied * remaining / tie_count) / mass
    finite = jnp.all(jnp.isfinite(costs))
    weights = jnp.where(finite, weights, jnp.nan)
    boundary = jnp.where(finite, boundary, jnp.nan)
    return jax.lax.stop_gradient(weights), jax.lax.stop_gradient(boundary)


def empirical_cvar_loss(costs: Array, alpha: float) -> Array:
    """Empirical CVaR with tau minimized out, including fractional tail mass."""
    weights, _ = empirical_cvar_weights(costs, alpha)
    return jnp.sum(weights * jnp.asarray(costs))


def chunked_rollout_costs(
    cost_fn: Callable[[Any, Array, Array], Array],
    params: Any,
    x0s: Array,
    dists: Array,
    *,
    microbatch: int,
) -> Array:
    """Forward-only costs in original order, bounded by microbatch rollout memory."""
    n = int(x0s.shape[0])
    if n < 1 or microbatch < 1:
        raise ValueError("sample count and microbatch must be positive.")
    chunks = -(-n // microbatch)
    pad = chunks * microbatch - n

    def chunk(a):
        a = jnp.concatenate([a, jnp.broadcast_to(a[:1], (pad,) + a.shape[1:])])
        return a.reshape((chunks, microbatch) + a.shape[1:])

    def forward(_, batch):
        return None, jax.vmap(lambda x, d: cost_fn(params, x, d))(*batch)

    _, costs = jax.lax.scan(forward, None, (chunk(x0s), chunk(dists)))
    return costs.reshape(-1)[:n]


def softmax_loss(costs: Array, beta: float) -> Array:
    """Smooth worst-case (log-mean-exp) surrogate. Differs from log-sum-exp by a constant, giving identical gradients."""
    costs = jnp.asarray(costs)
    beta = jnp.asarray(beta, dtype=costs.dtype)

    def _logmeanexp() -> Array:
        z = beta * costs
        z_max = jnp.max(z)
        return (jnp.log(jnp.mean(jnp.exp(z - z_max))) + z_max) / beta

    return jnp.where(jnp.abs(beta) < 1.0e-8, jnp.mean(costs), _logmeanexp())


def worst_case_loss(costs: Array) -> Array:
    """Empirical maximum rollout cost."""
    costs = jnp.asarray(costs)
    return jnp.max(costs)


def objective_is_extremal(name: str) -> bool:
    """Objectives requiring a global reduction over the full design set."""
    return name in ("cvar", "softmax", "worst_case")


def extremal_value_and_grad(
    cost_fn: Callable[[Any, Array, Array], Array],
    params: Any,
    x0s: Array,
    dists: Array,
    *,
    objective: str,
    beta: float,
    microbatch: int,
    alpha: float = 0.1,
) -> tuple[Array, Any]:
    """Value and gradient of a global objective (cvar / softmax / worst_case).

    With ``Psi_i = cost_fn(params, x0s[i], dists[i])``, the objective is ``max_i Psi_i``
    (worst_case), exact empirical CVaR, or the log-mean-exp used by ``softmax_loss``. The gradient
    is ``sum_i w_i grad Psi_i`` with weights ``d objective / d Psi_i`` fixed by a no-grad
    forward pass, then accumulated over micro-batches. Both passes are chunked with
    ``jax.lax.scan`` so peak memory scales with ``microbatch``, not ``n_design``.

    ``beta`` is the softmax temperature (ignored otherwise; near-zero falls back to
    the mean); ``alpha`` is the CVaR tail probability (ignored otherwise). Returns
    the scalar value and the gradient pytree matching ``params``.
    """
    if not objective_is_extremal(objective):
        raise ValueError(f"extremal_value_and_grad does not handle objective '{objective}'.")
    n_design = int(x0s.shape[0])
    if n_design < 1:
        raise ValueError("design set must contain at least one sample.")
    microbatch = int(microbatch)
    if microbatch < 1:
        raise ValueError("microbatch must be >= 1.")

    num_chunks = -(-n_design // microbatch)
    n_pad = num_chunks * microbatch
    pad = n_pad - n_design

    def _pad_leading(a: Array) -> Array:
        if pad == 0:
            return a
        reps = jnp.broadcast_to(a[:1], (pad,) + a.shape[1:])
        return jnp.concatenate([a, reps], axis=0)

    x0_pad = _pad_leading(jnp.asarray(x0s))
    dist_pad = _pad_leading(jnp.asarray(dists))
    if pad == 0:
        mask = jnp.ones((n_pad,), dtype=bool)
    else:
        mask = jnp.concatenate(
            [jnp.ones((n_design,), dtype=bool), jnp.zeros((pad,), dtype=bool)]
        )

    def _to_chunks(a: Array) -> Array:
        return a.reshape((num_chunks, microbatch) + a.shape[1:])

    x0_chunks = _to_chunks(x0_pad)
    dist_chunks = _to_chunks(dist_pad)

    def _cost_chunk(chunk_x0: Array, chunk_dist: Array) -> Array:
        return jax.vmap(lambda a, b: cost_fn(params, a, b))(chunk_x0, chunk_dist)

    def _scan_costs(_carry, chunk):
        chunk_x0, chunk_dist = chunk
        return None, _cost_chunk(chunk_x0, chunk_dist)

    _, costs_chunked = jax.lax.scan(_scan_costs, None, (x0_chunks, dist_chunks))
    costs = jax.lax.stop_gradient(costs_chunked.reshape(-1))
    dtype = costs.dtype
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)

    if objective == "cvar":
        real_weights, _ = empirical_cvar_weights(costs[:n_design], alpha)
        value = jnp.sum(real_weights * costs[:n_design])
        weights = jnp.pad(real_weights, (0, pad))
    elif objective == "worst_case":
        masked = jnp.where(mask, costs, neg_inf)
        value = jnp.max(masked)
        weights = jax.nn.one_hot(jnp.argmax(masked), n_pad, dtype=dtype)
    else:
        beta_f = float(beta)
        real_count = jnp.asarray(n_design, dtype=dtype)
        if abs(beta_f) < 1.0e-8:
            value = jnp.sum(jnp.where(mask, costs, jnp.zeros((), dtype))) / real_count
            weights = jnp.where(mask, jnp.ones((), dtype) / real_count, jnp.zeros((), dtype))
        else:
            beta_c = jnp.asarray(beta_f, dtype=dtype)
            z = beta_c * costs
            z_masked = jnp.where(mask, z, neg_inf)
            z_max = jnp.max(z_masked)
            ex = jnp.where(mask, jnp.exp(z_masked - z_max), jnp.zeros((), dtype))
            sum_ex = jnp.sum(ex)
            value = (jnp.log(sum_ex) + z_max - jnp.log(real_count)) / beta_c
            weights = ex / sum_ex
    weights = jax.lax.stop_gradient(weights)
    weight_chunks = weights.reshape((num_chunks, microbatch))

    def _weighted_chunk_loss(p: Any, chunk_x0: Array, chunk_dist: Array, chunk_w: Array) -> Array:
        chunk_costs = jax.vmap(lambda a, b: cost_fn(p, a, b))(chunk_x0, chunk_dist)
        return jnp.sum(chunk_w * chunk_costs)

    _grad_chunk = jax.grad(_weighted_chunk_loss)

    def _scan_grads(grad_acc, chunk):
        chunk_x0, chunk_dist, chunk_w = chunk
        g = _grad_chunk(params, chunk_x0, chunk_dist, chunk_w)
        grad_acc = jax.tree_util.tree_map(lambda acc, gg: acc + gg, grad_acc, g)
        return grad_acc, None

    grad_init = jax.tree_util.tree_map(jnp.zeros_like, params)
    grads, _ = jax.lax.scan(_scan_grads, grad_init, (x0_chunks, dist_chunks, weight_chunks))
    return value, grads


__all__ = [
    "mean_loss",
    "empirical_cvar_loss",
    "empirical_cvar_weights",
    "chunked_rollout_costs",
    "softmax_loss",
    "worst_case_loss",
    "objective_is_extremal",
    "extremal_value_and_grad",
]
