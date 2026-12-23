# Author: Yuan Zhao <yuan.zhao@nih.gov>
# Affiliation: Machine Learning Core, NIMH
"""
SARSA

This implementation is designed to be independent from the interpretation of
state and action. It uses a composite state and a flat action representation:

- state: a length-``k`` integer NumPy array of discrete state-factor indices,
  one entry per state factor
- action: a single discrete integer action index into the action axis

Equivalently, ``Q`` has shape ``(*state_dims, n_actions)``.

The flat parameter vector is the concatenation of two blocks:

- ``sarsa_params`` -- parameters interpreted by the vanilla SARSA kernel
- ``user_params`` -- user-defined extension parameters consumed by callbacks

The canonical SARSA parameter order is:

- ``sarsa_params[ParamIndex.alpha]`` -- **alpha** (learning rate)
- ``sarsa_params[ParamIndex.beta]`` -- **beta** (softmax inverse temperature)
- ``sarsa_params[ParamIndex.gamma]`` -- **gamma** (discount / decay factor)

By default, :func:`fit` treats ``beta`` as a fixed policy hyperparameter and
optimizes the remaining free coordinates only. Use ``fit_beta=True`` to opt in
to fitting ``beta`` explicitly.

Use :func:`concat_params` and :func:`split_params` to construct and unpack the
flat optimizer vector.
"""

import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray
from scipy import optimize
from scipy.special import log_softmax

from .optim import (
    Bound,
    materialize_params,
    merge,
    optimize_subspace,
    select_trainable_bounds,
    select_trainable_params,
    validate_bounds,
    validate_fixed_params_against_bounds,
    validate_params_against_bounds,
)
from .priors import (
    DEFAULT_ALPHA_PRIOR,
    DEFAULT_GAMMA_PRIOR,
    VectorLogPDF,
    beta_logpdf,
    compose_priors,
    evaluate_prior_penalty,
    gamma_logpdf,
    make_sarsa_prior,
    normal_logpdf,
)

__all__ = [
    "BOUNDARY_WARNING_ATOL",
    "BOUNDARY_WARNING_RTOL",
    "DEFAULT_ALPHA_PRIOR",
    "DEFAULT_GAMMA_PRIOR",
    "DEFAULT_POLICY_BETA",
    "EPS",
    "MAX_BETA",
    "PARAM_BOUNDS",
    "SARSA_PARAM_BOUNDS",
    "ParamIndex",
    "Quintuple",
    "action_logprob",
    "beta_logpdf",
    "compose_priors",
    "concat_params",
    "cross_entropy",
    "evaluate_prior_penalty",
    "fit",
    "gamma_logpdf",
    "make_sarsa_prior",
    "materialize_params",
    "merge",
    "normal_logpdf",
    "resolve_static_params",
    "run",
    "run_and_loss",
    "run_and_loss_trainable",
    "select_trainable_bounds",
    "select_trainable_params",
    "split_params",
    "to_prob",
    "update",
    "validate_bounds",
    "validate_fixed_params_against_bounds",
    "validate_params_against_bounds",
    "validate_quintuples",
    "warn_if_sarsa_params_hit_bounds",
]

logger = logging.getLogger(__name__)

EPS = 1e-8  # Small positive offset for strict open-interval canonical bounds
BOUNDARY_WARNING_ATOL = 1e-8
BOUNDARY_WARNING_RTOL = 1e-5
# Conservative near-greedy default chosen from the bundled example sweep;
# larger beta values (around 12 and above) destabilized fits.
DEFAULT_POLICY_BETA = 5.0
# Finite cap on the inverse temperature. beta is mathematically unbounded above,
# but very large beta makes the softmax policy effectively deterministic and the
# coordinate weakly identified (flat likelihood) and destabilizes the optimizer.
# This cap assumes Q-values are O(1); rescale for very different reward scales.
MAX_BETA = 20.0
SARSA_PARAM_BOUNDS: list[Bound] = [
    (EPS, 1.0 - EPS),
    (EPS, MAX_BETA),
    (EPS, 1.0 - EPS),
]  # alpha in (0, 1), beta in (0, MAX_BETA], gamma in (0, 1)
PARAM_BOUNDS = SARSA_PARAM_BOUNDS  # Backward-compatible alias


class ParamIndex(IntEnum):
    """SARSA parameter indices.

    Attributes
    ----------
    alpha : int
        Learning rate index.
    beta : int
        Inverse temperature index.
    gamma : int
        Discount/decay index.
    """

    alpha = 0  # learning rate
    beta = 1  # inverse temperature
    gamma = 2  # decay


@dataclass
class Quintuple:
    """Container describing a single SARSA transition."""

    s1: NDArray
    a1: int
    r2: float
    s2: NDArray
    a2: int


# ---------------------------------------------------------------------------
# Parameter packing and canonical diagnostics
# ---------------------------------------------------------------------------


def concat_params(
    sarsa_params: Sequence[float] | NDArray,
    user_params: Sequence[float] | NDArray = (),
) -> NDArray:
    """Concatenate SARSA-owned and user-defined parameter blocks.

    Parameters
    ----------
    sarsa_params : Sequence[float] or NDArray
        Flat block of parameters consumed by the vanilla SARSA kernel.
    user_params : Sequence[float] or NDArray, optional
        Flat block of user-defined extension parameters appended after
        ``sarsa_params`` in the optimizer vector.

    Returns
    -------
    NDArray
        Concatenated flat parameter vector.

    Raises
    ------
    ValueError
        If either block is not one-dimensional, or if ``sarsa_params`` does not
        match the canonical SARSA parameter count.
    """
    sarsa_arr = np.asarray(sarsa_params, dtype=float)
    user_arr = np.asarray(user_params, dtype=float)
    if sarsa_arr.ndim != 1 or user_arr.ndim != 1:
        raise ValueError("parameter blocks must be one-dimensional")
    if len(sarsa_arr) != len(SARSA_PARAM_BOUNDS):
        raise ValueError(
            "sarsa_params must match canonical SARSA parameter count; "
            f"got {len(sarsa_arr)} and expected {len(SARSA_PARAM_BOUNDS)}"
        )
    return np.concatenate((sarsa_arr, user_arr))


def split_params(params: Sequence[float] | NDArray) -> tuple[NDArray, NDArray]:
    """Split a flat optimizer vector into SARSA-owned and user-defined blocks.

    Parameters
    ----------
    params : Sequence[float] or NDArray
        Flat parameter vector containing the SARSA block followed by any
        user-defined extension parameters.

    Returns
    -------
    tuple[NDArray, NDArray]
        ``(sarsa_params, user_params)`` as one-dimensional arrays.

    Raises
    ------
    ValueError
        If ``params`` is not one-dimensional or shorter than the canonical SARSA
        parameter count.
    """
    params_arr = np.asarray(params, dtype=float)
    if params_arr.ndim != 1:
        raise ValueError("params must be one-dimensional")
    sarsa_param_count = len(SARSA_PARAM_BOUNDS)
    if len(params_arr) < sarsa_param_count:
        raise ValueError(
            "params must include the full SARSA parameter block; "
            f"got {len(params_arr)} and expected at least {sarsa_param_count}"
        )
    return params_arr[:sarsa_param_count].copy(), params_arr[sarsa_param_count:].copy()


def resolve_static_params(
    static_params: Sequence[float | None] | None,
    param_count: int,
    *,
    fit_beta: bool,
    policy_beta: float,
) -> list[float | None]:
    """Resolve fixed parameters, including the default beta hyperparameter."""
    resolved = [None] * param_count if static_params is None else list(static_params)
    if len(resolved) != param_count:
        raise ValueError(
            f"static_params must match p0 length; got {len(resolved)} and {param_count}"
        )
    if not np.isfinite(policy_beta) or policy_beta < EPS:
        raise ValueError(
            f"policy_beta must be finite and >= EPS ({EPS}); got {policy_beta}"
        )
    if policy_beta > MAX_BETA:
        raise ValueError(
            f"policy_beta must be <= MAX_BETA ({MAX_BETA}); got {policy_beta}"
        )

    beta_index = ParamIndex.beta
    if resolved[beta_index] is not None:
        if fit_beta:
            warnings.warn(
                "fit_beta=True ignored because static_params fixes beta.",
                UserWarning,
                stacklevel=2,
            )
    elif not fit_beta:
        resolved[beta_index] = float(policy_beta)
    return resolved


def warn_if_sarsa_params_hit_bounds(
    sarsa_params: Sequence[float] | NDArray,
    static_sarsa_params: Sequence[float | None],
) -> None:
    """Warn when optimized canonical SARSA parameters land on active bounds.

    This warning is intended as a light identifiability / conditioning signal for
    fitted canonical SARSA parameters only. Explicitly fixed parameters are ignored.
    """
    params_arr = np.asarray(sarsa_params, dtype=float)
    if params_arr.ndim != 1:
        raise ValueError("sarsa_params must be one-dimensional")
    if len(params_arr) != len(SARSA_PARAM_BOUNDS):
        raise ValueError(
            "sarsa_params must match canonical SARSA parameter count; "
            f"got {len(params_arr)} and expected {len(SARSA_PARAM_BOUNDS)}"
        )
    if len(static_sarsa_params) != len(SARSA_PARAM_BOUNDS):
        raise ValueError(
            "static_sarsa_params must match canonical SARSA parameter count; "
            f"got {len(static_sarsa_params)} and expected {len(SARSA_PARAM_BOUNDS)}"
        )

    hits = []
    for i, ((lower, upper), fixed_value) in enumerate(
        zip(SARSA_PARAM_BOUNDS, static_sarsa_params)
    ):
        if fixed_value is not None:
            continue
        value = float(params_arr[i])
        name = ParamIndex(i).name
        if lower is not None and np.isclose(
            value,
            lower,
            atol=BOUNDARY_WARNING_ATOL,
            rtol=BOUNDARY_WARNING_RTOL,
        ):
            hits.append(f"{name}≈lower ({value:.6g})")
        if upper is not None and np.isclose(
            value,
            upper,
            atol=BOUNDARY_WARNING_ATOL,
            rtol=BOUNDARY_WARNING_RTOL,
        ):
            hits.append(f"{name}≈upper ({value:.6g})")

    if hits:
        warnings.warn(
            "Optimized SARSA parameters landed on bounds; interpretation may be "
            "weakly identified: " + ", ".join(hits),
            UserWarning,
            stacklevel=2,
        )


# ---------------------------------------------------------------------------
# Core SARSA kernel
# ---------------------------------------------------------------------------


def action_logprob(sarsa_params: NDArray, v: NDArray) -> NDArray:
    """Compute softmax log-probabilities for each action.

    Parameters
    ----------
    sarsa_params : NDArray
        SARSA-owned parameter block with the inverse temperature stored at
        ``ParamIndex.beta``.
    v : NDArray
        Action-value estimates prior to scaling.

    Returns
    -------
    NDArray
        Log-probabilities over the action set after softmaxing ``v`` by ``beta``.
    """
    beta = float(sarsa_params[ParamIndex.beta])
    v_arr = np.asarray(v, dtype=float)
    if beta == 0.0:
        return np.full(v_arr.shape, -np.log(v_arr.shape[-1]), dtype=float)
    shift = (
        np.max(v_arr, axis=-1, keepdims=True)
        if beta > 0.0
        else np.min(v_arr, axis=-1, keepdims=True)
    )
    return log_softmax((v_arr - shift) * beta, axis=-1)


def to_prob(p: NDArray) -> NDArray:
    """Convert log-probabilities into probabilities."""
    return np.exp(p)


def cross_entropy(inputs: NDArray, targets: NDArray) -> np.floating:
    """Compute mean negative log-likelihood against observed actions."""
    ce = np.take_along_axis(inputs, np.expand_dims(targets, axis=1), axis=1)
    return -np.mean(ce)


def update(
    sarsa_params: NDArray, quintuple: Quintuple, q: NDArray
) -> tuple[NDArray, float]:
    """Apply the SARSA update for a single transition.

    Parameters
    ----------
    sarsa_params : NDArray
        SARSA-owned parameter block containing the learning rate and discount factor.
    quintuple : Quintuple
        Transition describing state-action pairs and the next state.
    q : NDArray
        Q-function prior to applying the update.

    Returns
    -------
    NDArray
        Updated Q-function after the SARSA step.
    float
        Temporal-difference error produced by the update.
    """
    alpha = float(sarsa_params[ParamIndex.alpha])
    gamma = float(sarsa_params[ParamIndex.gamma])
    q_new = np.array(q, dtype=float, copy=True)
    s1 = quintuple.s1
    a1 = quintuple.a1
    s2 = quintuple.s2
    a2 = quintuple.a2

    q1 = float(q_new[*s1, a1])
    target = float(quintuple.r2) + gamma * float(q_new[*s2, a2])
    error = target - q1  # TD error

    # Convex combination avoids catastrophic cancellation at alpha == 1.
    q_new[*s1, a1] = (1.0 - alpha) * q1 + alpha * target
    return q_new, error


def validate_quintuples(quintuples: Sequence[Quintuple], q0: NDArray) -> None:
    """Validate quintuples and Q-table compatibility.

    Raises
    ------
    ValueError
        If quintuples are empty, ``q0`` has non-finite entries, state/action
        indices are not integer arrays, or indices fall outside ``q0``.
    """
    if len(quintuples) == 0:
        raise ValueError("quintuples must be non-empty")
    if not np.all(np.isfinite(q0)):
        raise ValueError("q0 must contain only finite values")
    sample = quintuples[0]
    if sample.s1.ndim != 1 or sample.s2.ndim != 1:
        raise ValueError("state vectors must be length-k integer vectors")
    if not np.issubdtype(sample.s1.dtype, np.integer):
        raise ValueError("state vectors must use integer dtype")
    state_dims = q0.shape[:-1]
    if len(state_dims) != sample.s1.shape[0]:
        raise ValueError(
            "q0 state dimensions must match state vector length; "
            f"got {len(state_dims)} and {sample.s1.shape[0]}"
        )
    action_dim = q0.shape[-1]
    for quintuple in quintuples:
        if not np.issubdtype(quintuple.s1.dtype, np.integer) or not np.issubdtype(
            quintuple.s2.dtype, np.integer
        ):
            raise ValueError("state vectors must use integer dtype")
        if (
            quintuple.s1.shape != sample.s1.shape
            or quintuple.s2.shape != sample.s2.shape
        ):
            raise ValueError("state vectors must be consistent in shape")
        if np.any(quintuple.s1 < 0) or np.any(quintuple.s2 < 0):
            raise ValueError("state indices must be non-negative")
        if np.any(quintuple.s1 >= state_dims) or np.any(quintuple.s2 >= state_dims):
            raise ValueError("state indices out of bounds for q0")
        if not (0 <= quintuple.a1 < action_dim) or not (0 <= quintuple.a2 < action_dim):
            raise ValueError("action indices out of bounds for q0")


_validate_quintuples = validate_quintuples  # Backward-compatible alias


def run(
    params: NDArray,
    quintuples: Sequence[Quintuple],
    q0: NDArray,
    transition_reward_func: Callable | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    """Execute SARSA over a sequence of quintuples.

    Parameters
    ----------
    params : NDArray
        Flat parameter vector passed to the learning rule.
    quintuples : Sequence[Quintuple]
        Rollout transitions describing the trajectory to learn from.
    q0 : NDArray
        Initial Q-function prior to any updates.
    transition_reward_func : Callable or None, optional
        Optional callback ``(user_params, s1, a1, s2) -> tuple[NDArray, float]``.
        When omitted, SARSA uses each quintuple's observed ``r2`` directly without
        modifying the input data.

    Returns
    -------
    NDArray
        Trajectory of Q-functions, including the initial state (length ``T + 1``).
    NDArray
        Log-probabilities per timestep for ``quintuple.a1`` (shape ``(T, n_actions)``).
        Assuming consecutive on-policy SARSA transitions
        (``quintuples[t].(s1, a1) == quintuples[t - 1].(s2, a2)``), ``a_0`` is
        scored under ``Q_0`` and each ``a_t`` for ``t >= 1`` is scored under
        pre-update ``Q_{t - 1}`` so that ``logprob[t]`` never depends on ``a_t``
        through the preceding TD update.
    NDArray
        Temporal-difference errors per timestep (length ``T``).

    Raises
    ------
    AssertionError
        If ``transition_reward_func`` returns a next-state that differs from
        the quintuple's recorded ``s2``.
    ValueError
        If quintuples are empty, indices or rewards are invalid, or ``params``
        cannot be split into SARSA and user-defined blocks.
    """
    validate_quintuples(quintuples, q0)
    sarsa_params, user_params = split_params(params)
    T = len(quintuples)
    qs = np.zeros((T + 1, *q0.shape))
    error = np.zeros(T)
    q = qs[0] = q0
    q_prev = q
    logprob = np.zeros((T, q0.shape[-1]))
    for t in range(T):
        quintuple = quintuples[t]
        # Under on-policy SARSA, action a_t (for t >= 1) is also quintuples[t - 1].a2
        # and must be selected before Q_{t - 1} -> Q_t can be updated; score a_t
        # under pre-update Q_{t - 1} (and a_0 under Q_0) to preserve causality.
        logprob[t] = action_logprob(sarsa_params, q_prev[*quintuple.s1])
        if transition_reward_func is None:
            if not np.isfinite(quintuple.r2):
                raise ValueError(
                    "vanilla SARSA requires finite observed rewards in quintuple.r2"
                )
            qs[t + 1], error[t] = update(sarsa_params, quintuple, q)
        else:
            s2, r2 = transition_reward_func(
                user_params, quintuple.s1, quintuple.a1, quintuple.s2
            )
            assert np.all(quintuple.s2 == s2)
            if not np.isfinite(r2):
                raise ValueError("transition_reward_func must return a finite reward")
            quintuple_with_reward = replace(quintuple, r2=r2)
            qs[t + 1], error[t] = update(sarsa_params, quintuple_with_reward, q)
        q_prev = q
        q = qs[t + 1]
    return qs, logprob, error


def run_and_loss(
    params: NDArray,
    quintuples: Sequence[Quintuple],
    q0: NDArray,
    transition_reward_func: Callable | None = None,
) -> float:
    """Run SARSA and compute the mean cross-entropy loss."""
    actions = np.array([q.a1 for q in quintuples], dtype=np.int_)
    _, logprob, _ = run(params, quintuples, q0, transition_reward_func)
    assert len(logprob) == len(actions), f"{len(logprob)}, {len(actions)}"
    return float(cross_entropy(logprob, actions))


def run_and_loss_trainable(
    trainable_params: NDArray,
    static_params: Sequence[float | None],
    quintuples: Sequence[Quintuple],
    q0: NDArray,
    transition_reward_func: Callable | None = None,
    prior_logpdf: VectorLogPDF | None = None,
) -> float:
    """Evaluate loss (optionally MAP-penalized) in the reduced trainable subspace."""
    params = materialize_params(trainable_params, static_params)
    penalty = evaluate_prior_penalty(params, prior_logpdf, len(quintuples))
    if not np.isfinite(penalty):
        return penalty
    return run_and_loss(params, quintuples, q0, transition_reward_func) + penalty


def fit(
    quintuples: list,
    q0: NDArray,
    p0: NDArray,
    static_params: list | None = None,
    transition_reward_func: Callable | None = None,
    user_param_bounds: Sequence[Bound] = (),
    *,
    custom_param_bounds: Sequence[Bound] | None = None,
    fit_beta: bool = False,
    policy_beta: float = DEFAULT_POLICY_BETA,
    prior_logpdf: VectorLogPDF | None = None,
    n_starts: int = 1,
    seed: int | np.random.Generator | None = None,
) -> tuple[NDArray, float, NDArray, NDArray]:
    """Optimise SARSA parameters against observed quintuples.

    Parameters
    ----------
    quintuples : list of Quintuple
        Rollout transitions used for training.
    q0 : NDArray
        Initial Q-function prior to any updates.
    p0 : NDArray
        Initial guess for the full flat parameter vector.
    static_params : list[float | None] or None, optional
        Optional fixed parameter values matching the full parameter vector length.
        Explicit fixed values override the default beta hyperparameter handling and
        must satisfy the corresponding parameter bounds.
    transition_reward_func : Callable or None, optional
        Optional callback ``(user_params, s1, a1, s2) -> tuple[NDArray, float]``.
    user_param_bounds : Sequence[tuple[float | None, float | None]], optional
        Bounds applied to user-defined parameters appended after the SARSA block.
    custom_param_bounds : Sequence[tuple[float | None, float | None]] or None, optional
        Deprecated alias for ``user_param_bounds``.
    fit_beta : bool, optional
        If ``False`` (default), treat beta as a fixed policy hyperparameter.
        If ``True``, beta remains trainable unless fixed in ``static_params``.
    policy_beta : float, optional
        Fixed beta value in ``[EPS, MAX_BETA]`` used when ``fit_beta=False`` and
        ``static_params`` does not already provide a beta value.
    prior_logpdf : Callable[[NDArray], float] or None, optional
        Optional log-prior density ``log p(params)`` for MAP estimation
        (minimizes ``mean_cross_entropy - prior_logpdf(params) / len(quintuples)``).
    n_starts : int, optional
        Number of optimization starts (default ``1``). Start ``0`` is ``p0``;
        additional starts are Latin-hypercube stratified across trainable bounds.
    seed : int, numpy.random.Generator, or None, optional
        Random seed or generator for additional starts when ``n_starts > 1``.

    Returns
    -------
    NDArray
        Optimised parameter vector with static overrides applied.
    float
        Final objective value returned by the optimiser (mean cross-entropy for
        MLE, or ``mean_cross_entropy - prior_logpdf(params) / T`` for MAP).
    NDArray
        Trajectory of Q-functions over the rollout.
    NDArray
        Probability of each action per timestep derived from the fitted policy.
    """
    p0 = np.asarray(p0, dtype=float)
    if custom_param_bounds is not None:
        if len(user_param_bounds) != 0:
            raise ValueError(
                "Specify only one of user_param_bounds or custom_param_bounds"
            )
        warnings.warn(
            "`custom_param_bounds` is deprecated; use `user_param_bounds` instead.",
            FutureWarning,
            stacklevel=2,
        )
        user_param_bounds = custom_param_bounds
    user_param_bounds = tuple(user_param_bounds)

    expected_param_count = len(SARSA_PARAM_BOUNDS) + len(user_param_bounds)
    if len(p0) != expected_param_count:
        raise ValueError(
            "p0 length must match SARSA plus user-defined parameters; "
            f"got {len(p0)} and expected {expected_param_count}"
        )
    if transition_reward_func is None and len(p0) != len(SARSA_PARAM_BOUNDS):
        raise ValueError("user-defined parameters require transition_reward_func")

    resolved_static = resolve_static_params(
        static_params,
        len(p0),
        fit_beta=fit_beta,
        policy_beta=policy_beta,
    )
    validate_quintuples(quintuples, q0)

    params, loss = optimize_subspace(
        lambda x: run_and_loss(x, quintuples, q0, transition_reward_func),
        p0,
        resolved_static,
        SARSA_PARAM_BOUNDS + list(user_param_bounds),
        len(quintuples),
        eps=EPS,
        prior_logpdf=prior_logpdf,
        n_starts=n_starts,
        seed=seed,
        minimize_fn=optimize.minimize,
    )

    warn_if_sarsa_params_hit_bounds(
        params[: len(SARSA_PARAM_BOUNDS)],
        resolved_static[: len(SARSA_PARAM_BOUNDS)],
    )

    q_trajectory, logprob_trajectory, _ = run(
        params, quintuples, q0, transition_reward_func
    )
    return params, loss, q_trajectory, to_prob(logprob_trajectory)
