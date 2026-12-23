# Author: Yuan Zhao <yuan.zhao@nih.gov>
# Affiliation: Machine Learning Core, NIMH
"""
SARSA

This implementation is designed to be independent from the interpretation of state and action.
It uses a composite state and a flat action representation:

- state: a length-``k`` integer NumPy array of discrete state-factor indices,
  one entry per state factor
- action: a single discrete integer action index into the action axis

Equivalently, ``Q`` has shape ``(*state_dims, n_actions)``.

The flat parameter vector is the concatenation of two blocks:

- ``sarsa_params`` -- parameters interpreted by the vanilla SARSA kernel
- ``user_params`` -- user-defined extension parameters consumed by callbacks

The canonical SARSA parameter order is:

- ``sarsa_params[ParamIndex.alpha]`` -- **alpha** (learning rate)
- ``sarsa_params[ParamIndex.beta]`` -- **beta** (inverse temperature for the softmax policy)
- ``sarsa_params[ParamIndex.gamma]`` -- **gamma** (discount / decay factor)

This split isolates user-defined extension state from the vanilla kernel; it
does not change the canonical ``alpha``, ``beta``, ``gamma`` semantics of SARSA
itself.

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
from scipy.special import betaln, gammaln, log_softmax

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
SARSA_PARAM_BOUNDS = [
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
    sarsa_params = np.asarray(sarsa_params, dtype=float)
    user_params = np.asarray(user_params, dtype=float)
    if sarsa_params.ndim != 1 or user_params.ndim != 1:
        raise ValueError("parameter blocks must be one-dimensional")
    if len(sarsa_params) != len(SARSA_PARAM_BOUNDS):
        raise ValueError(
            "sarsa_params must match canonical SARSA parameter count; "
            f"got {len(sarsa_params)} and expected {len(SARSA_PARAM_BOUNDS)}"
        )
    return np.concatenate((sarsa_params, user_params))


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
    params = np.asarray(params, dtype=float)
    if params.ndim != 1:
        raise ValueError("params must be one-dimensional")
    sarsa_param_count = len(SARSA_PARAM_BOUNDS)
    if len(params) < sarsa_param_count:
        raise ValueError(
            "params must include the full SARSA parameter block; "
            f"got {len(params)} and expected at least {sarsa_param_count}"
        )
    return params[:sarsa_param_count].copy(), params[sarsa_param_count:].copy()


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
    """Convert log-probabilities into probabilities.

    Parameters
    ----------
    p : NDArray
        Log-probabilities over the action set.

    Returns
    -------
    NDArray
        Probability distribution matching ``p``.
    """
    return np.exp(p)


def cross_entropy(inputs: NDArray, targets: NDArray) -> np.floating:
    """Compute cross-entropy loss against observed actions.

    Parameters
    ----------
    inputs : NDArray
        Log-probabilities predicted for each action.
    targets : NDArray
        Indices of the actions actually taken.

    Returns
    -------
    float
        Mean negative log-likelihood of the target actions.
    """
    ce = np.take_along_axis(inputs, np.expand_dims(targets, axis=1), axis=1)
    return -np.mean(ce)


def merge(params: NDArray, static: Sequence[float | None]) -> NDArray:
    """Combine full-length parameters with optional fixed values.

    Parameters
    ----------
    params : NDArray
        Full parameter vector whose entries may be overwritten by ``static``.
    static : Sequence[float | None]
        Fixed values for each parameter position; ``None`` keeps the corresponding
        value from ``params``.

    Returns
    -------
    NDArray
        Parameter vector with static overrides applied.

    Raises
    ------
    ValueError
        If ``params`` and ``static`` lengths differ.
    """
    if len(params) != len(static):
        raise ValueError(
            "params and static must have the same length; "
            f"got {len(params)} and {len(static)}"
        )
    return np.array(
        [p if s is None else s for p, s in zip(params, static)], dtype=float
    )


def select_trainable_params(
    full_params: Sequence[float] | NDArray,
    static: Sequence[float | None],
) -> NDArray:
    """Extract the trainable coordinates from a full parameter vector."""
    full_params = np.asarray(full_params, dtype=float)
    if full_params.ndim != 1:
        raise ValueError("full_params must be one-dimensional")
    if len(full_params) != len(static):
        raise ValueError(
            "full_params and static must have the same length; "
            f"got {len(full_params)} and {len(static)}"
        )
    return np.array(
        [p for p, s in zip(full_params, static) if s is None], dtype=float
    )


def materialize_params(
    trainable_params: Sequence[float] | NDArray,
    static: Sequence[float | None],
) -> NDArray:
    """Reconstruct the full parameter vector from trainable coordinates."""
    trainable_params = np.asarray(trainable_params, dtype=float)
    if trainable_params.ndim != 1:
        raise ValueError("trainable_params must be one-dimensional")

    full = np.empty(len(static), dtype=float)
    j = 0
    for i, s in enumerate(static):
        if s is None:
            if j >= len(trainable_params):
                raise ValueError(
                    "trainable_params length does not match free parameter slots"
                )
            full[i] = trainable_params[j]
            j += 1
        else:
            full[i] = float(s)
    if j != len(trainable_params):
        raise ValueError(
            "trainable_params length does not match free parameter slots"
        )
    return full


def select_trainable_bounds(
    full_bounds: Sequence[tuple[float | None, float | None]],
    static: Sequence[float | None],
) -> list[tuple[float | None, float | None]]:
    """Extract bounds for trainable coordinates only."""
    if len(full_bounds) != len(static):
        raise ValueError(
            "full_bounds and static must have the same length; "
            f"got {len(full_bounds)} and {len(static)}"
        )
    return [bound for bound, s in zip(full_bounds, static) if s is None]


def resolve_static_params(
    static_params: Sequence[float | None] | None,
    param_count: int,
    *,
    fit_beta: bool,
    policy_beta: float,
) -> list[float | None]:
    """Resolve fixed parameters, including the default beta hyperparameter."""
    if static_params is None:
        resolved = [None] * param_count
    else:
        resolved = list(static_params)
    if len(resolved) != param_count:
        raise ValueError(
            "static_params must match p0 length; "
            f"got {len(resolved)} and {param_count}"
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


def validate_bounds(
    bounds: Sequence[tuple[float | None, float | None]],
    *,
    label: str = "bounds",
) -> None:
    """Validate that box bounds are finite when given and ordered (lower <= upper)."""
    for i, bound in enumerate(bounds):
        lower, upper = bound
        if lower is not None and not np.isfinite(lower):
            raise ValueError(f"{label}[{i}] lower bound must be finite; got {lower}")
        if upper is not None and not np.isfinite(upper):
            raise ValueError(f"{label}[{i}] upper bound must be finite; got {upper}")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(
                f"{label}[{i}] lower bound ({lower}) exceeds upper bound ({upper})"
            )


def validate_params_against_bounds(
    params: Sequence[float] | NDArray,
    bounds: Sequence[tuple[float | None, float | None]],
    *,
    label: str = "p0",
) -> None:
    """Validate parameter values are finite and satisfy inclusive box bounds."""
    if len(params) != len(bounds):
        raise ValueError(
            f"{label} must match bounds length; got {len(params)} and {len(bounds)}"
        )
    for i, (value, bound) in enumerate(zip(params, bounds)):
        value = float(value)
        lower, upper = bound
        if not np.isfinite(value):
            raise ValueError(f"{label}[{i}] must be finite; got {value}")
        if (lower is not None and value < lower) or (
            upper is not None and value > upper
        ):
            raise ValueError(f"{label}[{i}]={value} violates bounds {bound}")


def validate_fixed_params_against_bounds(
    static_params: Sequence[float | None],
    bounds: Sequence[tuple[float | None, float | None]],
    *,
    label: str = "static_params",
) -> None:
    """Validate explicit fixed parameter values against inclusive box bounds."""
    if len(static_params) != len(bounds):
        raise ValueError(
            f"{label} must match bounds length; got {len(static_params)} and {len(bounds)}"
        )
    for i, (value, bound) in enumerate(zip(static_params, bounds)):
        if value is None:
            continue
        value = float(value)
        lower, upper = bound
        if not np.isfinite(value):
            raise ValueError(f"{label}[{i}] must be finite; got {value}")
        if (lower is not None and value < lower) or (upper is not None and value > upper):
            raise ValueError(f"{label}[{i}]={value} violates bounds {bound}")


def warn_if_sarsa_params_hit_bounds(
    sarsa_params: Sequence[float] | NDArray,
    static_sarsa_params: Sequence[float | None],
) -> None:
    """Warn when optimized canonical SARSA parameters land on active bounds.

    This warning is intended as a light identifiability / conditioning signal for
    fitted canonical SARSA parameters only. Explicitly fixed parameters are ignored.
    """
    sarsa_params = np.asarray(sarsa_params, dtype=float)
    if sarsa_params.ndim != 1:
        raise ValueError("sarsa_params must be one-dimensional")
    if len(sarsa_params) != len(SARSA_PARAM_BOUNDS):
        raise ValueError(
            "sarsa_params must match canonical SARSA parameter count; "
            f"got {len(sarsa_params)} and expected {len(SARSA_PARAM_BOUNDS)}"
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
        value = float(sarsa_params[i])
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


def update(sarsa_params: NDArray, quintuple: Quintuple, q: NDArray) -> tuple[NDArray, float]:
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
    # consequent reward transitioning from s1 to s2
    alpha = float(sarsa_params[ParamIndex.alpha])
    gamma = float(sarsa_params[ParamIndex.gamma])
    q_new = np.array(q, dtype=float, copy=True)
    s1 = quintuple.s1
    a1 = quintuple.a1
    s2 = quintuple.s2
    a2 = quintuple.a2
    r = quintuple.r2

    q1 = float(q_new[*s1, a1])
    target = float(r) + gamma * float(q_new[*s2, a2])
    error = target - q1  # TD error

    # Convex combination avoids catastrophic cancellation at alpha == 1.
    q_new[*s1, a1] = (1.0 - alpha) * q1 + alpha * target
    return q_new, error


def _validate_quintuples(quintuples: Sequence[Quintuple], q0: NDArray) -> None:
    """Validate quintuples and Q-table compatibility.

    Parameters
    ----------
    quintuples : Sequence[Quintuple]
        Rollout transitions describing the trajectory to learn from.
    q0 : NDArray
        Initial Q-function prior to any updates.

    Raises
    ------
    ValueError
        If quintuples are empty, state/action indices are not integer arrays,
        or indices fall outside the bounds of ``q0``.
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
        Optional callback with signature
        ``(user_params, s1, a1, s2) -> tuple[NDArray, float]``.
        When omitted, SARSA uses each quintuple's observed ``r2`` directly without
        modifying the input data. When provided, the callback may recompute the reward
        from the user-defined parameter block (and must return the recorded next-state
        ``s2``).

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
        If quintuples are empty, indices are incompatible with ``q0``, vanilla mode
        is asked to consume non-finite observed rewards, or ``params`` cannot be split
        into SARSA and user-defined blocks.
    """
    _validate_quintuples(quintuples, q0)
    sarsa_params, user_params = split_params(params)
    T = len(quintuples)
    qs = np.zeros((T + 1,) + q0.shape)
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
                user_params,
                quintuple.s1,
                quintuple.a1,
                quintuple.s2,
            )  # calculate stepwise net reward on the fly for user-defined extension parameters
            assert np.all(quintuple.s2 == s2)
            if not np.isfinite(r2):
                raise ValueError(
                    "transition_reward_func must return a finite reward"
                )
            # Reward depends on user-defined parameters; recompute each run while
            # avoiding in-place mutation so callers can safely reuse the original
            # quintuples.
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
    """Run SARSA and compute the cross-entropy loss.

    Parameters
    ----------
    params : NDArray
        Full flat parameter vector.
    quintuples : Sequence[Quintuple]
        Rollout transitions describing the trajectory to learn from.
    q0 : NDArray
        Initial Q-function prior to any updates.
    transition_reward_func : Callable or None, optional
        Optional reward recomputation callback operating on ``user_params``.
        When omitted, the loss is computed using observed rewards already stored
        in ``quintuples``.

    Returns
    -------
    float
        Mean cross-entropy loss between predicted and taken actions.
    """
    actions = np.array([q.a1 for q in quintuples], dtype=np.int_)
    _, logprob, _ = run(params, quintuples, q0, transition_reward_func)
    assert len(logprob) == len(actions), f"{len(logprob)}, {len(actions)}"
    ce = cross_entropy(logprob, actions)
    return float(ce)


def beta_logpdf(a: float, b: float) -> Callable[[float], float]:
    """Build an exact normalized Beta(a, b) scalar log-density function.

    Parameters
    ----------
    a, b : float
        Strictly positive Beta shape parameters. Choosing ``a > 1`` and ``b > 1``
        creates a log-barrier at both ``0`` and ``1``; ``a = 1, b > 1`` allows
        ``0`` while barring ``1``.
    """
    a = float(a)
    b = float(b)
    if not np.isfinite(a) or not np.isfinite(b) or a <= 0.0 or b <= 0.0:
        raise ValueError(f"Beta shape parameters must be finite and > 0; got ({a}, {b})")
    norm = float(betaln(a, b))

    def _logpdf(x: float) -> float:
        x = float(x)
        if not np.isfinite(x) or x < 0.0 or x > 1.0:
            return -np.inf
        t1 = 0.0 if a == 1.0 else (-np.inf if x == 0.0 else (a - 1.0) * float(np.log(x)))
        t2 = (
            0.0
            if b == 1.0
            else (-np.inf if x == 1.0 else (b - 1.0) * float(np.log1p(-x)))
        )
        return t1 + t2 - norm

    return _logpdf


def gamma_logpdf(shape: float, scale: float) -> Callable[[float], float]:
    """Build an exact normalized Gamma(shape, scale) scalar log-density function.

    Parameters
    ----------
    shape, scale : float
        Strictly positive Gamma shape ``k`` and scale ``theta`` parameters.
        Choosing ``shape > 1`` creates a log-barrier at ``0`` and an exponential
        tail penalty as ``x -> +inf``.
    """
    shape = float(shape)
    scale = float(scale)
    if not np.isfinite(shape) or not np.isfinite(scale) or shape <= 0.0 or scale <= 0.0:
        raise ValueError(
            f"Gamma shape and scale must be finite and > 0; got ({shape}, {scale})"
        )
    norm = shape * float(np.log(scale)) + float(gammaln(shape))

    def _logpdf(x: float) -> float:
        x = float(x)
        if not np.isfinite(x) or x < 0.0:
            return -np.inf
        t1 = (
            0.0
            if shape == 1.0
            else (-np.inf if x == 0.0 else (shape - 1.0) * float(np.log(x)))
        )
        return t1 - x / scale - norm

    return _logpdf


def normal_logpdf(mean: float = 0.0, std: float = 1.0) -> Callable[[float], float]:
    """Build an exact normalized Normal(mean, std) scalar log-density function."""
    mean = float(mean)
    std = float(std)
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
        raise ValueError(
            f"Normal mean must be finite and std must be finite and > 0; got ({mean}, {std})"
        )
    norm = float(np.log(std * np.sqrt(2.0 * np.pi)))

    def _logpdf(x: float) -> float:
        x = float(x)
        if not np.isfinite(x):
            return -np.inf
        z = (x - mean) / std
        return -0.5 * z * z - norm

    return _logpdf


def make_sarsa_prior(
    *,
    alpha_prior: Callable[[float], float] | None = beta_logpdf(1.1, 1.1),
    beta_prior: Callable[[float], float] | None = None,
    gamma_prior: Callable[[float], float] | None = beta_logpdf(1.1, 1.1),
    user_priors: Sequence[Callable[[float], float] | None] = (),
) -> Callable[[NDArray], float]:
    """Compose per-parameter scalar log-pdfs into a flat-vector ``prior_logpdf``.

    Defaults apply weakly informative priors on the canonical learning parameters:
    ``alpha ~ Beta(1.1, 1.1)`` and ``gamma ~ Beta(1.1, 1.1)`` (barring ``0`` and
    ``1``), leaving ``beta`` flat because ``fit_beta=False`` by default. Pass
    ``beta_prior=gamma_logpdf(...)`` when fitting ``beta``.
    """
    per_param: tuple[Callable[[float], float] | None, ...] = (
        alpha_prior,
        beta_prior,
        gamma_prior,
        *user_priors,
    )

    def _prior_logpdf(params: NDArray) -> float:
        params_arr = np.asarray(params, dtype=float)
        if params_arr.ndim != 1 or len(params_arr) != len(per_param):
            raise ValueError(
                "params length must match prior specification; "
                f"got {len(params_arr)} and expected {len(per_param)}"
            )
        total = 0.0
        for val, fn in zip(params_arr, per_param):
            if fn is None:
                continue
            lp = float(fn(float(val)))
            if lp == -np.inf:
                return -np.inf
            total += lp
        return total

    return _prior_logpdf


def _evaluate_prior_penalty(
    params: NDArray,
    prior_logpdf: Callable[[NDArray], float] | None,
    n_trials: int,
) -> float:
    """Return ``-prior_logpdf(params) / n_trials``, or ``0.0`` when no prior is set."""
    if prior_logpdf is None:
        return 0.0
    lp = float(prior_logpdf(params))
    if np.isnan(lp):
        raise ValueError("prior_logpdf returned NaN")
    if lp == -np.inf:
        return float(np.inf)
    if not np.isfinite(lp):
        raise ValueError(f"prior_logpdf must return a finite value or -inf; got {lp}")
    return -lp / float(n_trials)


def _shrink_bounds_to_prior_support(
    trainable_p0: NDArray,
    trainable_bounds: Sequence[tuple[float | None, float | None]],
    static_params: Sequence[float | None],
    prior_logpdf: Callable[[NDArray], float] | None,
) -> list[tuple[float | None, float | None]]:
    """Nudge finite box endpoints inward by ``EPS`` if they fall outside prior support.

    Prevents ``L-BFGS-B`` finite-difference evaluations at hard box edges from
    hitting ``+inf`` (e.g. ``Beta(a>1, b>1)`` at ``1.0`` or ``Gamma(k>1)`` at ``0.0``).
    """
    bounds = list(trainable_bounds)
    if prior_logpdf is None:
        return bounds

    adjusted: list[tuple[float | None, float | None]] = []
    for j, (lower, upper) in enumerate(bounds):
        new_lower, new_upper = lower, upper
        if lower is not None:
            probe = trainable_p0.copy()
            probe[j] = lower
            if not np.isfinite(float(prior_logpdf(materialize_params(probe, static_params)))):
                candidate = lower + EPS
                if upper is None or candidate < upper:
                    new_lower = candidate
        if upper is not None:
            probe = trainable_p0.copy()
            probe[j] = upper
            if not np.isfinite(float(prior_logpdf(materialize_params(probe, static_params)))):
                candidate = upper - EPS
                if new_lower is None or candidate > new_lower:
                    new_upper = candidate
        adjusted.append((new_lower, new_upper))
    return adjusted


def _generate_start_points(
    trainable_p0: NDArray,
    trainable_bounds: Sequence[tuple[float | None, float | None]],
    n_starts: int,
    rng: np.random.Generator,
    static_params: Sequence[float | None] | None = None,
    prior_logpdf: Callable[[NDArray], float] | None = None,
) -> list[NDArray]:
    """Generate ``n_starts`` initial points with ``trainable_p0`` first.

    Additional starts use Latin-hypercube stratification across each trainable
    coordinate so multi-start runs cover low, mid, and high regimes without
    clumping.
    """
    starts: list[NDArray] = [trainable_p0.copy()]
    extra = n_starts - 1
    if extra <= 0:
        return starts

    dim = len(trainable_p0)
    strata = np.empty((extra, dim), dtype=float)
    for j in range(dim):
        perm = rng.permutation(extra)
        strata[:, j] = (perm + rng.random(extra)) / float(extra)

    for k in range(extra):
        x = np.empty(dim, dtype=float)
        for j, (lower, upper) in enumerate(trainable_bounds):
            u = float(strata[k, j])
            if lower is not None and upper is not None:
                span = upper - lower
                margin = min(1e-3 * span, 1e-2) if span > 2.0 * EPS else 0.0
                lo = lower + margin
                hi = upper - margin
                x[j] = lo + u * (hi - lo)
            elif lower is not None:
                scale = max(abs(float(trainable_p0[j]) - lower), 1.0)
                x[j] = lower + scale * float(np.exp(-1.5 + 3.0 * u))
            elif upper is not None:
                scale = max(abs(upper - float(trainable_p0[j])), 1.0)
                x[j] = upper - scale * float(np.exp(-1.5 + 3.0 * u))
            else:
                scale = max(abs(float(trainable_p0[j])), 1.0)
                x[j] = float(trainable_p0[j]) + scale * (-2.0 + 4.0 * u)

        if prior_logpdf is not None and static_params is not None:
            # Ensure generated start lies inside prior support; pull toward p0 if not.
            for _ in range(10):
                lp = float(prior_logpdf(materialize_params(x, static_params)))
                if np.isfinite(lp):
                    break
                x = 0.5 * (x + trainable_p0)
        starts.append(x)
    return starts


def _select_best_result(results: Sequence[optimize.OptimizeResult]) -> optimize.OptimizeResult:
    """Select the lowest finite-loss result (preferring converged runs on ties)."""

    def _sort_key(res: optimize.OptimizeResult) -> tuple[int, float, int]:
        fun = float(res.fun)
        is_nonfinite = 0 if np.isfinite(fun) else 1
        return (is_nonfinite, fun if np.isfinite(fun) else float("inf"), 0 if res.success else 1)

    return min(results, key=_sort_key)


def run_and_loss_trainable(
    trainable_params: NDArray,
    static_params: Sequence[float | None],
    quintuples: Sequence[Quintuple],
    q0: NDArray,
    transition_reward_func: Callable | None = None,
    prior_logpdf: Callable[[NDArray], float] | None = None,
) -> float:
    """Evaluate loss (optionally MAP-penalized) in the reduced trainable subspace."""
    params = materialize_params(trainable_params, static_params)
    penalty = _evaluate_prior_penalty(params, prior_logpdf, len(quintuples))
    if not np.isfinite(penalty):
        return penalty
    return run_and_loss(params, quintuples, q0, transition_reward_func) + penalty


def fit(
    quintuples: list,
    q0: NDArray,
    p0: NDArray,
    static_params: list | None = None,
    transition_reward_func: Callable | None = None,
    user_param_bounds: Sequence[tuple[float | None, float | None]] = (),
    *,
    custom_param_bounds: Sequence[tuple[float | None, float | None]] | None = None,
    fit_beta: bool = False,
    policy_beta: float = DEFAULT_POLICY_BETA,
    prior_logpdf: Callable[[NDArray], float] | None = None,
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
        Optional callback with signature
        ``(user_params, s1, a1, s2) -> tuple[NDArray, float]``.
        When omitted, SARSA fits vanilla dynamics using observed rewards stored
        in ``quintuples``. When provided, the callback may recompute rewards from
        the user-defined parameter block.
    user_param_bounds : Sequence[tuple[float | None, float | None]], optional
        Bounds applied to user-defined parameters appended after the SARSA-owned
        parameter block. Leave empty for vanilla SARSA.
    custom_param_bounds : Sequence[tuple[float | None, float | None]] or None, optional
        Deprecated alias for ``user_param_bounds``. Kept temporarily for
        compatibility with the pre-refactor API.
    fit_beta : bool, optional
        If ``False`` (default), treat beta as a fixed policy hyperparameter.
        If ``True``, beta remains a trainable parameter unless explicitly fixed in
        ``static_params``.
    policy_beta : float, optional
        Fixed beta value in ``[EPS, MAX_BETA]`` used when ``fit_beta=False`` and
        ``static_params`` does not already provide a beta value.
    prior_logpdf : Callable[[NDArray], float] or None, optional
        Optional log-prior density ``log p(params)`` evaluated on the full flat
        parameter vector for MAP estimation. When provided, the optimizer minimizes
        ``mean_cross_entropy - prior_logpdf(params) / len(quintuples)``. See
        :func:`make_sarsa_prior`, :func:`beta_logpdf`, :func:`gamma_logpdf`, and
        :func:`normal_logpdf`.
    n_starts : int, optional
        Number of optimization starts (default ``1``). Start ``0`` is always ``p0``;
        additional starts are stratified across the trainable parameter bounds to
        reduce the risk of stopping in an inferior edge local minimum.
    seed : int, numpy.random.Generator, or None, optional
        Random seed or generator used to sample additional starts when
        ``n_starts > 1``.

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

    Raises
    ------
    AssertionError
        Propagated from :func:`run` if the reward callback returns an
        inconsistent next-state, or if logprob/action lengths mismatch.
    ValueError
        If quintuples are empty, indices are incompatible with ``q0``, parameter lengths
        are inconsistent, explicit fixed parameters or trainable ``p0`` violate bounds,
        ``policy_beta`` is invalid, ``n_starts < 1``, ``p0`` lies outside prior support,
        or user-defined parameters are requested without a reward callback.

    Notes
    -----
    A ``RuntimeWarning`` is emitted if the selected optimizer run fails to
    converge. A ``UserWarning`` is emitted when trainable canonical SARSA
    parameters land on active bounds, since this often indicates weak
    identifiability or conditioning issues.
    """
    p0 = np.asarray(p0, dtype=float)
    if n_starts < 1:
        raise ValueError(f"n_starts must be >= 1; got {n_starts}")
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

    static_params = resolve_static_params(
        static_params,
        len(p0),
        fit_beta=fit_beta,
        policy_beta=policy_beta,
    )

    _validate_quintuples(quintuples, q0)
    full_bounds = SARSA_PARAM_BOUNDS + list(user_param_bounds)
    validate_bounds(full_bounds, label="bounds")
    validate_fixed_params_against_bounds(static_params, full_bounds)
    full_p0 = merge(p0, static_params)
    trainable_p0 = select_trainable_params(full_p0, static_params)
    trainable_bounds = select_trainable_bounds(full_bounds, static_params)
    validate_params_against_bounds(trainable_p0, trainable_bounds, label="p0")

    if prior_logpdf is not None:
        init_lp = float(prior_logpdf(full_p0))
        if not np.isfinite(init_lp):
            raise ValueError(
                f"p0 must lie inside finite prior support; got prior_logpdf={init_lp}"
            )

    if len(trainable_p0) == 0:
        params = full_p0
        penalty = _evaluate_prior_penalty(params, prior_logpdf, len(quintuples))
        loss = float(run_and_loss(params, quintuples, q0, transition_reward_func) + penalty)
        logger.info("Optimizer skipped: all parameters fixed")
    else:
        opt_bounds = _shrink_bounds_to_prior_support(
            trainable_p0, trainable_bounds, static_params, prior_logpdf
        )
        rng = np.random.default_rng(seed)
        starts = _generate_start_points(
            trainable_p0, opt_bounds, n_starts, rng, static_params, prior_logpdf
        )
        opt_args = (
            (static_params, quintuples, q0, transition_reward_func)
            if prior_logpdf is None
            else (static_params, quintuples, q0, transition_reward_func, prior_logpdf)
        )
        results = [
            optimize.minimize(
                run_and_loss_trainable,
                x0=start,
                args=opt_args,
                bounds=opt_bounds,
                method="L-BFGS-B",
            )
            for start in starts
        ]
        res = _select_best_result(results)

        loss = float(res.fun)
        params = materialize_params(res.x, static_params)
        logger.info(
            "Optimizer finished (%d start(s)): success=%s, message=%s",
            len(starts),
            res.success,
            res.message,
        )
        if not res.success:
            warnings.warn(
                f"Optimizer did not converge: {res.message}",
                RuntimeWarning,
                stacklevel=2,
            )

    warn_if_sarsa_params_hit_bounds(
        params[: len(SARSA_PARAM_BOUNDS)],
        static_params[: len(SARSA_PARAM_BOUNDS)],
    )

    q_trajectory, logprob_trajectory, error = run(
        params, quintuples, q0, transition_reward_func
    )

    action_prob = to_prob(logprob_trajectory)

    return params, loss, q_trajectory, action_prob
