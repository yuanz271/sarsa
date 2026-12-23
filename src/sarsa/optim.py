# Author: Yuan Zhao <yuan.zhao@nih.gov>
# Affiliation: Machine Learning Core, NIMH
"""Reduced-subspace parameter validation and multi-start L-BFGS-B optimization."""

import logging
import warnings
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

from .priors import VectorLogPDF, evaluate_prior_penalty

logger = logging.getLogger(__name__)

Bound = tuple[float | None, float | None]


# ---------------------------------------------------------------------------
# Subspace packing and validation
# ---------------------------------------------------------------------------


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
    return np.array([p for p, s in zip(full_params, static) if s is None], dtype=float)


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
        raise ValueError("trainable_params length does not match free parameter slots")
    return full


def select_trainable_bounds(
    full_bounds: Sequence[Bound],
    static: Sequence[float | None],
) -> list[Bound]:
    """Extract bounds for trainable coordinates only."""
    if len(full_bounds) != len(static):
        raise ValueError(
            "full_bounds and static must have the same length; "
            f"got {len(full_bounds)} and {len(static)}"
        )
    return [bound for bound, s in zip(full_bounds, static) if s is None]


def validate_bounds(bounds: Sequence[Bound], *, label: str = "bounds") -> None:
    """Validate that box bounds are finite when given and ordered (lower <= upper)."""
    for i, (lower, upper) in enumerate(bounds):
        if lower is not None and not np.isfinite(lower):
            raise ValueError(f"{label}[{i}] lower bound must be finite; got {lower}")
        if upper is not None and not np.isfinite(upper):
            raise ValueError(f"{label}[{i}] upper bound must be finite; got {upper}")
        if lower is not None and upper is not None and lower > upper:
            raise ValueError(
                f"{label}[{i}] lower bound ({lower}) exceeds upper bound ({upper})"
            )


def validate_params_against_bounds(
    params: Sequence[float | None] | NDArray,
    bounds: Sequence[Bound],
    *,
    label: str = "p0",
    allow_none: bool = False,
) -> None:
    """Validate parameter values are finite and satisfy inclusive box bounds."""
    if len(params) != len(bounds):
        raise ValueError(
            f"{label} must match bounds length; got {len(params)} and {len(bounds)}"
        )
    for i, (raw_value, bound) in enumerate(zip(params, bounds)):
        if raw_value is None:
            if allow_none:
                continue
            raise ValueError(f"{label}[{i}] must be finite; got None")
        value = float(raw_value)
        lower, upper = bound
        if not np.isfinite(value):
            raise ValueError(f"{label}[{i}] must be finite; got {value}")
        if (lower is not None and value < lower) or (
            upper is not None and value > upper
        ):
            raise ValueError(f"{label}[{i}]={value} violates bounds {bound}")


def validate_fixed_params_against_bounds(
    static_params: Sequence[float | None],
    bounds: Sequence[Bound],
    *,
    label: str = "static_params",
) -> None:
    """Validate explicit fixed parameter values against inclusive box bounds."""
    validate_params_against_bounds(static_params, bounds, label=label, allow_none=True)


# ---------------------------------------------------------------------------
# Multi-start bounded subspace optimization
# ---------------------------------------------------------------------------


def _shrink_bounds_to_prior_support(
    trainable_p0: NDArray,
    trainable_bounds: Sequence[Bound],
    static_params: Sequence[float | None],
    prior_logpdf: VectorLogPDF | None,
    eps: float,
) -> list[Bound]:
    """Nudge finite endpoints inward when ``prior_logpdf`` evaluates to ``-inf``."""
    bounds = list(trainable_bounds)
    if prior_logpdf is None:
        return bounds

    adjusted: list[Bound] = []
    for j, (lower, upper) in enumerate(bounds):
        new_lower, new_upper = lower, upper
        if lower is not None:
            probe = trainable_p0.copy()
            probe[j] = lower
            lp = float(prior_logpdf(materialize_params(probe, static_params)))
            if np.isnan(lp):
                raise ValueError("prior_logpdf returned NaN")
            if lp == -np.inf:
                candidate = lower + max(eps, eps * abs(lower))
                if upper is None or candidate < upper:
                    new_lower = candidate
        if upper is not None:
            probe = trainable_p0.copy()
            probe[j] = upper
            lp = float(prior_logpdf(materialize_params(probe, static_params)))
            if np.isnan(lp):
                raise ValueError("prior_logpdf returned NaN")
            if lp == -np.inf:
                candidate = upper - max(eps, eps * abs(upper))
                if new_lower is None or candidate > new_lower:
                    new_upper = candidate
        adjusted.append((new_lower, new_upper))
    return adjusted


def _generate_start_points(
    trainable_p0: NDArray,
    trainable_bounds: Sequence[Bound],
    n_starts: int,
    rng: np.random.Generator,
    eps: float,
    static_params: Sequence[float | None],
    prior_logpdf: VectorLogPDF | None,
) -> list[NDArray]:
    """Generate ``n_starts`` starts: ``trainable_p0`` plus LHS stratified points."""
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
                margin = min(1e-3 * span, 1e-2) if span > 2.0 * eps else 0.0
                lo, hi = lower + margin, upper - margin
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

        if prior_logpdf is not None:
            for _ in range(10):
                if np.isfinite(
                    float(prior_logpdf(materialize_params(x, static_params)))
                ):
                    break
                x = 0.5 * (x + trainable_p0)
            else:
                # Guarantee every start lies inside finite prior support.
                x = trainable_p0.copy()
        starts.append(x)
    return starts


def _select_best_result(
    results: Sequence[optimize.OptimizeResult],
) -> optimize.OptimizeResult:
    """Select the lowest finite-loss result (preferring converged runs on ties)."""

    def _sort_key(res: optimize.OptimizeResult) -> tuple[int, float, int]:
        fun = float(res.fun)
        finite = np.isfinite(fun)
        return (
            0 if finite else 1,
            fun if finite else float("inf"),
            0 if res.success else 1,
        )

    return min(results, key=_sort_key)


def optimize_subspace(
    loss_fn: Callable[[NDArray], float],
    full_p0: NDArray,
    static_params: Sequence[float | None],
    full_bounds: Sequence[Bound],
    n_trials: int,
    *,
    eps: float,
    prior_logpdf: VectorLogPDF | None = None,
    n_starts: int = 1,
    seed: int | np.random.Generator | None = None,
    minimize_fn: Callable = optimize.minimize,
) -> tuple[NDArray, float]:
    """Validate and optimize ``loss_fn`` over the free coordinates of ``full_p0``.

    Returns the reconstructed full parameter vector and the final objective value.
    """
    if n_starts < 1:
        raise ValueError(f"n_starts must be >= 1; got {n_starts}")

    validate_bounds(full_bounds, label="bounds")
    validate_fixed_params_against_bounds(static_params, full_bounds)
    merged_p0 = merge(full_p0, static_params)
    trainable_p0 = select_trainable_params(merged_p0, static_params)
    trainable_bounds = select_trainable_bounds(full_bounds, static_params)
    validate_params_against_bounds(trainable_p0, trainable_bounds, label="p0")

    if prior_logpdf is not None:
        init_lp = float(prior_logpdf(merged_p0))
        if not np.isfinite(init_lp):
            raise ValueError(
                f"p0 must lie inside finite prior support; got prior_logpdf={init_lp}"
            )

    if len(trainable_p0) == 0:
        penalty = evaluate_prior_penalty(merged_p0, prior_logpdf, n_trials)
        loss = float(loss_fn(merged_p0) + penalty)
        logger.info("Optimizer skipped: all parameters fixed")
        return merged_p0, loss

    opt_bounds = _shrink_bounds_to_prior_support(
        trainable_p0, trainable_bounds, static_params, prior_logpdf, eps
    )
    rng = np.random.default_rng(seed)
    starts = _generate_start_points(
        trainable_p0, opt_bounds, n_starts, rng, eps, static_params, prior_logpdf
    )

    def _objective(trainable_x: NDArray) -> float:
        full_x = materialize_params(trainable_x, static_params)
        penalty = evaluate_prior_penalty(full_x, prior_logpdf, n_trials)
        if not np.isfinite(penalty):
            return penalty
        return float(loss_fn(full_x)) + penalty

    results = [
        minimize_fn(
            _objective,
            x0=start,
            args=(),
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
            stacklevel=3,
        )
    return params, loss
