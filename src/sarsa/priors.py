# Author: Yuan Zhao <yuan.zhao@nih.gov>
# Affiliation: Machine Learning Core, NIMH
"""Normalized scalar log-prior builders and flat-vector composition for MAP fitting."""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import betaln, gammaln

ScalarLogPDF = Callable[[float], float]
VectorLogPDF = Callable[[NDArray], float]


def beta_logpdf(a: float, b: float) -> ScalarLogPDF:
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
        raise ValueError(
            f"Beta shape parameters must be finite and > 0; got ({a}, {b})"
        )
    norm = float(betaln(a, b))

    def _logpdf(x: float) -> float:
        x = float(x)
        if not np.isfinite(x) or x < 0.0 or x > 1.0:
            return -np.inf
        t1 = (
            0.0 if a == 1.0 else (-np.inf if x == 0.0 else (a - 1.0) * float(np.log(x)))
        )
        t2 = (
            0.0
            if b == 1.0
            else (-np.inf if x == 1.0 else (b - 1.0) * float(np.log1p(-x)))
        )
        return t1 + t2 - norm

    return _logpdf


def gamma_logpdf(shape: float, scale: float) -> ScalarLogPDF:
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


def normal_logpdf(mean: float = 0.0, std: float = 1.0) -> ScalarLogPDF:
    """Build an exact normalized Normal(mean, std) scalar log-density function."""
    mean = float(mean)
    std = float(std)
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0.0:
        raise ValueError(
            "Normal mean must be finite and std must be finite and > 0; "
            f"got ({mean}, {std})"
        )
    norm = float(np.log(std * np.sqrt(2.0 * np.pi)))

    def _logpdf(x: float) -> float:
        x = float(x)
        if not np.isfinite(x):
            return -np.inf
        z = (x - mean) / std
        return -0.5 * z * z - norm

    return _logpdf


DEFAULT_ALPHA_PRIOR: ScalarLogPDF = beta_logpdf(1.1, 1.1)
DEFAULT_GAMMA_PRIOR: ScalarLogPDF = beta_logpdf(1.1, 1.1)


def compose_priors(
    per_param: Sequence[ScalarLogPDF | None],
    *,
    label: str = "params",
) -> VectorLogPDF:
    """Combine independent per-coordinate scalar log-pdfs into one vector log-pdf."""
    priors = tuple(per_param)

    def _prior_logpdf(params: NDArray) -> float:
        vec = np.asarray(params, dtype=float)
        if vec.ndim != 1 or len(vec) != len(priors):
            raise ValueError(
                f"{label} length must match prior specification; "
                f"got {len(vec)} and expected {len(priors)}"
            )
        total = 0.0
        for val, fn in zip(vec, priors):
            if fn is None:
                continue
            lp = float(fn(float(val)))
            if np.isnan(lp):
                return float(np.nan)
            if lp == -np.inf:
                return -np.inf
            total += lp
        return total

    return _prior_logpdf


def make_sarsa_prior(
    *,
    alpha_prior: ScalarLogPDF | None = DEFAULT_ALPHA_PRIOR,
    beta_prior: ScalarLogPDF | None = None,
    gamma_prior: ScalarLogPDF | None = DEFAULT_GAMMA_PRIOR,
    user_priors: Sequence[ScalarLogPDF | None] = (),
) -> VectorLogPDF:
    """Compose per-parameter scalar log-pdfs into a flat-vector ``prior_logpdf``.

    Defaults apply weakly informative priors on the canonical learning parameters:
    ``alpha ~ Beta(1.1, 1.1)`` and ``gamma ~ Beta(1.1, 1.1)`` (barring ``0`` and
    ``1``), leaving ``beta`` flat because ``fit_beta=False`` by default. Pass
    ``beta_prior=gamma_logpdf(...)`` when fitting ``beta``.
    """
    return compose_priors((alpha_prior, beta_prior, gamma_prior, *user_priors))


def evaluate_prior_penalty(
    params: NDArray,
    prior_logpdf: VectorLogPDF | None,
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
