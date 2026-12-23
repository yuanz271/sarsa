# Author: Yuan Zhao <yuan.zhao@nih.gov>
# Affiliation: Machine Learning Core, NIMH
"""
Multi-session pooled SARSA fitting for a single subject.

This module fits several sessions of one subject jointly so that a chosen
subset of parameters (``alpha``, ``beta``, ``gamma``, and/or user-defined
parameters) is **shared** across sessions (one point estimate), while the
remaining parameters stay **session-specific** (one estimate per session).

Design summary (see ``spec/02_multisession_pooling.md``):

- A subject is an ordered ``list[Session]`` where ``Session = list[Quintuple]``.
- A length-``P`` boolean ``share_mask`` (``P = 3 + n_user_params``) marks each
  base parameter shared (``True``) or session-specific (``False``).
- The optimizer vector is ``[shared] + [per-session specific] * n_sessions``.
- ``Q`` is threaded across sessions in order; at each gap a fixed rule is
  applied (``carry`` / ``decay`` / ``reset``). No quintuple straddles a gap, so
  no TD update happens across the boundary.
- ``gap_decay`` is always a fixed constant in ``[0, 1]`` and is never estimated.
- The objective is one pooled cross-entropy over all stacked trials.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

from .optim import Bound, optimize_subspace
from .priors import (
    DEFAULT_ALPHA_PRIOR,
    DEFAULT_GAMMA_PRIOR,
    ScalarLogPDF,
    VectorLogPDF,
    compose_priors,
)
from .sarsa import (
    DEFAULT_POLICY_BETA,
    EPS,
    SARSA_PARAM_BOUNDS,
    Quintuple,
    cross_entropy,
    resolve_static_params,
    run,
    to_prob,
    validate_quintuples,
    warn_if_sarsa_params_hit_bounds,
)

# Type aliases (internal documentation only; users pass plain nested lists).
Session = list[Quintuple]
Subject = list[Session]

GAP_RULES = ("carry", "decay", "reset")
_N_CANONICAL = len(SARSA_PARAM_BOUNDS)
_T = TypeVar("_T")


@dataclass
class SubjectFitResult:
    """Result of a pooled multi-session fit.

    Attributes
    ----------
    shared_params : NDArray
        Fitted values for the shared base parameters, in base order
        (the subset of ``[alpha, beta, gamma, *user_params]`` where
        ``share_mask`` is ``True``).
    session_params : list[NDArray]
        Per-session full base parameter vectors, each of length ``P``.
    gap_decay : float
        The fixed gap-decay constant used (``1.0`` unless overridden).
    loss : float
        Final pooled objective value (mean cross-entropy for MLE, or
        ``pooled_cross_entropy - prior_logpdf(full_vec) / N_total`` for MAP).
    q_trajectories : list[NDArray]
        Per-session Q trajectories, each of shape ``(T_s + 1, *state_dims, A)``.
    action_probs : list[NDArray]
        Per-session action probabilities, each of shape ``(T_s, A)``.
    """

    shared_params: NDArray
    session_params: list[NDArray]
    gap_decay: float
    loss: float
    q_trajectories: list[NDArray]
    action_probs: list[NDArray]


# ---------------------------------------------------------------------------
# Parameter layout helpers
# ---------------------------------------------------------------------------


def _shared_indices(share_mask: Sequence[bool]) -> list[int]:
    return [i for i, m in enumerate(share_mask) if m]


def _spec_indices(share_mask: Sequence[bool]) -> list[int]:
    return [i for i, m in enumerate(share_mask) if not m]


def _expand_layout(
    base_items: Sequence[_T],
    share_mask: Sequence[bool],
    n_sessions: int,
) -> list[_T]:
    """Expand base-level items to ``[shared] + [session_spec] * n_sessions``."""
    shared_idx = _shared_indices(share_mask)
    spec_idx = _spec_indices(share_mask)
    expanded: list[_T] = [base_items[i] for i in shared_idx]
    for _ in range(n_sessions):
        expanded.extend(base_items[i] for i in spec_idx)
    return expanded


def optimizer_vector_length(share_mask: Sequence[bool], n_sessions: int) -> int:
    """Return the length of the full optimizer vector for the given layout."""
    n_shared = sum(bool(m) for m in share_mask)
    n_spec = len(share_mask) - n_shared
    return n_shared + n_sessions * n_spec


def scatter_session_params(
    full_vec: Sequence[float] | NDArray,
    share_mask: Sequence[bool],
    n_sessions: int,
) -> list[NDArray]:
    """Expand the flat optimizer vector into per-session base vectors."""
    vec = np.asarray(full_vec, dtype=float)
    P = len(share_mask)
    shared_idx = _shared_indices(share_mask)
    spec_idx = _spec_indices(share_mask)
    n_shared = len(shared_idx)
    n_spec = len(spec_idx)

    expected = n_shared + n_sessions * n_spec
    if vec.ndim != 1 or len(vec) != expected:
        raise ValueError(
            "full_vec length does not match layout; "
            f"got {len(vec)} and expected {expected}"
        )

    shared_vals = vec[:n_shared]
    thetas: list[NDArray] = []
    for s in range(n_sessions):
        start = n_shared + s * n_spec
        spec_vals = vec[start : start + n_spec]
        theta = np.empty(P, dtype=float)
        if n_shared:
            theta[shared_idx] = shared_vals
        if n_spec:
            theta[spec_idx] = spec_vals
        thetas.append(theta)
    return thetas


def gather_session_params(
    thetas: Sequence[Sequence[float] | NDArray],
    share_mask: Sequence[bool],
) -> NDArray:
    """Pack per-session base vectors into the flat optimizer vector.

    Shared values are taken from the first session; session-specific values are
    taken from each session in order. Inverse of :func:`scatter_session_params`.
    """
    shared_idx = _shared_indices(share_mask)
    spec_idx = _spec_indices(share_mask)
    theta_arrs = [np.asarray(t, dtype=float) for t in thetas]
    parts: list[NDArray] = [theta_arrs[0][shared_idx]] if shared_idx else [np.empty(0)]
    for theta in theta_arrs:
        if spec_idx:
            parts.append(theta[spec_idx])
    return np.concatenate(parts) if parts else np.empty(0)


def _validate_gap_config(gap_rule: str, gap_decay: float) -> None:
    """Validate gap_rule and gap_decay domain [0, 1]."""
    if gap_rule not in GAP_RULES:
        raise ValueError(f"gap_rule must be one of {GAP_RULES}; got {gap_rule!r}")
    if not np.isfinite(gap_decay) or not (0.0 <= gap_decay <= 1.0):
        raise ValueError(f"gap_decay must lie in [0, 1]; got {gap_decay}")


def _gap_transform(
    q_end: NDArray, q0: NDArray, gap_rule: str, gap_decay: float
) -> NDArray:
    """Transform Q at a session boundary according to ``gap_rule``."""
    _validate_gap_config(gap_rule, gap_decay)
    if gap_rule == "carry":
        return q_end
    if gap_rule == "decay":
        return gap_decay * q_end
    return q0.copy()


# ---------------------------------------------------------------------------
# Forward pass, loss, and subject priors
# ---------------------------------------------------------------------------


def run_subject(
    full_vec: Sequence[float] | NDArray,
    sessions: Sequence[Sequence[Quintuple]],
    q0: NDArray,
    share_mask: Sequence[bool],
    *,
    gap_rule: str = "carry",
    gap_decay: float = 1.0,
    transition_reward_func: Callable | None = None,
) -> tuple[list[NDArray], list[NDArray], list[NDArray]]:
    """Run SARSA across all sessions, threading Q across gaps."""
    session_list = list(sessions)
    if len(session_list) == 0:
        raise ValueError("sessions must be non-empty")
    _validate_gap_config(gap_rule, gap_decay)
    thetas = scatter_session_params(full_vec, share_mask, len(session_list))
    q = q0
    qs_list: list[NDArray] = []
    logprob_list: list[NDArray] = []
    error_list: list[NDArray] = []
    for theta, session in zip(thetas, session_list):
        qs, logprob, error = run(theta, session, q, transition_reward_func)
        qs_list.append(qs)
        logprob_list.append(logprob)
        error_list.append(error)
        q = _gap_transform(qs[-1], q0, gap_rule, gap_decay)
    return qs_list, logprob_list, error_list


def run_and_loss_subject(
    full_vec: Sequence[float] | NDArray,
    sessions: Sequence[Sequence[Quintuple]],
    q0: NDArray,
    share_mask: Sequence[bool],
    *,
    gap_rule: str = "carry",
    gap_decay: float = 1.0,
    transition_reward_func: Callable | None = None,
) -> float:
    """Run all sessions and return the pooled cross-entropy loss."""
    _, logprob_list, _ = run_subject(
        full_vec,
        sessions,
        q0,
        share_mask,
        gap_rule=gap_rule,
        gap_decay=gap_decay,
        transition_reward_func=transition_reward_func,
    )
    actions = np.array([q.a1 for session in sessions for q in session], dtype=np.int_)
    logprob = np.concatenate(logprob_list, axis=0)
    return float(cross_entropy(logprob, actions))


def make_subject_prior(
    share_mask: Sequence[bool],
    n_sessions: int,
    *,
    alpha_prior: ScalarLogPDF | None = DEFAULT_ALPHA_PRIOR,
    beta_prior: ScalarLogPDF | None = None,
    gamma_prior: ScalarLogPDF | None = DEFAULT_GAMMA_PRIOR,
    user_priors: Sequence[ScalarLogPDF | None] = (),
) -> VectorLogPDF:
    """Build a pooled multi-session ``prior_logpdf`` aligned with ``share_mask``.

    Each shared parameter contributes one prior term across the subject, and each
    session-specific parameter contributes one prior term per session (avoiding
    double-counting shared parameters).
    """
    if n_sessions < 1:
        raise ValueError(f"n_sessions must be >= 1; got {n_sessions}")
    base_priors: list[ScalarLogPDF | None] = [
        alpha_prior,
        beta_prior,
        gamma_prior,
        *user_priors,
    ]
    if len(share_mask) != len(base_priors):
        raise ValueError(
            "share_mask must match base prior count; "
            f"got {len(share_mask)} and {len(base_priors)}"
        )
    expanded = _expand_layout(base_priors, share_mask, n_sessions)
    return compose_priors(expanded, label="full_vec")


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def _resolve_share_mask(
    share_mask: Sequence[bool] | None, param_count: int
) -> list[bool]:
    if share_mask is None:
        return [True] * param_count
    resolved = [bool(m) for m in share_mask]
    if len(resolved) != param_count:
        raise ValueError(
            "share_mask must match base parameter count; "
            f"got {len(resolved)} and expected {param_count}"
        )
    return resolved


def _build_session_thetas(
    p0: NDArray, param_count: int, n_sessions: int
) -> list[NDArray]:
    """Build per-session base p0 vectors from a base vector or per-session list."""
    p0_arr = np.asarray(p0, dtype=float)
    if p0_arr.ndim == 1:
        if len(p0_arr) != param_count:
            raise ValueError(
                "p0 length must match base parameter count; "
                f"got {len(p0_arr)} and expected {param_count}"
            )
        return [p0_arr.copy() for _ in range(n_sessions)]
    if p0_arr.ndim == 2:
        if p0_arr.shape != (n_sessions, param_count):
            raise ValueError(
                "per-session p0 must have shape (n_sessions, param_count); "
                f"got {p0_arr.shape} and expected {(n_sessions, param_count)}"
            )
        return [row.copy() for row in p0_arr]
    raise ValueError("p0 must be 1-D (broadcast) or 2-D (per-session)")


def fit_subject(
    sessions: Sequence[Sequence[Quintuple]],
    q0: NDArray,
    p0: NDArray,
    share_mask: Sequence[bool] | None = None,
    static_params: Sequence[float | None] | None = None,
    transition_reward_func: Callable | None = None,
    user_param_bounds: Sequence[Bound] = (),
    *,
    fit_beta: bool = False,
    policy_beta: float = DEFAULT_POLICY_BETA,
    gap_rule: str = "carry",
    gap_decay: float = 1.0,
    prior_logpdf: VectorLogPDF | None = None,
    n_starts: int = 1,
    seed: int | np.random.Generator | None = None,
) -> SubjectFitResult:
    """Fit pooled SARSA parameters across one subject's sessions."""
    session_list = list(sessions)
    if len(session_list) == 0:
        raise ValueError("sessions must be non-empty")
    n_sessions = len(session_list)
    _validate_gap_config(gap_rule, gap_decay)

    user_bounds = tuple(user_param_bounds)
    param_count = _N_CANONICAL + len(user_bounds)
    if transition_reward_func is None and param_count != _N_CANONICAL:
        raise ValueError("user-defined parameters require transition_reward_func")

    resolved_mask = _resolve_share_mask(share_mask, param_count)
    for session in session_list:
        validate_quintuples(session, q0)

    base_static = resolve_static_params(
        static_params,
        param_count,
        fit_beta=fit_beta,
        policy_beta=policy_beta,
    )
    base_bounds = list(SARSA_PARAM_BOUNDS) + list(user_bounds)
    thetas0 = _build_session_thetas(p0, param_count, n_sessions)
    full_p0 = gather_session_params(thetas0, resolved_mask)
    expanded_static = _expand_layout(base_static, resolved_mask, n_sessions)
    expanded_bounds = _expand_layout(base_bounds, resolved_mask, n_sessions)

    full_params, loss = optimize_subspace(
        lambda x: run_and_loss_subject(
            x,
            session_list,
            q0,
            resolved_mask,
            gap_rule=gap_rule,
            gap_decay=gap_decay,
            transition_reward_func=transition_reward_func,
        ),
        full_p0,
        expanded_static,
        expanded_bounds,
        sum(len(s) for s in session_list),
        eps=EPS,
        prior_logpdf=prior_logpdf,
        n_starts=n_starts,
        seed=seed,
        minimize_fn=optimize.minimize,
    )

    session_params = scatter_session_params(full_params, resolved_mask, n_sessions)

    # Boundary diagnostics: check shared canonical params once (session 0) and
    # session-specific canonical params per session to avoid duplicate warnings.
    for s, theta in enumerate(session_params):
        static_canon: list[float | None] = [
            float(theta[i]) if (resolved_mask[i] and s > 0) else base_static[i]
            for i in range(_N_CANONICAL)
        ]
        warn_if_sarsa_params_hit_bounds(theta[:_N_CANONICAL], static_canon)

    qs_list, logprob_list, _ = run_subject(
        full_params,
        session_list,
        q0,
        resolved_mask,
        gap_rule=gap_rule,
        gap_decay=gap_decay,
        transition_reward_func=transition_reward_func,
    )

    return SubjectFitResult(
        shared_params=full_params[: sum(resolved_mask)],
        session_params=session_params,
        gap_decay=gap_decay,
        loss=loss,
        q_trajectories=qs_list,
        action_probs=[to_prob(lp) for lp in logprob_list],
    )
