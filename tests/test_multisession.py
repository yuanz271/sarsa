# Author: Yuan Zhao <yuan.zhao@nih.gov>
# Affiliation: Machine Learning Core, NIMH
"""
Tests for the multi-session pooled SARSA fitting layer.

Key invariants (see ``spec/02_multisession_pooling.md``):

- A single session, all-shared, ``gap_rule="carry"`` reduces exactly to
  :func:`sarsa.sarsa.fit`.
- Two sessions, all-shared, ``carry``, ``d=1`` thread Q identically to
  :func:`sarsa.sarsa.run` over the concatenated quintuple stream.
- ``gap_rule="reset"`` with one session equals :func:`sarsa.sarsa.fit`.
- A session-specific mask recovers distinct parameters across sessions.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import softmax

from sarsa import sarsa
from sarsa import multisession as ms

pytestmark = pytest.mark.filterwarnings(
    "ignore:Optimized SARSA parameters landed on bounds.*"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_session(rng, n_states=2, n_actions=2, length=20):
    """Build a random-but-valid single session of quintuples."""
    quints = []
    s_prev = np.array([rng.integers(n_states)], dtype=int)
    a_prev = int(rng.integers(n_actions))
    for _ in range(length):
        s_next = np.array([rng.integers(n_states)], dtype=int)
        a_next = int(rng.integers(n_actions))
        r = float(rng.random())
        quints.append(sarsa.Quintuple(s1=s_prev, a1=a_prev, r2=r, s2=s_next, a2=a_next))
        s_prev, a_prev = s_next, a_next
    return quints


@pytest.fixture
def q0():
    return np.zeros((2, 2))  # (n_states, n_actions)


@pytest.fixture
def p0():
    # alpha, beta, gamma
    return np.array([0.4, sarsa.DEFAULT_POLICY_BETA, 0.9])


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------


def test_scatter_gather_roundtrip():
    share_mask = [True, True, False]  # gamma session-specific
    n_sessions = 3
    # shared(2) + 3 * spec(1) = 5
    full = np.array([0.1, 0.2, 0.31, 0.32, 0.33])
    thetas = ms.scatter_session_params(full, share_mask, n_sessions)
    assert len(thetas) == 3
    # shared values identical across sessions
    assert all(t[0] == 0.1 and t[1] == 0.2 for t in thetas)
    # session-specific gamma differs
    assert [t[2] for t in thetas] == [0.31, 0.32, 0.33]
    # gather is the inverse
    np.testing.assert_allclose(ms.gather_session_params(thetas, share_mask), full)


def test_optimizer_vector_length():
    assert ms.optimizer_vector_length([True, True, True], 4) == 3
    assert ms.optimizer_vector_length([True, True, False], 3) == 2 + 3 * 1


def test_scatter_length_mismatch_raises():
    with pytest.raises(ValueError):
        ms.scatter_session_params(np.zeros(4), [True, True, True], 2)


# ---------------------------------------------------------------------------
# Invariant 1: single session, all-shared, carry == fit()
# ---------------------------------------------------------------------------


def test_single_session_reduces_to_fit(q0, p0):
    rng = np.random.default_rng(0)
    session = make_session(rng)

    params, loss, q_traj, action_prob = sarsa.fit(session, q0=q0, p0=p0)

    result = ms.fit_subject([session], q0=q0, p0=p0, share_mask=[True, True, True])

    np.testing.assert_allclose(result.session_params[0], params, atol=1e-8)
    assert result.loss == pytest.approx(loss, abs=1e-10)
    np.testing.assert_allclose(result.q_trajectories[0], q_traj, atol=1e-8)
    np.testing.assert_allclose(result.action_probs[0], action_prob, atol=1e-8)


# ---------------------------------------------------------------------------
# Invariant 2: two sessions, carry, d=1 == run() over concatenation
# ---------------------------------------------------------------------------


def test_stacking_equivalence_carry(q0):
    rng = np.random.default_rng(1)
    s1 = make_session(rng, length=15)
    s2 = make_session(rng, length=12)
    params = np.array([0.5, 3.0, 0.8])

    # Multi-session forward pass with carry, d=1
    qs_list, logprob_list, _ = ms.run_subject(
        params, [s1, s2], q0, [True, True, True], gap_rule="carry", gap_decay=1.0
    )

    # Single continuous run over the concatenated stream
    qs_cat, logprob_cat, _ = sarsa.run(params, s1 + s2, q0)

    # Session 1 Q-end must equal the start of session 2's trajectory.
    np.testing.assert_allclose(qs_list[0][-1], qs_list[1][0], atol=1e-12)
    # Final Q matches the continuous run's final Q.
    np.testing.assert_allclose(qs_list[1][-1], qs_cat[-1], atol=1e-12)
    # Within-session log-probs match identically.
    np.testing.assert_allclose(logprob_list[0], logprob_cat[: len(s1)], atol=1e-12)
    np.testing.assert_allclose(
        logprob_list[1][1:], logprob_cat[len(s1) + 1 :], atol=1e-12
    )
    # Across the session gap, session 2's first action uses post-gap Q_end[s1].
    np.testing.assert_allclose(
        logprob_list[1][0],
        sarsa.action_logprob(params, qs_list[0][-1][*s2[0].s1]),
        atol=1e-12,
    )


def test_pooled_loss_matches_threaded_sessions(q0):
    rng = np.random.default_rng(2)
    s1 = make_session(rng, length=10)
    s2 = make_session(rng, length=14)
    params = np.array([0.3, 4.0, 0.7])

    pooled = ms.run_and_loss_subject(
        params, [s1, s2], q0, [True, True, True], gap_rule="carry", gap_decay=1.0
    )
    qs1, _, _ = sarsa.run(params, s1, q0)
    loss1 = sarsa.run_and_loss(params, s1, q0)
    loss2 = sarsa.run_and_loss(params, s2, qs1[-1])
    expected = (len(s1) * loss1 + len(s2) * loss2) / (len(s1) + len(s2))
    assert pooled == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# Invariant 3: reset with one session == fit()
# ---------------------------------------------------------------------------


def test_reset_single_session_reduces_to_fit(q0, p0):
    rng = np.random.default_rng(3)
    session = make_session(rng)
    params, loss, _, _ = sarsa.fit(session, q0=q0, p0=p0)
    result = ms.fit_subject(
        [session], q0=q0, p0=p0, share_mask=[True, True, True], gap_rule="reset"
    )
    np.testing.assert_allclose(result.session_params[0], params, atol=1e-8)
    assert result.loss == pytest.approx(loss, abs=1e-10)


# ---------------------------------------------------------------------------
# Gap rules
# ---------------------------------------------------------------------------


def test_gap_decay_zero_resets_q(q0):
    rng = np.random.default_rng(4)
    s1 = make_session(rng, length=8)
    s2 = make_session(rng, length=8)
    params = np.array([0.5, 3.0, 0.8])

    qs_decay, _, _ = ms.run_subject(
        params, [s1, s2], q0, [True, True, True], gap_rule="decay", gap_decay=0.0
    )
    qs_reset, _, _ = ms.run_subject(
        params, [s1, s2], q0, [True, True, True], gap_rule="reset"
    )
    # decay with d=0 starts session 2 from zeros, same as reset (q0 is zeros).
    np.testing.assert_allclose(qs_decay[1][0], qs_reset[1][0], atol=1e-12)
    np.testing.assert_allclose(qs_decay[1][0], q0, atol=1e-12)


def test_invalid_gap_rule_raises(q0, p0):
    with pytest.raises(ValueError):
        ms.fit_subject([[]], q0=q0, p0=p0, gap_rule="bogus")


def test_gap_decay_out_of_range_raises(q0, p0):
    rng = np.random.default_rng(5)
    session = make_session(rng)
    with pytest.raises(ValueError):
        ms.fit_subject([session], q0=q0, p0=p0, gap_rule="decay", gap_decay=1.5)


# ---------------------------------------------------------------------------
# Masking: session-specific parameter recovery
# ---------------------------------------------------------------------------


def test_session_specific_mask_allows_distinct_params(q0):
    rng = np.random.default_rng(6)
    # Two sessions; share alpha and gamma, but beta session-specific and fitted.
    s1 = make_session(rng, length=40)
    s2 = make_session(rng, length=40)
    share_mask = [True, False, True]  # beta session-specific
    p0 = np.array([0.4, 3.0, 0.9])

    result = ms.fit_subject(
        [s1, s2],
        q0=q0,
        p0=p0,
        share_mask=share_mask,
        fit_beta=True,
    )
    # shared alpha/gamma identical across sessions
    assert result.session_params[0][0] == pytest.approx(result.session_params[1][0])
    assert result.session_params[0][2] == pytest.approx(result.session_params[1][2])
    # beta is session-specific (independently fitted; allowed to differ)
    assert len(result.shared_params) == 2  # alpha, gamma shared


def test_empty_sessions_raises(q0, p0):
    with pytest.raises(ValueError):
        ms.fit_subject([], q0=q0, p0=p0)


@pytest.mark.parametrize("bad_decay", [-0.1, 1.5, np.nan, np.inf])
def test_run_subject_rejects_invalid_gap_decay(q0, bad_decay):
    rng = np.random.default_rng(7)
    s1 = make_session(rng, length=5)
    with pytest.raises(ValueError, match="gap_decay"):
        ms.run_subject(
            np.array([0.5, 3.0, 0.5]),
            [s1],
            q0,
            [True, True, True],
            gap_rule="decay",
            gap_decay=bad_decay,
        )


def test_run_subject_rejects_empty_sessions(q0):
    with pytest.raises(ValueError, match="sessions must be non-empty"):
        ms.run_subject(np.array([0.5, 3.0, 0.5]), [], q0, [True, True, True])


def test_fit_subject_warns_when_optimizer_fails_to_converge(monkeypatch, q0, p0):
    rng = np.random.default_rng(8)
    s1 = make_session(rng, length=5)

    def fake_minimize(fun, x0, args, bounds, method):
        return SimpleNamespace(
            x=np.array(x0, copy=True),
            fun=0.5,
            success=False,
            message="MAXITER",
        )

    monkeypatch.setattr(ms.optimize, "minimize", fake_minimize)

    with pytest.warns(RuntimeWarning, match="Optimizer did not converge.*MAXITER"):
        ms.fit_subject([s1], q0=q0, p0=p0)


def test_fit_subject_rejects_out_of_bounds_trainable_p0(q0):
    rng = np.random.default_rng(9)
    s1 = make_session(rng, length=5)
    with pytest.raises(ValueError, match=r"p0\["):
        ms.fit_subject([s1], q0=q0, p0=np.array([-0.5, 5.0, 0.5]))


def test_fit_subject_rejects_inverted_user_bounds(q0):
    rng = np.random.default_rng(10)
    s1 = make_session(rng, length=5)
    p0 = np.array([0.4, 5.0, 0.5, 1.5])
    with pytest.raises(ValueError, match="lower bound.*exceeds upper bound"):
        ms.fit_subject(
            [s1],
            q0=q0,
            p0=p0,
            transition_reward_func=lambda u, s1, a1, s2: (s2, float(u[0])),
            user_param_bounds=[(2.0, 1.0)],
        )


# ---------------------------------------------------------------------------
# Generative recovery + model comparison
# ---------------------------------------------------------------------------


def simulate_reward_learning_session(
    rng, params, q0, n_trials, *, p_hi=0.8, p_lo=0.2, n_states=2, n_actions=2
):
    """Probabilistic reward-learning task; optimal action == state index.

    Actions are sampled on-policy from ``softmax(beta * Q[s])``; reward is
    stochastic (``p_hi`` for the optimal action, ``p_lo`` otherwise), which
    makes the learning rate identifiable (unlike a deterministic environment
    where ``alpha`` saturates at its upper bound).
    """
    alpha, beta, gamma = params
    q = q0.copy()
    s = np.array([rng.integers(n_states)], dtype=int)
    a = int(rng.choice(n_actions, p=softmax(beta * q[tuple(s)])))
    quints = []
    for _ in range(n_trials):
        p = p_hi if a == int(s[0]) else p_lo
        r = 1.0 if rng.random() < p else 0.0
        s2 = np.array([rng.integers(n_states)], dtype=int)
        a2 = int(rng.choice(n_actions, p=softmax(beta * q[tuple(s2)])))
        quints.append(sarsa.Quintuple(s1=s, a1=a, r2=r, s2=s2, a2=a2))
        q[tuple(s) + (a,)] += alpha * (
            r + gamma * q[tuple(s2) + (a2,)] - q[tuple(s) + (a,)]
        )
        s, a = s2, a2
    return quints


def test_pooled_parameter_recovery():
    """Pooled fit recovers the shared generating alpha and beta."""
    rng = np.random.default_rng(0)
    alpha_true, beta_true = 0.35, 3.0
    q0 = np.zeros((2, 2))
    sessions = [
        simulate_reward_learning_session(rng, (alpha_true, beta_true, 0.0), q0, 250)
        for _ in range(6)
    ]
    result = ms.fit_subject(
        sessions,
        q0=q0,
        p0=np.array([0.2, 1.5, sarsa.EPS]),
        share_mask=[True, True, True],
        static_params=[None, None, sarsa.EPS],  # gamma fixed near 0 (bandit-like task)
        fit_beta=True,
        gap_rule="reset",  # independent-episode sessions start from Q=0
    )
    alpha_hat, beta_hat = result.session_params[0][:2]
    assert alpha_hat == pytest.approx(alpha_true, abs=0.1)
    assert beta_hat == pytest.approx(beta_true, abs=0.7)


def test_pooled_parameter_recovery_with_positive_gamma():
    """Causal pre-update likelihood recovers (alpha, beta, gamma) without bias."""
    rng = np.random.default_rng(42)
    alpha_true, beta_true, gamma_true = 0.35, 3.0, 0.5
    q0 = np.zeros((2, 2))
    sessions = [
        simulate_reward_learning_session(
            rng, (alpha_true, beta_true, gamma_true), q0, 500
        )
        for _ in range(6)
    ]
    result = ms.fit_subject(
        sessions,
        q0=q0,
        p0=np.array([0.2, 2.0, 0.3]),
        share_mask=[True, True, True],
        fit_beta=True,
        gap_rule="reset",
    )
    alpha_hat, beta_hat, gamma_hat = result.session_params[0]
    assert alpha_hat == pytest.approx(alpha_true, abs=0.08)
    assert beta_hat == pytest.approx(beta_true, abs=0.5)
    assert gamma_hat == pytest.approx(gamma_true, abs=0.1)


def test_pooled_beats_per_session_by_bic():
    """When the truth is shared, pooling wins on BIC over per-session fits.

    Both models are scored on the same pooled dataset (``N`` total trials).
    The per-session model nests the pooled one, so its in-sample NLL is always
    lower; BIC's ``k * ln(N)`` complexity penalty is what correctly favors the
    simpler, true generating model. AIC's weaker ``2k`` penalty can be
    overcome by in-sample overfitting at moderate ``N``.
    """
    rng = np.random.default_rng(1)
    q0 = np.zeros((2, 2))
    sessions = [
        simulate_reward_learning_session(rng, (0.3, 2.5, 0.0), q0, 200)
        for _ in range(5)
    ]
    static = [None, None, sarsa.EPS]
    p0 = np.array([0.2, 1.5, sarsa.EPS])
    n_total = sum(len(s) for s in sessions)

    def bic(total_nll, k):
        return k * np.log(n_total) + 2 * total_nll

    # Pooled: 2 free params (alpha, beta shared); gamma fixed.
    pooled = ms.fit_subject(
        sessions,
        q0=q0,
        p0=p0,
        share_mask=[True, True, True],
        static_params=static,
        fit_beta=True,
        gap_rule="reset",  # independent-episode sessions start from Q=0
    )
    pooled_bic = bic(pooled.loss * n_total, k=2)

    # Per-session: 2 free params each (single model, 2 * S params total).
    per_session_nll = 0.0
    for session in sessions:
        _, loss, _, _ = sarsa.fit(
            session, q0=q0, p0=p0, static_params=static, fit_beta=True
        )
        per_session_nll += loss * len(session)
    per_session_bic = bic(per_session_nll, k=2 * len(sessions))

    assert pooled_bic < per_session_bic


# ---------------------------------------------------------------------------
# MAP priors and multi-start
# ---------------------------------------------------------------------------


def test_make_subject_prior_counts_shared_once_and_specific_per_session():
    share_mask = [True, False, True]  # alpha, gamma shared; beta session-specific
    n_sessions = 3
    a_fn = sarsa.beta_logpdf(1.1, 1.1)
    b_fn = sarsa.gamma_logpdf(1.2, 5.0)
    g_fn = sarsa.beta_logpdf(1.0, 1.1)
    prior = ms.make_subject_prior(
        share_mask,
        n_sessions,
        alpha_prior=a_fn,
        beta_prior=b_fn,
        gamma_prior=g_fn,
    )
    # Layout: [alpha, gamma, beta_0, beta_1, beta_2]
    full_vec = np.array([0.4, 0.6, 2.0, 3.5, 5.0])
    expected = a_fn(0.4) + g_fn(0.6) + b_fn(2.0) + b_fn(3.5) + b_fn(5.0)
    assert prior(full_vec) == pytest.approx(expected, abs=1e-12)


def test_fit_subject_with_map_prior_and_multistart():
    rng = np.random.default_rng(11)
    q0 = np.zeros((2, 2))
    sessions = [
        simulate_reward_learning_session(rng, (0.35, 3.0, 0.5), q0, 120)
        for _ in range(3)
    ]
    share_mask = [True, True, True]
    prior = ms.make_subject_prior(
        share_mask,
        len(sessions),
        alpha_prior=sarsa.beta_logpdf(1.1, 1.1),
        beta_prior=sarsa.gamma_logpdf(1.2, 5.0),
        gamma_prior=sarsa.beta_logpdf(1.0, 1.1),
    )

    res1 = ms.fit_subject(
        sessions,
        q0=q0,
        p0=np.array([0.5, 2.0, 0.3]),
        share_mask=share_mask,
        fit_beta=True,
        gap_rule="reset",
        prior_logpdf=prior,
        n_starts=3,
        seed=0,
    )
    res2 = ms.fit_subject(
        sessions,
        q0=q0,
        p0=np.array([0.5, 2.0, 0.3]),
        share_mask=share_mask,
        fit_beta=True,
        gap_rule="reset",
        prior_logpdf=prior,
        n_starts=3,
        seed=0,
    )

    np.testing.assert_allclose(res1.shared_params, res2.shared_params, atol=1e-12)
    assert 0.0 < res1.shared_params[0] < 1.0
    assert 0.0 < res1.shared_params[1] < sarsa.MAX_BETA
    n_total = sum(len(s) for s in sessions)
    expected_obj = (
        ms.run_and_loss_subject(
            res1.shared_params, sessions, q0, share_mask, gap_rule="reset"
        )
        - prior(res1.shared_params) / n_total
    )
    assert res1.loss == pytest.approx(expected_obj, abs=1e-10)


def test_fit_subject_rejects_invalid_n_starts_and_p0_outside_prior_support(q0):
    rng = np.random.default_rng(12)
    s1 = make_session(rng, length=5)

    def narrow_prior(vec):
        return 0.0 if vec[0] <= 0.5 else -np.inf

    with pytest.raises(ValueError, match="n_starts must be >= 1"):
        ms.fit_subject([s1], q0=q0, p0=np.array([0.4, 5.0, 0.5]), n_starts=0)

    with pytest.raises(ValueError, match="prior support"):
        ms.fit_subject(
            [s1],
            q0=q0,
            p0=np.array([0.6, 5.0, 0.5]),
            prior_logpdf=narrow_prior,
        )
