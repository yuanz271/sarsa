# Author: Yuan Zhao <yuan.zhao@nih.gov>
# Affiliation: Machine Learning Core, NIMH
"""Unit and integration tests for MAP priors and multi-start optimization."""

import numpy as np
import pytest
from scipy import stats

from sarsa import optim, priors, sarsa

pytestmark = pytest.mark.filterwarnings(
    "ignore:Optimized SARSA parameters landed on bounds.*"
)


def _make_reversal_quintuples():
    """1-state reversal sequence with a strict edge local minimum at alpha=0."""
    seq = [(0, 2.0)] * 10 + [(0, -2.0)] * 2 + [(1, 0.5)] * 15
    return [
        sarsa.Quintuple(
            s1=np.array([0], dtype=int),
            a1=seq[t][0],
            r2=seq[t][1],
            s2=np.array([0], dtype=int),
            a2=seq[t + 1][0],
        )
        for t in range(len(seq) - 1)
    ]


def _make_toy_quintuples(reward=1.0):
    return [
        sarsa.Quintuple(
            s1=np.array([0], dtype=int),
            a1=0,
            r2=reward,
            s2=np.array([0], dtype=int),
            a2=0,
        )
        for _ in range(2)
    ]


def _toy_transition_reward(user_params, state, action, new_state):
    return new_state, float(user_params[0])


class TestPriors:
    def test_scalar_logpdfs_match_scipy_stats(self):
        b_fn = priors.beta_logpdf(1.1, 2.3)
        for x in (0.05, 0.5, 0.95):
            assert b_fn(x) == pytest.approx(stats.beta.logpdf(x, 1.1, 2.3), abs=1e-12)
        assert b_fn(0.0) == -np.inf
        assert b_fn(1.0) == -np.inf
        assert b_fn(-0.1) == -np.inf
        assert priors.beta_logpdf(1.0, 1.1)(0.0) == pytest.approx(
            stats.beta.logpdf(0.0, 1.0, 1.1), abs=1e-12
        )

        g_fn = priors.gamma_logpdf(1.5, 4.0)
        for x in (0.1, 2.0, 10.0):
            assert g_fn(x) == pytest.approx(
                stats.gamma.logpdf(x, a=1.5, scale=4.0), abs=1e-12
            )
        assert g_fn(0.0) == -np.inf
        assert g_fn(-1.0) == -np.inf

        n_fn = priors.normal_logpdf(1.0, 2.5)
        for x in (-3.0, 1.0, 4.0):
            assert n_fn(x) == pytest.approx(stats.norm.logpdf(x, 1.0, 2.5), abs=1e-12)

        with pytest.raises(ValueError, match="Beta"):
            priors.beta_logpdf(0.0, 1.0)
        with pytest.raises(ValueError, match="Gamma"):
            priors.gamma_logpdf(1.0, -1.0)
        with pytest.raises(ValueError, match="Normal"):
            priors.normal_logpdf(0.0, 0.0)

    def test_make_sarsa_prior_matches_sum_and_validates_length(self):
        prior = sarsa.make_sarsa_prior(
            alpha_prior=sarsa.beta_logpdf(1.1, 1.1),
            beta_prior=sarsa.gamma_logpdf(1.2, 5.0),
            gamma_prior=sarsa.beta_logpdf(1.0, 1.1),
            user_priors=[sarsa.normal_logpdf(0.0, 2.0)],
        )
        p = np.array([0.4, 3.0, 0.5, 1.0])
        expected = (
            stats.beta.logpdf(0.4, 1.1, 1.1)
            + stats.gamma.logpdf(3.0, a=1.2, scale=5.0)
            + stats.beta.logpdf(0.5, 1.0, 1.1)
            + stats.norm.logpdf(1.0, 0.0, 2.0)
        )
        assert prior(p) == pytest.approx(expected, abs=1e-12)
        with pytest.raises(ValueError, match="params length"):
            prior(np.array([0.4, 3.0, 0.5]))


class TestMapAndMultiStart:
    def test_multistart_escapes_reversal_edge_trap(self):
        quints = _make_reversal_quintuples()
        q0 = np.zeros((1, 2))
        p0_trap = np.array([0.02, 5.0, sarsa.EPS])

        p_single, loss_single, _, _ = sarsa.fit(
            quints,
            q0=q0,
            p0=p0_trap,
            static_params=[None, 5.0, sarsa.EPS],
            n_starts=1,
        )
        p_multi, loss_multi, _, _ = sarsa.fit(
            quints,
            q0=q0,
            p0=p0_trap,
            static_params=[None, 5.0, sarsa.EPS],
            n_starts=5,
            seed=0,
        )
        p_multi2, loss_multi2, _, _ = sarsa.fit(
            quints,
            q0=q0,
            p0=p0_trap,
            static_params=[None, 5.0, sarsa.EPS],
            n_starts=5,
            seed=0,
        )

        # Single start gets stuck at the alpha -> 0 edge local minimum.
        assert p_single[sarsa.ParamIndex.alpha] < 0.05
        assert loss_single > 0.6
        # Multi-start escapes to the true fast-learning basin deterministically.
        assert p_multi[sarsa.ParamIndex.alpha] > 0.5
        assert loss_multi < 0.1
        np.testing.assert_allclose(p_multi, p_multi2, atol=1e-12)
        assert loss_multi == pytest.approx(loss_multi2, abs=1e-12)

    def test_map_prior_prevents_boundary_saturation_on_reversal_sequence(self):
        quints = _make_reversal_quintuples()
        q0 = np.zeros((1, 2))
        prior = sarsa.make_sarsa_prior(
            alpha_prior=sarsa.beta_logpdf(1.1, 1.1),
            gamma_prior=sarsa.beta_logpdf(1.1, 1.1),
        )
        params, loss, _, _ = sarsa.fit(
            quints,
            q0=q0,
            p0=np.array([0.5, 5.0, 0.2]),
            prior_logpdf=prior,
            n_starts=5,
            seed=0,
        )

        alpha_hat = params[sarsa.ParamIndex.alpha]
        assert 0.1 < alpha_hat < 0.95
        expected_obj = sarsa.run_and_loss(params, quints, q0) - prior(params) / len(
            quints
        )
        assert loss == pytest.approx(expected_obj, abs=1e-10)

    def test_map_prior_with_beta_gamma_shrinks_bounds_safely(self):
        quints = _make_reversal_quintuples()
        q0 = np.zeros((1, 2))
        prior = sarsa.make_sarsa_prior(
            alpha_prior=sarsa.beta_logpdf(1.1, 1.1),
            beta_prior=sarsa.gamma_logpdf(1.2, 5.0),
            gamma_prior=sarsa.beta_logpdf(1.1, 1.1),
        )
        params, loss, _, _ = sarsa.fit(
            quints,
            q0=q0,
            p0=np.array([0.5, 3.0, 0.2]),
            fit_beta=True,
            prior_logpdf=prior,
            n_starts=3,
            seed=1,
        )

        assert 0.0 < params[sarsa.ParamIndex.alpha] < 1.0
        assert 0.0 < params[sarsa.ParamIndex.beta] < sarsa.MAX_BETA
        assert np.isfinite(loss)

    def test_fit_rejects_invalid_n_starts_and_p0_outside_prior_support(self):
        quints = _make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))

        def narrow_prior(p):
            return 0.0 if p[0] <= 0.5 else -np.inf

        with pytest.raises(ValueError, match="n_starts must be >= 1"):
            sarsa.fit(quints, q0, np.array([0.5, 5.0, 0.5]), n_starts=0)

        with pytest.raises(ValueError, match="prior support"):
            sarsa.fit(quints, q0, np.array([0.6, 5.0, 0.5]), prior_logpdf=narrow_prior)

    def test_multistart_handles_unbounded_user_params(self):
        quints = _make_toy_quintuples(reward=np.nan)
        q0 = np.zeros((1, 2))
        p0 = sarsa.concat_params(np.array([0.5, 5.0, 0.5]), np.array([2.0]))

        params, loss, _, _ = sarsa.fit(
            quints,
            q0=q0,
            p0=p0,
            transition_reward_func=_toy_transition_reward,
            user_param_bounds=[(0.0, None)],
            n_starts=3,
            seed=0,
        )

        assert np.isfinite(loss)
        assert params[3] >= 0.0

    def test_shrink_bounds_raises_on_nan_prior_and_scales_large_bounds(self):
        def nan_at_lower(p):
            return np.nan if p[0] == 0.0 else 0.0

        with pytest.raises(ValueError, match="prior_logpdf returned NaN"):
            optim._shrink_bounds_to_prior_support(
                np.array([1.0]),
                [(0.0, 2.0)],
                [None],
                nan_at_lower,
                eps=1e-8,
            )

        def open_large(p):
            return -np.inf if p[0] == 1e12 else 0.0

        shrunk = optim._shrink_bounds_to_prior_support(
            np.array([1e12 + 1e6]),
            [(1e12, None)],
            [None],
            open_large,
            eps=1e-8,
        )
        assert shrunk[0][0] is not None and shrunk[0][0] > 1e12

    def test_generate_start_points_falls_back_to_p0_on_tiny_support(self):
        p0 = np.array([0.5])

        def tiny_support(p):
            return 0.0 if abs(p[0] - 0.5) < 1e-9 else -np.inf

        starts = optim._generate_start_points(
            p0,
            [(0.0, 1.0)],
            n_starts=4,
            rng=np.random.default_rng(0),
            eps=1e-8,
            static_params=[None],
            prior_logpdf=tiny_support,
        )
        for s in starts:
            assert np.isfinite(tiny_support(s))
