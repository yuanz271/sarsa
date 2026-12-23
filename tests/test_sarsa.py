# Author: Yuan Zhao <yuan.zhao@nih.gov>
# Affiliation: Machine Learning Core, NIMH
"""
Integration test for SARSA fitting workflow.

Verifies:
- fit() runs without error and optimizer converges
- Q-values update over time (sequential learning works)
- Loss is finite
"""

from enum import IntEnum
from importlib import metadata
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import sarsa as sarsa_package
from sarsa import sarsa

pytestmark = pytest.mark.filterwarnings(
    "ignore:Optimized SARSA parameters landed on bounds.*"
)

# ---------------------------------------------------------------------------
# Synthetic experiment helpers for test isolation
# ---------------------------------------------------------------------------

LIGHT_ONSET_LC = np.array(
    [
        300,
        390,
        480,
        570,
        660,
        750,
        840,
        930,
        1020,
        1110,
        1200,
        1290,
        1380,
        1470,
        1560,
        1650,
        1740,
        1830,
        1920,
        2010,
        2100,
        2190,
        2280,
        2370,
        2460,
        2550,
        2640,
        2730,
        2820,
        2910,
    ],
    dtype=float,
)

TONE_ONSET_LC = np.array(
    [
        375,
        495,
        645,
        765,
        930,
        1035,
        1185,
        1320,
        1485,
        1590,
        1725,
        1830,
        1920,
        2085,
        2220,
        2295,
        2400,
        2565,
        2730,
        2895,
    ],
    dtype=float,
)

SHOCK_ONSET_LC = TONE_ONSET_LC + 28


class StateAxis(IntEnum):
    Loc = 0
    Light = 1
    Tone = 2


class Location(IntEnum):
    P = 0
    C = 1
    R = 2


STATE_SPEC = (3, 4, 4)  # 3 locations, 4 light states, 4 tone states
ACTION_SIZE = 3


def downsample_behavior_data(behavior_data, frequency):
    list_of_column_names = list(behavior_data.columns)
    behavior_data_ds = pd.DataFrame()

    for i in range(1, len(list_of_column_names)):
        col = list_of_column_names[i]
        if col in ("IN PLATFORM", "IN REWARD ZONE", "IN CENTER"):
            output = (
                behavior_data.set_index(
                    pd.to_timedelta(behavior_data["TIME (S)"], unit="s")
                )[col]
                .resample(frequency)
                .last()
            )
        elif col in ("NEW SPEAKER ACTIVE", "SHOCKER ON ACTIVE"):
            output = (
                behavior_data.set_index(
                    pd.to_timedelta(behavior_data["TIME (S)"], unit="s")
                )[col]
                .fillna(0)
                .resample(frequency)
                .last()
            )
        else:
            output = (
                behavior_data.set_index(
                    pd.to_timedelta(behavior_data["TIME (S)"], unit="s")
                )[col]
                .resample(frequency)
                .mean()
            )

        output.bfill(inplace=True)
        output.index = output.index.total_seconds()
        behavior_data_ds[col] = output

    return behavior_data_ds


def process_data(df):
    df = df[["IN PLATFORM", "IN CENTER", "IN REWARD ZONE"]]
    light_onset = pd.DataFrame(
        {"light_onset": np.zeros(df.shape[0], dtype=np.int_)}, index=df.index
    )
    for t in LIGHT_ONSET_LC:
        light_onset.loc[t : t + 9, "light_onset"] = 1
        light_onset.loc[t + 10 : t + 19, "light_onset"] = 2
        light_onset.loc[t + 20 : t + 29, "light_onset"] = 3

    tone_onset = pd.DataFrame(
        {"tone_onset": np.zeros(df.shape[0], dtype=np.int_)}, index=df.index
    )
    for t in TONE_ONSET_LC:
        tone_onset.loc[t : t + 14, "tone_onset"] = 1
        tone_onset.loc[t + 15 : t + 24, "tone_onset"] = 2
        tone_onset.loc[t + 25 : t + 29, "tone_onset"] = 3

    shock_onset = pd.DataFrame(
        {"shock_onset": np.zeros(df.shape[0], dtype=np.int_)}, index=df.index
    )
    for t in SHOCK_ONSET_LC:
        shock_onset.loc[t - 3 : t + 1, "shock_onset"] = 1

    features = pd.concat([light_onset, tone_onset, shock_onset], axis=1)
    df2 = pd.concat(
        [df.reset_index(drop=True), features.reset_index(drop=True)], axis=1
    )
    df2.set_index(df.index, inplace=True)
    return df2


def row_to_state(row):
    s = np.zeros(3, dtype=int)
    if row["IN PLATFORM"] > 0:
        s[StateAxis.Loc] = Location.P
    elif row["IN REWARD ZONE"] > 0:
        s[StateAxis.Loc] = Location.R
    else:
        s[StateAxis.Loc] = Location.C

    s[StateAxis.Light] = row["light_onset"]
    s[StateAxis.Tone] = row["tone_onset"]
    return s


# ---------------------------------------------------------------------------
# Test constants and helpers
# ---------------------------------------------------------------------------

MIN_PENALTY = 1.0
REWARD_VALUE = 1.0
USER_PARAM_BOUNDS = [
    (MIN_PENALTY, None),  # shock
    (0.0, None),  # avoidance
]


class UserParamIndex(IntEnum):
    shock = 0
    avoidance = 1


def transition_reward(user_params, state, action, new_state):
    reward_value = REWARD_VALUE
    shock_value = user_params[UserParamIndex.shock]
    escape_value = user_params[UserParamIndex.avoidance]
    val = 0.0

    if state[StateAxis.Loc] == Location.R and state[StateAxis.Light] > 0:
        val += reward_value

    if state[StateAxis.Tone] == 3:
        if state[StateAxis.Loc] == Location.P:
            val += escape_value
        else:
            val -= shock_value

    return new_state, val


def init_params(rng, bounds):
    bmin = np.array([b[0] for b in bounds])
    p0 = bmin + 0.5 * rng.random(size=len(bounds))
    return p0


def make_quintuples(behavior_data):
    quintuples = []
    horizon = len(behavior_data)
    for t in range(horizon - 2):
        t1 = behavior_data.iloc[t]
        t2 = behavior_data.iloc[t + 1]
        t3 = behavior_data.iloc[t + 2]
        s1 = row_to_state(t1)
        s2 = row_to_state(t2)
        s3 = row_to_state(t3)
        a1 = s2[StateAxis.Loc]
        a2 = s3[StateAxis.Loc]
        r2 = np.nan
        quintuples.append(sarsa.Quintuple(s1=s1, a1=a1, r2=r2, s2=s2, a2=a2))
    return quintuples


def make_toy_quintuples(reward=2.0):
    return [
        sarsa.Quintuple(
            s1=np.array([0], dtype=int),
            a1=0,
            r2=reward,
            s2=np.array([0], dtype=int),
            a2=0,
        ),
        sarsa.Quintuple(
            s1=np.array([0], dtype=int),
            a1=0,
            r2=reward,
            s2=np.array([0], dtype=int),
            a2=0,
        ),
    ]


def toy_transition_reward(user_params, state, action, new_state):
    return new_state, user_params[0]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def behavior_data():
    horizon = int(SHOCK_ONSET_LC.max() + 40)
    time = np.arange(horizon, dtype=float)

    loc = np.arange(horizon, dtype=int) % 3
    in_platform = (loc == Location.P).astype(int)
    in_center = (loc == Location.C).astype(int)
    in_reward_zone = (loc == Location.R).astype(int)

    df = pd.DataFrame(
        {
            "TIME (S)": time,
            "IN PLATFORM": in_platform,
            "IN CENTER": in_center,
            "IN REWARD ZONE": in_reward_zone,
            "NEW SPEAKER ACTIVE": np.zeros(horizon, dtype=int),
            "SHOCKER ON ACTIVE": np.zeros(horizon, dtype=int),
        }
    )

    df = downsample_behavior_data(df, "1s")
    df = process_data(df)
    return df


@pytest.fixture
def quintuples(behavior_data):
    return make_quintuples(behavior_data)


@pytest.fixture
def initial_q():
    return np.zeros((*STATE_SPEC, ACTION_SIZE))


@pytest.fixture
def initial_params(rng):
    param_bounds = sarsa.SARSA_PARAM_BOUNDS + USER_PARAM_BOUNDS
    return init_params(rng, param_bounds)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPackageMetadata:
    def test_package_version_matches_installed_metadata(self):
        assert sarsa_package.__version__ == metadata.version("sarsa")


class TestParameterPacking:
    def test_concat_and_split_roundtrip(self):
        sarsa_params = np.array([0.5, 1.0, 0.9])
        user_params = np.array([1.5, 0.25])

        params = sarsa.concat_params(sarsa_params, user_params)
        split_sarsa_params, split_user_params = sarsa.split_params(params)

        assert np.allclose(split_sarsa_params, sarsa_params)
        assert np.allclose(split_user_params, user_params)


class TestSarsaParameterBounds:
    def test_canonical_bounds_match_edge_safe_domains(self):
        assert sarsa.SARSA_PARAM_BOUNDS == [
            (sarsa.EPS, 1.0 - sarsa.EPS),
            (sarsa.EPS, sarsa.MAX_BETA),
            (sarsa.EPS, 1.0 - sarsa.EPS),
        ]

    def test_update_allows_alpha_zero_without_learning(self):
        quintuple = make_toy_quintuples(reward=2.0)[0]
        q0 = np.zeros((1, 2))

        q_new, error = sarsa.update(np.array([0.0, 1.0, 0.5]), quintuple, q0)

        assert np.allclose(q_new, q0)
        assert error == pytest.approx(2.0)

    def test_update_allows_alpha_one_full_td_step(self):
        quintuple = make_toy_quintuples(reward=2.0)[0]
        q0 = np.array([[1.0, 0.0]])

        q_new, error = sarsa.update(np.array([1.0, 1.0, 0.5]), quintuple, q0)

        assert error == pytest.approx(1.5)
        assert q_new[0, 0] == pytest.approx(2.5)

    def test_update_allows_gamma_zero_for_immediate_reward_only(self):
        quintuple = make_toy_quintuples(reward=2.0)[0]
        q0 = np.array([[1.0, 0.0]])

        q_new, error = sarsa.update(np.array([1.0, 1.0, 0.0]), quintuple, q0)

        assert error == pytest.approx(1.0)
        assert q_new[0, 0] == pytest.approx(2.0)

    def test_action_logprob_is_uniform_when_beta_is_zero(self):
        logprob = sarsa.action_logprob(
            np.array([0.5, 0.0, 0.5]),
            np.array([2.0, -1.0, 7.0]),
        )

        assert np.allclose(sarsa.to_prob(logprob), np.full(3, 1 / 3))

    def test_action_logprob_avoids_overflow_on_large_shifted_values(self):
        logprob = sarsa.action_logprob(
            np.array([0.5, 5.0, 0.5]),
            np.array([1e308, 1e308 - 1.0]),
        )

        assert np.all(np.isfinite(logprob))
        np.testing.assert_allclose(logprob, np.full(2, -np.log(2.0)))

    def test_action_logprob_beta_zero_handles_inf_values(self):
        logprob = sarsa.action_logprob(
            np.array([0.5, 0.0, 0.5]),
            np.array([np.inf, 0.0]),
        )

        np.testing.assert_allclose(logprob, np.full(2, -np.log(2.0)))

    def test_cross_entropy_propagates_nan_instead_of_dropping(self):
        inputs = np.array([[-0.5, -0.5], [np.nan, -1.0]])
        targets = np.array([0, 0], dtype=int)

        assert np.isnan(sarsa.cross_entropy(inputs, targets))

    def test_update_avoids_cancellation_at_alpha_one(self):
        quintuple = make_toy_quintuples(reward=1.0)[0]
        q0 = np.array([[1e16, 0.0]])

        q_new, _ = sarsa.update(np.array([1.0, 1.0, 0.0]), quintuple, q0)

        assert q_new[0, 0] == pytest.approx(1.0)

    def test_update_preserves_float_precision_for_int_q_table(self):
        quintuple = make_toy_quintuples(reward=1.0)[0]
        q0 = np.zeros((1, 2), dtype=int)

        q_new, _ = sarsa.update(np.array([0.5, 1.0, 0.0]), quintuple, q0)

        assert np.issubdtype(q_new.dtype, np.floating)
        assert q_new[0, 0] == pytest.approx(0.5)


class TestSarsaFit:
    def test_fit_completes(self, quintuples, initial_q, initial_params):
        params, loss, q_trajectory, action_prob = sarsa.fit(
            quintuples,
            q0=initial_q,
            p0=initial_params,
            static_params=None,
            transition_reward_func=transition_reward,
            user_param_bounds=USER_PARAM_BOUNDS,
        )
        assert params is not None
        assert loss is not None

    def test_loss_is_finite(self, quintuples, initial_q, initial_params):
        _, loss, _, _ = sarsa.fit(
            quintuples,
            q0=initial_q,
            p0=initial_params,
            static_params=None,
            transition_reward_func=transition_reward,
            user_param_bounds=USER_PARAM_BOUNDS,
        )
        assert np.isfinite(loss)

    def test_q_trajectory_shape(self, quintuples, initial_q, initial_params):
        _, _, q_trajectory, _ = sarsa.fit(
            quintuples,
            q0=initial_q,
            p0=initial_params,
            static_params=None,
            transition_reward_func=transition_reward,
            user_param_bounds=USER_PARAM_BOUNDS,
        )
        T = len(quintuples)
        expected_shape = (T + 1, *STATE_SPEC, ACTION_SIZE)
        assert q_trajectory.shape == expected_shape

    def test_q_updates_propagate(self, quintuples, initial_q, initial_params):
        _, _, q_trajectory, _ = sarsa.fit(
            quintuples,
            q0=initial_q,
            p0=initial_params,
            static_params=None,
            transition_reward_func=transition_reward,
            user_param_bounds=USER_PARAM_BOUNDS,
        )
        assert not np.allclose(q_trajectory[0], q_trajectory[-1])

    def test_action_prob_shape(self, quintuples, initial_q, initial_params):
        _, _, _, action_prob = sarsa.fit(
            quintuples,
            q0=initial_q,
            p0=initial_params,
            static_params=None,
            transition_reward_func=transition_reward,
            user_param_bounds=USER_PARAM_BOUNDS,
        )
        T = len(quintuples)
        assert action_prob.shape == (T, ACTION_SIZE)

    def test_action_prob_sums_to_one(self, quintuples, initial_q, initial_params):
        _, _, _, action_prob = sarsa.fit(
            quintuples,
            q0=initial_q,
            p0=initial_params,
            static_params=None,
            transition_reward_func=transition_reward,
            user_param_bounds=USER_PARAM_BOUNDS,
        )
        row_sums = action_prob.sum(axis=1)
        assert np.allclose(row_sums, 1.0)


class TestSarsaRun:
    def test_run_updates_q_sequentially(self, quintuples, initial_q):
        params = sarsa.concat_params(np.array([0.5, 1.0, 0.9]), np.array([1.0, 0.5]))
        qs, logprob, error = sarsa.run(params, quintuples, initial_q, transition_reward)
        assert not np.allclose(qs[0], qs[-1])

    def test_run_uses_observed_rewards_in_vanilla_mode(self):
        quintuples = make_toy_quintuples(reward=2.0)
        q0 = np.zeros((1, 2))
        params = np.array([1.0, 1.0, 0.0])

        qs, _, error = sarsa.run(params, quintuples, q0)

        assert qs[1, 0, 0] == pytest.approx(2.0)
        assert error[0] == pytest.approx(2.0)
        assert quintuples[0].r2 == pytest.approx(2.0)

    def test_run_passes_only_user_params_to_reward_callback(self):
        quintuples = make_toy_quintuples(reward=2.0)
        q0 = np.zeros((1, 2))
        params = sarsa.concat_params(np.array([1.0, 1.0, 0.0]), np.array([5.0, 7.0]))
        captured = {}

        def record_user_params(user_params, state, action, new_state):
            captured["user_params"] = user_params.copy()
            return new_state, user_params[0]

        sarsa.run(params, quintuples, q0, record_user_params)

        assert np.allclose(captured["user_params"], np.array([5.0, 7.0]))

    def test_run_recomputes_rewards_when_callback_is_provided(self):
        quintuples = make_toy_quintuples(reward=2.0)
        q0 = np.zeros((1, 2))
        params = sarsa.concat_params(np.array([1.0, 1.0, 0.0]), np.array([5.0]))

        qs, _, error = sarsa.run(params, quintuples, q0, toy_transition_reward)

        assert qs[1, 0, 0] == pytest.approx(5.0)
        assert error[0] == pytest.approx(5.0)
        assert quintuples[0].r2 == pytest.approx(2.0)

    def test_run_rejects_missing_rewards_in_vanilla_mode(self):
        quintuples = make_toy_quintuples(reward=np.nan)
        q0 = np.zeros((1, 2))
        params = np.array([1.0, 1.0, 0.0])

        with pytest.raises(ValueError, match="finite observed rewards"):
            sarsa.run(params, quintuples, q0)

    @pytest.mark.parametrize("bad_reward", [np.nan, np.inf, -np.inf])
    def test_run_rejects_non_finite_callback_reward(self, bad_reward):
        quintuples = make_toy_quintuples(reward=np.nan)
        q0 = np.zeros((1, 2))
        params = sarsa.concat_params(np.array([1.0, 1.0, 0.0]), np.array([1.0]))

        def bad_cb(user_params, s1, a1, s2):
            return s2, bad_reward

        with pytest.raises(ValueError, match="finite reward"):
            sarsa.run(params, quintuples, q0, bad_cb)

    @pytest.mark.parametrize("bad_q", [np.nan, np.inf])
    def test_run_rejects_non_finite_q0(self, bad_q):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.array([[bad_q, 0.0]])
        params = np.array([1.0, 1.0, 0.0])

        with pytest.raises(ValueError, match="q0 must contain only finite"):
            sarsa.run(params, quintuples, q0)

    def test_run_scores_actions_using_pre_update_q_for_causal_sarsa(self):
        quintuples = [
            sarsa.Quintuple(
                s1=np.array([0], dtype=int),
                a1=0,
                r2=2.0,
                s2=np.array([0], dtype=int),
                a2=1,
            ),
            sarsa.Quintuple(
                s1=np.array([0], dtype=int),
                a1=1,
                r2=-1.0,
                s2=np.array([0], dtype=int),
                a2=0,
            ),
            sarsa.Quintuple(
                s1=np.array([0], dtype=int),
                a1=0,
                r2=0.5,
                s2=np.array([0], dtype=int),
                a2=0,
            ),
        ]
        q0 = np.array([[1.0, 0.0]])
        params = np.array([0.5, 3.0, 0.8])

        qs, logprob, _ = sarsa.run(params, quintuples, q0)

        # a_0 uses Q_0; each subsequent a_t uses pre-update Q_{t-1}.
        np.testing.assert_allclose(logprob[0], sarsa.action_logprob(params, qs[0, 0]))
        np.testing.assert_allclose(logprob[1], sarsa.action_logprob(params, qs[0, 0]))
        np.testing.assert_allclose(logprob[2], sarsa.action_logprob(params, qs[1, 0]))

    def test_run_conditional_action_probs_normalize_with_repeated_state_and_gamma(self):
        q0 = np.array([[1.0, 0.0]])
        params = np.array([1.0, 5.0, 0.9])

        assigned = []
        for a1 in (0, 1):
            quintuples = [
                sarsa.Quintuple(
                    s1=np.array([0], dtype=int),
                    a1=0,
                    r2=0.0,
                    s2=np.array([0], dtype=int),
                    a2=a1,
                ),
                sarsa.Quintuple(
                    s1=np.array([0], dtype=int),
                    a1=a1,
                    r2=0.0,
                    s2=np.array([0], dtype=int),
                    a2=0,
                ),
            ]
            _, logprob, _ = sarsa.run(params, quintuples, q0)
            assigned.append(float(np.exp(logprob[1, a1])))

        assert sum(assigned) == pytest.approx(1.0, abs=1e-12)


class TestSarsaFitVanilla:
    def test_fit_completes_without_reward_callback(self):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.5, 1.0, 0.5])

        params, loss, q_trajectory, action_prob = sarsa.fit(quintuples, q0, p0)

        assert params.shape == (len(sarsa.SARSA_PARAM_BOUNDS),)
        assert np.isfinite(loss)
        assert q_trajectory.shape == (len(quintuples) + 1, 1, 2)
        assert action_prob.shape == (len(quintuples), 2)
        assert params[sarsa.ParamIndex.beta] == pytest.approx(sarsa.DEFAULT_POLICY_BETA)

    def test_fit_rejects_extra_params_without_reward_callback(self):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.5, 1.0, 0.5, 2.0])

        with pytest.raises(ValueError, match="user-defined parameters require"):
            sarsa.fit(quintuples, q0, p0, user_param_bounds=[(0.0, None)])


class TestSarsaFitOptimization:
    def test_fit_fixes_beta_by_default_and_uses_reduced_subspace(self, monkeypatch):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.25, 0.1, 0.5])
        captured = {}

        def fake_minimize(fun, x0, args, bounds, method):
            captured["x0"] = np.array(x0, copy=True)
            captured["bounds"] = list(bounds)
            captured["method"] = method
            return SimpleNamespace(x=np.array(x0, copy=True), fun=0.0, success=True, message="ok")

        monkeypatch.setattr(sarsa.optimize, "minimize", fake_minimize)

        params, loss, _, _ = sarsa.fit(quintuples, q0, p0)

        assert captured["method"] == "L-BFGS-B"
        assert captured["x0"].shape == (2,)
        assert captured["bounds"] == [
            sarsa.SARSA_PARAM_BOUNDS[sarsa.ParamIndex.alpha],
            sarsa.SARSA_PARAM_BOUNDS[sarsa.ParamIndex.gamma],
        ]
        assert loss == pytest.approx(0.0)
        assert params[sarsa.ParamIndex.alpha] == pytest.approx(p0[sarsa.ParamIndex.alpha])
        assert params[sarsa.ParamIndex.beta] == pytest.approx(sarsa.DEFAULT_POLICY_BETA)
        assert params[sarsa.ParamIndex.gamma] == pytest.approx(p0[sarsa.ParamIndex.gamma])

    def test_fit_can_opt_in_to_beta_optimization(self, monkeypatch):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.25, 0.75, 0.5])
        captured = {}

        def fake_minimize(fun, x0, args, bounds, method):
            captured["x0"] = np.array(x0, copy=True)
            captured["bounds"] = list(bounds)
            captured["method"] = method
            return SimpleNamespace(x=np.array(x0, copy=True), fun=0.0, success=True, message="ok")

        monkeypatch.setattr(sarsa.optimize, "minimize", fake_minimize)

        params, _, _, _ = sarsa.fit(quintuples, q0, p0, fit_beta=True)

        assert captured["method"] == "L-BFGS-B"
        assert captured["x0"].shape == (3,)
        assert captured["bounds"] == list(sarsa.SARSA_PARAM_BOUNDS)
        assert params[sarsa.ParamIndex.beta] == pytest.approx(p0[sarsa.ParamIndex.beta])

    def test_explicit_static_beta_overrides_fit_beta(self, monkeypatch):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.25, 0.75, 0.5])
        captured = {}

        def fake_minimize(fun, x0, args, bounds, method):
            captured["x0"] = np.array(x0, copy=True)
            return SimpleNamespace(x=np.array(x0, copy=True), fun=0.0, success=True, message="ok")

        monkeypatch.setattr(sarsa.optimize, "minimize", fake_minimize)

        with pytest.warns(UserWarning, match="fit_beta=True ignored"):
            params, _, _, _ = sarsa.fit(
                quintuples,
                q0,
                p0,
                static_params=[None, 2.5, None],
                fit_beta=True,
            )

        assert captured["x0"].shape == (2,)
        assert params[sarsa.ParamIndex.beta] == pytest.approx(2.5)

    def test_fit_skips_optimizer_when_all_params_are_fixed(self, monkeypatch):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.25, 0.75, 0.5])

        def fail_minimize(*args, **kwargs):
            raise AssertionError("optimizer should not be called when all params are fixed")

        monkeypatch.setattr(sarsa.optimize, "minimize", fail_minimize)

        params, loss, q_trajectory, action_prob = sarsa.fit(
            quintuples,
            q0,
            p0,
            static_params=[0.25, 2.5, 0.5],
        )

        assert np.allclose(params, np.array([0.25, 2.5, 0.5]))
        assert np.isfinite(loss)
        assert q_trajectory.shape == (len(quintuples) + 1, 1, 2)
        assert action_prob.shape == (len(quintuples), 2)

    @pytest.mark.parametrize("bad_beta", [0.0, -0.1])
    def test_fit_rejects_non_positive_policy_beta(self, bad_beta):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.25, 0.75, 0.5])

        with pytest.raises(ValueError, match="policy_beta.*EPS"):
            sarsa.fit(quintuples, q0, p0, policy_beta=bad_beta)

    def test_fit_accepts_static_sarsa_edge_values(self, monkeypatch):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.25, 0.75, 0.5])

        def fail_minimize(*args, **kwargs):
            raise AssertionError("optimizer should not be called when all params are fixed")

        monkeypatch.setattr(sarsa.optimize, "minimize", fail_minimize)

        params, loss, _, _ = sarsa.fit(
            quintuples,
            q0,
            p0,
            static_params=[1.0 - sarsa.EPS, sarsa.EPS, 1.0 - sarsa.EPS],
        )

        assert np.allclose(
            params, np.array([1.0 - sarsa.EPS, sarsa.EPS, 1.0 - sarsa.EPS])
        )
        assert np.isfinite(loss)

    @pytest.mark.parametrize(
        "static_params",
        [
            [1.5, None, None],
            [1.0, None, None],
            [0.0, None, None],
            [None, 0.0, None],
            [None, -0.1, None],
            [None, 25.0, None],
            [None, None, 0.0],
            [None, None, 1.0],
        ],
    )
    def test_fit_rejects_out_of_bounds_static_sarsa_params(self, static_params):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.25, 0.75, 0.5])

        with pytest.raises(ValueError, match=r"static_params\[[0-2]\].*violates bounds"):
            sarsa.fit(quintuples, q0, p0, static_params=static_params)

    def test_fit_rejects_out_of_bounds_static_user_param(self):
        quintuples = make_toy_quintuples(reward=np.nan)
        q0 = np.zeros((1, 2))
        p0 = sarsa.concat_params(np.array([0.25, 0.75, 0.5]), np.array([2.0]))

        with pytest.raises(ValueError, match=r"static_params\[3\].*violates bounds"):
            sarsa.fit(
                quintuples,
                q0,
                p0,
                static_params=[None, None, None, 0.5],
                transition_reward_func=toy_transition_reward,
                user_param_bounds=[(1.0, None)],
            )

    def test_fit_warns_when_trainable_sarsa_param_hits_bound(self, monkeypatch):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.25, 0.75, 0.5])

        def fake_minimize(fun, x0, args, bounds, method):
            return SimpleNamespace(
                x=np.array([x0[0], 1.0 - sarsa.EPS]),
                fun=0.0,
                success=True,
                message="ok",
            )

        monkeypatch.setattr(sarsa.optimize, "minimize", fake_minimize)

        with pytest.warns(UserWarning, match=r"landed on bounds.*gamma≈upper"):
            params, _, _, _ = sarsa.fit(quintuples, q0, p0)

        assert params[sarsa.ParamIndex.gamma] == pytest.approx(1.0 - sarsa.EPS)

    def test_fit_warns_when_optimizer_fails_to_converge(self, monkeypatch):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.25, 0.75, 0.5])

        def fake_minimize(fun, x0, args, bounds, method):
            return SimpleNamespace(
                x=np.array(x0, copy=True),
                fun=0.5,
                success=False,
                message="ABNORMAL_TERMINATION_IN_LNSRCH",
            )

        monkeypatch.setattr(sarsa.optimize, "minimize", fake_minimize)

        with pytest.warns(
            RuntimeWarning, match="Optimizer did not converge.*ABNORMAL"
        ):
            sarsa.fit(quintuples, q0, p0)

    def test_fit_rejects_policy_beta_above_max_beta(self):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))
        p0 = np.array([0.25, 0.75, 0.5])

        with pytest.raises(ValueError, match="policy_beta.*MAX_BETA"):
            sarsa.fit(quintuples, q0, p0, policy_beta=sarsa.MAX_BETA + 1.0)

    @pytest.mark.parametrize(
        "bad_p0",
        [
            np.array([-0.1, 5.0, 0.5]),
            np.array([0.5, 5.0, 1.0]),
            np.array([np.nan, 5.0, 0.5]),
        ],
    )
    def test_fit_rejects_invalid_trainable_p0(self, bad_p0):
        quintuples = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))

        with pytest.raises(ValueError, match=r"p0\["):
            sarsa.fit(quintuples, q0, bad_p0)

    def test_fit_rejects_inverted_user_param_bounds(self):
        quintuples = make_toy_quintuples(reward=np.nan)
        q0 = np.zeros((1, 2))
        p0 = sarsa.concat_params(np.array([0.5, 5.0, 0.5]), np.array([1.5]))

        with pytest.raises(ValueError, match="lower bound.*exceeds upper bound"):
            sarsa.fit(
                quintuples,
                q0,
                p0,
                transition_reward_func=toy_transition_reward,
                user_param_bounds=[(2.0, 1.0)],
            )


class TestSarsaFitCompatibility:
    def test_fit_accepts_deprecated_custom_param_bounds_alias(self):
        quintuples = make_toy_quintuples(reward=np.nan)
        q0 = np.zeros((1, 2))
        p0 = sarsa.concat_params(np.array([0.5, 1.0, 0.5]), np.array([2.0]))

        with pytest.warns(FutureWarning, match="custom_param_bounds"):
            params, loss, q_trajectory, action_prob = sarsa.fit(
                quintuples,
                q0,
                p0,
                transition_reward_func=toy_transition_reward,
                custom_param_bounds=[(0.0, None)],
            )

        assert params.shape == (4,)
        assert np.isfinite(loss)
        assert q_trajectory.shape == (len(quintuples) + 1, 1, 2)
        assert action_prob.shape == (len(quintuples), 2)

    def test_fit_rejects_both_user_and_custom_param_bounds(self):
        quintuples = make_toy_quintuples(reward=np.nan)
        q0 = np.zeros((1, 2))
        p0 = sarsa.concat_params(np.array([0.5, 1.0, 0.5]), np.array([2.0]))

        with pytest.raises(
            ValueError, match="Specify only one of user_param_bounds or custom_param_bounds"
        ):
            sarsa.fit(
                quintuples,
                q0,
                p0,
                transition_reward_func=toy_transition_reward,
                user_param_bounds=[(0.0, None)],
                custom_param_bounds=[(0.0, None)],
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


class TestMapAndMultiStart:
    def test_scalar_logpdfs_match_scipy_stats(self):
        b_fn = sarsa.beta_logpdf(1.1, 2.3)
        for x in (0.05, 0.5, 0.95):
            assert b_fn(x) == pytest.approx(stats.beta.logpdf(x, 1.1, 2.3), abs=1e-12)
        assert b_fn(0.0) == -np.inf
        assert b_fn(1.0) == -np.inf
        assert b_fn(-0.1) == -np.inf
        assert sarsa.beta_logpdf(1.0, 1.1)(0.0) == pytest.approx(
            stats.beta.logpdf(0.0, 1.0, 1.1), abs=1e-12
        )

        g_fn = sarsa.gamma_logpdf(1.5, 4.0)
        for x in (0.1, 2.0, 10.0):
            assert g_fn(x) == pytest.approx(
                stats.gamma.logpdf(x, a=1.5, scale=4.0), abs=1e-12
            )
        assert g_fn(0.0) == -np.inf
        assert g_fn(-1.0) == -np.inf

        n_fn = sarsa.normal_logpdf(1.0, 2.5)
        for x in (-3.0, 1.0, 4.0):
            assert n_fn(x) == pytest.approx(stats.norm.logpdf(x, 1.0, 2.5), abs=1e-12)

        with pytest.raises(ValueError, match="Beta"):
            sarsa.beta_logpdf(0.0, 1.0)
        with pytest.raises(ValueError, match="Gamma"):
            sarsa.gamma_logpdf(1.0, -1.0)
        with pytest.raises(ValueError, match="Normal"):
            sarsa.normal_logpdf(0.0, 0.0)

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
        quints = make_toy_quintuples(reward=1.0)
        q0 = np.zeros((1, 2))

        def narrow_prior(p):
            return 0.0 if p[0] <= 0.5 else -np.inf

        with pytest.raises(ValueError, match="n_starts must be >= 1"):
            sarsa.fit(quints, q0, np.array([0.5, 5.0, 0.5]), n_starts=0)

        with pytest.raises(ValueError, match="prior support"):
            sarsa.fit(
                quints, q0, np.array([0.6, 5.0, 0.5]), prior_logpdf=narrow_prior
            )

    def test_multistart_handles_unbounded_user_params(self):
        quints = make_toy_quintuples(reward=np.nan)
        q0 = np.zeros((1, 2))
        p0 = sarsa.concat_params(np.array([0.5, 5.0, 0.5]), np.array([2.0]))

        params, loss, _, _ = sarsa.fit(
            quints,
            q0=q0,
            p0=p0,
            transition_reward_func=toy_transition_reward,
            user_param_bounds=[(0.0, None)],
            n_starts=3,
            seed=0,
        )

        assert np.isfinite(loss)
        assert params[3] >= 0.0
