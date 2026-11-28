import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from functions import (
    causal_states,
    compute_bull_regimes,
    flatten_yfinance_columns,
    get_delta_data,
    get_four_state_data,
    get_modified_two_state_values,
    get_two_state_data,
    get_two_state_values,
    normalize_four_state_data,
    sharpe_ratio,
)


def test_sharpe_ratio_known_value():
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.0])
    result = sharpe_ratio(returns, risk_free_rate=0.0, periods_per_year=252)
    expected = (returns.mean() / returns.std()) * np.sqrt(252)
    assert np.isclose(result, expected)


def test_sharpe_ratio_zero_std_returns_nan():
    returns = pd.Series([0.01, 0.01, 0.01, 0.01])
    assert np.isnan(sharpe_ratio(returns))


def test_sharpe_ratio_insufficient_data_returns_nan():
    returns = pd.Series([0.01])
    assert np.isnan(sharpe_ratio(returns))


def test_sharpe_ratio_drops_nans():
    returns = pd.Series([0.01, np.nan, 0.02, -0.01])
    result = sharpe_ratio(returns)
    clean = pd.Series([0.01, 0.02, -0.01])
    expected = clean.mean() / clean.std() * np.sqrt(252)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("values", [[], [np.nan, np.nan], [np.nan, 0.01]])
def test_sharpe_ratio_insufficient_non_nan_observations(values):
    assert np.isnan(sharpe_ratio(pd.Series(values, dtype=float)))


def test_sharpe_ratio_uses_custom_annualization_and_risk_free_rate():
    # Annual risk-free rate 12% / 12 periods = a 1% hurdle per period.
    # Excess returns are [0, 0.01, -0.02], with sample variance 7/30000.
    returns = pd.Series([0.01, 0.02, -0.01])
    expected = (-0.01 / 3) / np.sqrt(7 / 30000) * np.sqrt(12)
    assert sharpe_ratio(returns, risk_free_rate=0.12, periods_per_year=12) == pytest.approx(expected)


def test_sharpe_ratio_applies_risk_free_rate():
    returns = pd.Series([0.01, 0.02, -0.01, 0.03, 0.0])
    zero_rf = sharpe_ratio(returns, risk_free_rate=0.0)
    positive_rf = sharpe_ratio(returns, risk_free_rate=0.05)
    # a higher risk-free hurdle should lower the Sharpe on the same returns
    assert positive_rf < zero_rf


class _DummyModel:
    def __init__(self, means):
        self.means_ = np.array(means)


def test_compute_bull_regimes_absolute_threshold():
    model = _DummyModel([[0.001, 0.05], [-0.002, 0.03]])  # state 0: +return, low vol
    assert compute_bull_regimes(model, volatility_threshold=0.07) == [0]


def test_compute_bull_regimes_excludes_high_volatility_positive_state():
    model = _DummyModel([[0.001, 0.10], [0.002, 0.02]])  # state 0 positive but too volatile
    assert compute_bull_regimes(model, volatility_threshold=0.07) == [1]


def test_compute_bull_regimes_empty_when_no_state_qualifies():
    model = _DummyModel([[-0.001, 0.02], [-0.002, 0.01]])  # neither state has positive return
    assert compute_bull_regimes(model, volatility_threshold=0.07) == []


def test_compute_bull_regimes_relative_picks_lower_range_state():
    model = _DummyModel([[0.001, 0.09], [0.002, 0.03]])  # both positive; relative picks lower Range
    assert compute_bull_regimes(model, volatility_threshold=0.07, relative=True) == [1]


def test_compute_bull_regimes_excludes_zero_return_and_threshold_equality():
    model = _DummyModel([[0.0, 0.02], [0.001, 0.07], [0.001, 0.069]])
    assert compute_bull_regimes(model, volatility_threshold=0.07) == [2]


def test_compute_bull_regimes_can_include_multiple_states():
    model = _DummyModel([[0.001, 0.02], [0.002, 0.03], [-0.001, 0.01]])
    assert compute_bull_regimes(model, volatility_threshold=0.07) == [0, 1]


def test_compute_bull_regimes_relative_excludes_tied_volatilities():
    model = _DummyModel([[0.001, 0.03], [0.002, 0.03]])
    assert compute_bull_regimes(model, volatility_threshold=0.07, relative=True) == []


def test_compute_bull_regimes_relative_uses_median_instead_of_absolute_threshold():
    model = _DummyModel([[0.001, 0.10], [0.002, 0.20], [0.003, 0.30]])
    assert compute_bull_regimes(model, volatility_threshold=0.07, relative=True) == [0]


def test_flatten_yfinance_columns_flattens_multiindex():
    df = pd.DataFrame(
        [[1, 2], [3, 4]],
        columns=pd.MultiIndex.from_tuples([("Close", "SPY"), ("Open", "SPY")]),
    )
    expected = pd.DataFrame([[1, 2], [3, 4]], columns=["Close", "Open"])
    flattened = flatten_yfinance_columns(df)
    assert flattened is df
    pd.testing.assert_frame_equal(flattened, expected)


def test_flatten_yfinance_columns_noop_on_flat_columns():
    df = pd.DataFrame({"Close": [1, 2], "Open": [3, 4]})
    original = df.copy(deep=True)
    flattened = flatten_yfinance_columns(df)
    assert flattened is df
    pd.testing.assert_frame_equal(flattened, original)


@pytest.fixture
def ohlc_frame():
    return pd.DataFrame(
        {
            "Open": [100.0, 110.0, 99.0],
            "High": [120.0, 150.0, 180.0],
            "Low": [80.0, 100.0, 125.0],
            "Close": [100.0, 125.0, 100.0],
            "Volume": [1000, 2000, 3000],
        },
        index=pd.date_range("2024-01-01", periods=3),
    )


def test_get_two_state_data_computes_features_and_updates_input(ohlc_frame):
    original = ohlc_frame.copy(deep=True)
    returns, ranges = get_two_state_data(ohlc_frame)
    expected_index = original.index[1:]

    pd.testing.assert_series_equal(
        returns,
        pd.Series(np.log([1.25, 0.8]), index=expected_index, name="Returns"),
    )
    pd.testing.assert_series_equal(
        ranges, pd.Series([0.4, 0.55], index=expected_index, name="Range")
    )
    pd.testing.assert_series_equal(ohlc_frame["Returns"], returns)
    pd.testing.assert_series_equal(ohlc_frame["Range"], ranges)
    pd.testing.assert_frame_equal(ohlc_frame[original.columns], original.iloc[1:])


def test_get_two_state_data_drops_incomplete_feature_rows(ohlc_frame):
    ohlc_frame.loc[ohlc_frame.index[1], "High"] = np.nan
    returns, ranges = get_two_state_data(ohlc_frame)

    assert list(ohlc_frame.index) == [pd.Timestamp("2024-01-03")]
    # The return still uses the previous close, even though that row's High is missing.
    assert returns.iloc[0] == pytest.approx(np.log(0.8))
    assert ranges.iloc[0] == pytest.approx(0.55)


def test_get_two_state_data_single_row_has_no_return_observations(ohlc_frame):
    frame = ohlc_frame.iloc[:1].copy()
    returns, ranges = get_two_state_data(frame)
    assert frame.empty
    assert returns.empty
    assert ranges.empty


def test_get_delta_data_computes_signed_delta_without_dropping_dates(ohlc_frame):
    original = ohlc_frame.copy(deep=True)
    delta = get_delta_data(ohlc_frame)
    expected = pd.Series([0.0, -0.12, -0.01], index=original.index, name="Delta")
    pd.testing.assert_series_equal(delta, expected)
    pd.testing.assert_series_equal(ohlc_frame["Delta"], expected)
    pd.testing.assert_frame_equal(ohlc_frame[original.columns], original)


@pytest.mark.parametrize(
    ("extractor", "expected"),
    [
        (get_two_state_values, [[0.01, 0.03], [-0.02, 0.04]]),
        (get_modified_two_state_values, [[0.1, 0.01], [-0.1, -0.02]]),
    ],
)
def test_feature_extractors_preserve_row_and_feature_order(extractor, expected):
    # Deliberately store columns in an order different from the model input.
    frame = pd.DataFrame(
        {"Range": [0.03, 0.04], "Returns": [0.01, -0.02], "Delta": [0.1, -0.1]},
        index=["later", "earlier"],
    )
    original = frame.copy(deep=True)
    np.testing.assert_allclose(extractor(frame), expected)
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("as_array", [False, True], ids=["series", "array"])
def test_four_state_features_preserve_dates_and_ohlc_order(ohlc_frame, as_array):
    original = ohlc_frame.copy(deep=True)
    expected_values = np.log([[1.1, 1.25, 1.25, 1.25], [0.9, 1.2, 1.25, 0.8]])
    columns = ["Open_Normal", "High_Normal", "Low_Normal", "Close_Normal"]
    expected = pd.DataFrame(expected_values, index=original.index[1:], columns=columns)

    if as_array:
        actual = normalize_four_state_data(ohlc_frame)
        np.testing.assert_allclose(actual, expected_values)
    else:
        actual = get_four_state_data(ohlc_frame)
        assert len(actual) == 4
        for series, column in zip(actual, columns):
            pd.testing.assert_series_equal(series, expected[column])

    pd.testing.assert_frame_equal(ohlc_frame[columns], expected)
    pd.testing.assert_frame_equal(ohlc_frame[original.columns], original.iloc[1:])


class _RecordingDecoder:
    def __init__(self):
        self.calls = []

    def predict(self, observations):
        self.calls.append(observations.copy())
        # Later observations affect the whole decoded sequence, as with Viterbi.
        # Distinct labels also let the tests detect taking the wrong endpoint.
        return np.arange(len(observations)) + int(observations[:, 0].sum())


def test_causal_states_decodes_only_each_available_prefix():
    features = np.array([[1.0, 0.01], [2.0, 0.02], [3.0, 0.03]])
    original = features.copy()
    model = _RecordingDecoder()

    states = causal_states(model, features)

    np.testing.assert_array_equal(states, [1, 4, 8])
    assert len(model.calls) == 3
    for observed, expected in zip(model.calls, [features[:1], features[:2], features]):
        np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(features, original)


def test_causal_states_includes_history_in_every_prediction():
    history = np.array([[-2.0, 0.04], [-1.0, 0.05]])
    features = np.array([[1.0, 0.01], [2.0, 0.02], [3.0, 0.03]])
    original_history = history.copy()
    original_features = features.copy()
    model = _RecordingDecoder()

    states = causal_states(model, features, history=history)

    np.testing.assert_array_equal(states, [0, 3, 7])
    assert len(model.calls) == 3
    for day, observed in enumerate(model.calls):
        np.testing.assert_array_equal(observed[:2], history)
        np.testing.assert_array_equal(observed[2:], features[:day + 1])
    np.testing.assert_array_equal(history, original_history)
    np.testing.assert_array_equal(features, original_features)


def test_causal_states_future_observations_do_not_change_past_outputs():
    features = np.array([[1.0, 0.01], [2.0, 0.02], [3.0, 0.03]])
    extended = np.vstack((features, [[100.0, 0.99]]))

    original_states = causal_states(_RecordingDecoder(), features)
    extended_states = causal_states(_RecordingDecoder(), extended)

    np.testing.assert_array_equal(original_states, extended_states[:3])


@pytest.mark.parametrize("history", [None, np.array([[1.0, 0.01]])])
def test_causal_states_empty_features_do_not_call_model(history):
    model = _RecordingDecoder()

    states = causal_states(model, np.empty((0, 2)), history=history)

    assert states.shape == (0,)
    assert model.calls == []
