import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import baselines
from baselines import persistence_signal, ma_trend_signal, random_walk_baseline_sharpe


def test_persistence_signal_is_always_bullish():
    returns = pd.Series([0.01, -0.02, 0.03, 0.0, -0.01])
    signal = persistence_signal(returns)
    assert (signal == 1).all()
    assert len(signal) == len(returns)


def test_persistence_signal_reduces_to_buy_and_hold_returns():
    returns = pd.Series([0.01, -0.02, 0.03], index=pd.date_range("2024-01-01", periods=3))
    persistence_returns = persistence_signal(returns) * returns
    pd.testing.assert_series_equal(persistence_returns, returns, check_names=False)


def test_persistence_signal_ignores_values_and_preserves_index_order():
    index = pd.DatetimeIndex(["2024-01-03", "2024-01-01", "2024-01-02"], name="Date")
    returns = pd.Series([np.nan, -0.5, 0.0], index=index, name="Returns")
    original = returns.copy(deep=True)

    signal = persistence_signal(returns)

    assert signal.tolist() == [1, 1, 1]
    pd.testing.assert_index_equal(signal.index, index)
    pd.testing.assert_series_equal(returns, original)


def test_persistence_signal_empty_input_returns_empty_signal():
    returns = pd.Series([], index=pd.DatetimeIndex([], name="Date"), dtype=float)

    signal = persistence_signal(returns)

    assert signal.empty
    pd.testing.assert_index_equal(signal.index, returns.index)


def test_ma_trend_signal_uptrend_is_always_long_after_window_fills():
    close = pd.Series(range(1, 21), dtype=float)  # strictly increasing
    signal = ma_trend_signal(close, window=5)
    # once the rolling mean is defined, price > its own trailing mean in a strict uptrend
    assert (signal.iloc[4:] == 1).all()


def test_ma_trend_signal_downtrend_is_always_flat_after_window_fills():
    close = pd.Series(range(20, 0, -1), dtype=float)  # strictly decreasing
    signal = ma_trend_signal(close, window=5)
    assert (signal.iloc[4:] == 0).all()


@pytest.mark.parametrize(
    ("prices", "window", "expected"),
    [
        ([1.0, 2.0, 3.0, 2.0, 1.0, 4.0], 3, [0, 0, 1, 0, 0, 1]),
        ([2.0, 2.0, 2.0, 2.0], 2, [0, 0, 0, 0]),
        ([1.0, 2.0, 3.0], 1, [0, 0, 0]),
        ([1.0, 2.0, 3.0], 4, [0, 0, 0]),
        ([1.0, 2.0, np.nan, 4.0, 5.0, 6.0], 2, [0, 1, 0, 0, 1, 1]),
        ([], 3, []),
    ],
    ids=["crossovers", "equal-to-average", "window-one", "warmup-only", "missing-price", "empty"],
)
def test_ma_trend_signal_exact_positions_and_index(prices, window, expected):
    close = pd.Series(
        prices,
        index=pd.date_range("2024-01-01", periods=len(prices), name="Date"),
        name="Close",
        dtype=float,
    )
    original = close.copy(deep=True)

    signal = ma_trend_signal(close, window=window)

    assert signal.tolist() == expected
    pd.testing.assert_index_equal(signal.index, close.index)
    pd.testing.assert_series_equal(close, original)


def test_ma_trend_signal_default_window_is_fifty_observations():
    close = pd.Series(range(1, 52), dtype=float)

    signal = ma_trend_signal(close)

    assert signal.tolist() == [0] * 49 + [1, 1]


def test_ma_trend_signal_future_prices_do_not_change_past_positions():
    close = pd.Series([1.0, 2.0, 3.0, 2.0])
    extended = pd.concat([close, pd.Series([1000.0], index=[4])])

    original_signal = ma_trend_signal(close, window=3)
    extended_signal = ma_trend_signal(extended, window=3)

    pd.testing.assert_series_equal(original_signal, extended_signal.iloc[:len(close)])


def test_random_walk_baseline_sharpe_near_zero_on_zero_mean_returns(monkeypatch):
    # Keep this smoke test reproducible without changing the global RNG state.
    rng = np.random.RandomState(0)
    returns = pd.Series(rng.normal(0, 0.01, 500))
    monkeypatch.setattr(baselines.np.random, "binomial", rng.binomial)
    mean_sharpe, p95_sharpe = random_walk_baseline_sharpe(returns, n_sims=200)
    # random long/flat on pure noise shouldn't show a strong edge on average
    assert abs(mean_sharpe) < 1.0
    assert p95_sharpe > mean_sharpe


def test_random_walk_baseline_lags_each_draw_once_and_preserves_dates(monkeypatch):
    returns = pd.Series(
        [0.10, -0.20, 0.30, -0.40],
        index=pd.DatetimeIndex(["2024-01-03", "2024-01-01", "2024-01-04", "2024-01-02"]),
    )
    original = returns.copy(deep=True)
    draws = iter([np.array([1, 0, 1, 0]), np.array([0, 1, 0, 1])])
    draw_calls = []
    scored_returns = []

    def draw_signal(n, p, size):
        draw_calls.append((n, p, size))
        return next(draws)

    def score(strategy_returns):
        scored_returns.append(strategy_returns.copy())
        return 1.0

    monkeypatch.setattr(baselines.np.random, "binomial", draw_signal)
    monkeypatch.setattr(baselines, "sharpe_ratio", score)

    random_walk_baseline_sharpe(returns, n_sims=2, p_long=0.25)

    assert draw_calls == [(1, 0.25, 4), (1, 0.25, 4)]
    assert len(scored_returns) == 2
    pd.testing.assert_series_equal(
        scored_returns[0], pd.Series([np.nan, -0.20, 0.0, -0.40], index=returns.index)
    )
    pd.testing.assert_series_equal(
        scored_returns[1], pd.Series([np.nan, 0.0, 0.30, 0.0], index=returns.index)
    )
    pd.testing.assert_series_equal(returns, original)


@pytest.mark.parametrize(
    ("scores", "percentile", "expected_mean", "expected_percentile"),
    [
        ([1.0, 3.0, 5.0], 50, 3.0, 3.0),
        ([np.nan, 1.0, 3.0], 75, 2.0, 2.5),
    ],
    ids=["custom-percentile", "ignore-undefined-simulation"],
)
def test_random_walk_baseline_aggregates_simulation_scores(
    monkeypatch, scores, percentile, expected_mean, expected_percentile
):
    score_iterator = iter(scores)
    monkeypatch.setattr(baselines, "sharpe_ratio", lambda returns: next(score_iterator))
    monkeypatch.setattr(
        baselines.np.random, "binomial", lambda n, p, size: np.ones(size, dtype=int)
    )

    mean_sharpe, percentile_sharpe = random_walk_baseline_sharpe(
        pd.Series([0.01, -0.02, 0.03]), n_sims=len(scores), percentile=percentile
    )

    assert mean_sharpe == pytest.approx(expected_mean)
    assert percentile_sharpe == pytest.approx(expected_percentile)
    assert isinstance(mean_sharpe, float)
    assert isinstance(percentile_sharpe, float)
    assert list(score_iterator) == []


@pytest.mark.parametrize("n_sims", [1, 4], ids=["single-simulation", "repeated-simulations"])
def test_random_walk_baseline_always_long_excludes_first_day(n_sims):
    returns = pd.Series([9.0, 0.01, -0.02, 0.03, -0.01])
    # Even when always long, no signal exists before the first observation.
    invested_returns = pd.Series([0.01, -0.02, 0.03, -0.01])
    expected = invested_returns.mean() / invested_returns.std() * np.sqrt(252)

    mean_sharpe, p95_sharpe = random_walk_baseline_sharpe(returns, n_sims=n_sims, p_long=1.0)

    assert mean_sharpe == pytest.approx(expected)
    assert p95_sharpe == pytest.approx(expected)


@pytest.mark.parametrize("values", [[], [0.01], [np.nan, np.nan]], ids=["empty", "single-row", "all-missing"])
def test_random_walk_baseline_insufficient_returns_produce_undefined_scores(values):
    with pytest.warns(RuntimeWarning):
        mean_sharpe, p95_sharpe = random_walk_baseline_sharpe(
            pd.Series(values, dtype=float), n_sims=2, p_long=1.0
        )

    assert np.isnan(mean_sharpe)
    assert np.isnan(p95_sharpe)


def test_random_walk_baseline_always_flat_produces_undefined_scores():
    with pytest.warns(RuntimeWarning):
        mean_sharpe, p95_sharpe = random_walk_baseline_sharpe(
            pd.Series([0.10, -0.20, 0.30, -0.40]), n_sims=2, p_long=0.0
        )

    assert np.isnan(mean_sharpe)
    assert np.isnan(p95_sharpe)
