import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from baby_algo import signal_trader, buy_and_hold_pure_strategy, hmm_pure_strategy

# signal_trader trades tomorrow on today's already-known Signal (internally
# shifted by 1) rather than on the same day's Signal, which would require
# knowing that day's own close before its open. These tests exercise both
# the cash/share mechanics and that look-ahead fix directly.


def test_signal_trader_first_day_never_trades_on_its_own_signal():
    # a lone day with Signal=1 has no *prior* day's signal to trade on,
    # so it should sit in cash rather than buy against its own close
    df = pd.DataFrame({"Open": [100.0], "Close": [110.0], "Signal": [1]})
    history = signal_trader(df, initial_funds=1000, buy_percentage=0.25)
    assert history == [1000.0]


def test_signal_trader_buys_one_day_after_the_signal():
    # Signal=1 on day 0 should only produce a buy on day 1 (using day 1's
    # open), not on day 0 itself
    df = pd.DataFrame({
        "Open":  [100.0, 105.0],
        "Close": [105.0, 95.0],
        "Signal": [1, 0],
    })
    history = signal_trader(df, initial_funds=1000, buy_percentage=0.25, sell_percentage=0.5)
    assert len(history) == 2
    assert history[0] == 1000.0  # day 0: no prior signal yet, no trade
    # day 1: buys 25% of 1000 = 250 at open=105 -> 250/105 shares; cash left 750
    # valuation at close=95: 750 + (250/105)*95
    assert history[1] == pytest.approx(750 + (250 / 105) * 95)


def test_signal_trader_sell_day():
    df = pd.DataFrame({"Open": [100.0], "Close": [90.0], "Signal": [0]})
    history = signal_trader(df, initial_funds=1000, shares=10, sell_percentage=0.5)
    # a lone day with no prior signal falls through to the sell branch either
    # way (NaN != 1), so this exercises the sell-side mechanics regardless
    # sell 50% of 10 shares = 5 shares at open=100 -> +500 cash; cash=1500; shares left=5
    # valuation at close=90: 1500 + 5*90 = 1950
    assert history == [1950.0]


def test_signal_trader_multiday_partial_buys_and_sells_preserve_balances():
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 125.0, 150.0, 120.0],
            "Close": [110.0, 120.0, 100.0, 140.0, 130.0],
            "Signal": [1, 1, 0, 0, 1],
        },
        index=pd.date_range("2024-01-01", periods=5),
    )
    original = df.copy(deep=True)

    history = signal_trader(df, initial_funds=1000, buy_percentage=0.5, sell_percentage=0.5)

    # End-of-day (cash, shares): (1000, 0), (500, 5), (250, 7),
    # (775, 3.5), (985, 1.75). Trades use Open; valuations use Close.
    assert history == pytest.approx([1000.0, 1100.0, 950.0, 1265.0, 1212.5])
    assert all(isinstance(value, float) for value in history)
    pd.testing.assert_frame_equal(df, original)


def test_signal_trader_full_allocations_do_not_spend_or_sell_twice():
    df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 500.0, 80.0, 999.0],
            "Close": [100.0, 120.0, 90.0, 1.0, 5000.0],
            "Signal": [1, 1, 0, 0, 1],
        }
    )

    history = signal_trader(df, initial_funds=1000, buy_percentage=1.0, sell_percentage=1.0)

    # Buy 10 shares on day 1, keep them with no cash left on day 2,
    # sell all at 80 on day 3, then remain in cash on day 4.
    assert history == pytest.approx([1000.0, 1200.0, 900.0, 800.0, 800.0])


def test_signal_trader_zero_buy_percentage_leaves_cash_uninvested():
    df = pd.DataFrame(
        {"Open": [100.0, 110.0, 120.0], "Close": [105.0, 120.0, 140.0], "Signal": [1, 1, 1]}
    )

    history = signal_trader(df, initial_funds=750, buy_percentage=0.0)

    assert history == [750.0, 750.0, 750.0]


def test_signal_trader_zero_sell_percentage_keeps_existing_holdings():
    df = pd.DataFrame(
        {"Open": [100.0, 500.0, 1.0], "Close": [100.0, 120.0, 80.0], "Signal": [0, 0, 0]}
    )

    history = signal_trader(df, initial_funds=1000, shares=10, sell_percentage=0.0)

    assert history == [2000.0, 2200.0, 1800.0]


def test_signal_trader_bearish_days_without_holdings_keep_cash():
    df = pd.DataFrame(
        {"Open": [100.0, 200.0, 50.0], "Close": [110.0, 150.0, 60.0], "Signal": [0, 0, 0]}
    )

    assert signal_trader(df, initial_funds=1000) == [1000.0, 1000.0, 1000.0]


def test_signal_trader_empty_frame_returns_empty_history():
    df = pd.DataFrame(columns=["Open", "Close", "Signal"], dtype=float)

    assert signal_trader(df) == []


def test_signal_trader_future_rows_do_not_change_existing_history():
    df = pd.DataFrame(
        {"Open": [100.0, 110.0, 120.0], "Close": [105.0, 100.0, 130.0], "Signal": [1, 0, 1]}
    )
    extended = pd.concat(
        [df, pd.DataFrame({"Open": [1000.0], "Close": [1.0], "Signal": [0]})],
        ignore_index=True,
    )

    history = signal_trader(df)
    extended_history = signal_trader(extended)

    assert extended_history[:len(df)] == pytest.approx(history)


def test_buy_and_hold_tracks_close_price():
    df = pd.DataFrame({"Open": [100.0], "Close": [110.0]})
    history = buy_and_hold_pure_strategy(df, initial_funds=1000)
    # buys all shares at day-0 open=100 -> 10 shares; valuation at close=110 -> 1100
    assert history == [1100.0]


def test_buy_and_hold_never_trades_after_day_zero():
    df = pd.DataFrame({
        "Open":  [100.0, 999.0, 999.0],
        "Close": [100.0, 120.0, 80.0],
    })
    history = buy_and_hold_pure_strategy(df, initial_funds=1000)
    # 10 shares bought once at day 0; value should track Close 1:1 afterward
    assert history == [1000.0, 1200.0, 800.0]


@pytest.mark.parametrize(
    ("initial_funds", "shares", "expected"),
    [
        (750.0, 2.5, [1050.0, 700.0, 1400.0]),
        (0.0, 2.5, [150.0, 100.0, 200.0]),
        (0.0, 0.0, [0.0, 0.0, 0.0]),
    ],
    ids=["cash-and-existing-shares", "existing-shares-only", "no-capital"],
)
def test_buy_and_hold_includes_initial_holdings_and_preserves_input(initial_funds, shares, expected):
    df = pd.DataFrame(
        {"Open": [50.0, 999.0, 1.0], "Close": [60.0, 40.0, 80.0]},
        index=[8, 2, 7],
    )
    original = df.copy(deep=True)

    history = buy_and_hold_pure_strategy(df, initial_funds=initial_funds, shares=shares)

    # 750 cash buys 15 shares at the first row's open, in addition to any holdings.
    assert history == pytest.approx(expected)
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize(
    ("signals", "returns", "expected"),
    [
        ([1, 0, 1, 1, 0], [0.1, -0.2, 0.3, 0.4, -0.5], [np.nan, -0.2, 0.0, 0.4, -0.5]),
        ([0, 1, 0, 1], [0.1, np.nan, 0.3, -0.4], [np.nan, np.nan, 0.3, 0.0]),
        ([1], [0.1], [np.nan]),
        ([], [], []),
    ],
    ids=["signal-lag", "missing-return", "single-row", "empty"],
)
def test_hmm_pure_strategy_lags_signal_and_preserves_dates(signals, returns, expected):
    index = pd.date_range("2024-01-01", periods=len(signals), name="Date")
    df = pd.DataFrame({"Signal": signals, "Returns": returns}, index=index, dtype=float)
    original = df.copy(deep=True)
    expected_returns = pd.Series(expected, index=index, name="Strategy_Returns", dtype=float)

    strategy_returns = hmm_pure_strategy(df)

    pd.testing.assert_series_equal(strategy_returns, expected_returns)
    pd.testing.assert_series_equal(df["Strategy_Returns"], expected_returns)
    pd.testing.assert_frame_equal(df[original.columns], original)


def test_hmm_pure_strategy_replaces_existing_strategy_returns():
    df = pd.DataFrame(
        {"Signal": [1, 0, 1], "Returns": [0.1, -0.2, 0.3], "Strategy_Returns": [999.0] * 3},
        index=[8, 2, 7],
    )
    expected = pd.Series([np.nan, -0.2, 0.0], index=df.index, name="Strategy_Returns")

    first_result = hmm_pure_strategy(df).copy()
    second_result = hmm_pure_strategy(df)

    pd.testing.assert_series_equal(first_result, expected)
    pd.testing.assert_series_equal(second_result, expected)
    assert list(df.columns) == ["Signal", "Returns", "Strategy_Returns"]


def test_hmm_pure_strategy_future_rows_do_not_change_existing_returns():
    df = pd.DataFrame({"Signal": [1, 0, 1], "Returns": [0.1, -0.2, 0.3]})
    extended = pd.concat(
        [df, pd.DataFrame({"Signal": [0], "Returns": [-0.9]})], ignore_index=True
    )

    original_returns = hmm_pure_strategy(df)
    extended_returns = hmm_pure_strategy(extended)

    pd.testing.assert_series_equal(original_returns, extended_returns.iloc[:len(df)])
