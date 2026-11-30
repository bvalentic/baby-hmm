import datetime as dt
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import model_trainer


class _ScriptedHMM:
    """Record real feature inputs while replacing stochastic model fitting."""

    def __init__(self, states=(0, 1, 0), failures=(), failure_phase="fit", means_by_window=None):
        self.states = states
        self.failures = set(failures)
        self.failure_phase = failure_phase
        self.means_by_window = means_by_window
        self.means_ = np.array([[0.01, 0.02], [-0.01, 0.03]])
        self.transmat_ = np.array([[0.8, 0.2], [0.4, 0.6]])
        self.fit_inputs = []
        self.predict_inputs = []
        self.test_inputs = []

    def fit(self, features):
        self.fit_inputs.append(features.copy())
        window = len(self.fit_inputs) - 2  # The initial fit precedes rolling window 0.
        if window in self.failures and self.failure_phase == "fit":
            raise RuntimeError("scripted rolling fit failure")
        if window >= 0 and self.means_by_window is not None:
            self.means_ = np.array(self.means_by_window[window])
        return self

    def predict(self, features):
        self.predict_inputs.append(features.copy())
        window = len(self.fit_inputs) - 2
        if window < 0:
            # Initial training, initial test, and the last pre-rolling observation.
            if len(self.predict_inputs) == 2:
                self.test_inputs.append(features.copy())
            return np.zeros(len(features), dtype=int)
        if window in self.failures and self.failure_phase == "predict":
            raise RuntimeError("scripted rolling prediction failure")
        return np.full(len(features), self.states[window], dtype=int)


@pytest.fixture
def market_data(monkeypatch):
    def prices(index, close):
        return pd.DataFrame(
            {"Open": close - 0.5, "High": close + 2.0, "Low": close - 2.0,
             "Close": close, "Volume": 1000},
            index=index,
        )

    index = pd.bdate_range("2020-01-01", periods=1000)
    initial = prices(index, 100.0 + np.arange(1000) * 0.1)
    recent_index = pd.bdate_range(index[-1], periods=5)
    recent = prices(recent_index, 205.0 + np.arange(5))
    calls = []

    def download(ticker, **options):
        calls.append((ticker, options))
        if len(calls) == 1:
            return initial
        if len(calls) == 2:
            return recent
        pytest.fail("Unexpected additional market-data download")

    class FixedDatetime:
        @staticmethod
        def today():
            return dt.datetime(2026, 11, 29)

    monkeypatch.setattr(model_trainer.yf, "download", download)
    monkeypatch.setattr(model_trainer, "datetime", FixedDatetime)
    return SimpleNamespace(initial=initial, recent=recent, calls=calls)


@pytest.fixture
def install_models(monkeypatch):
    def install(*models):
        candidates = iter(models)
        settings = []

        def create(**options):
            settings.append(options)
            return next(candidates)

        monkeypatch.setattr(model_trainer.hmm, "GaussianHMM", create)
        return settings

    return install


def test_trainer_downloads_requested_dates_and_configures_model(market_data, install_models):
    model = _ScriptedHMM()
    settings = install_models(model)
    original_initial = market_data.initial.copy(deep=True)
    original_recent = market_data.recent.copy(deep=True)
    trainer = model_trainer.ModelTrainer("TEST", "2020-01-01", "2025-01-01")

    selected, results = trainer.train_new_day_model(1)

    assert selected is model
    assert market_data.calls == [
        ("TEST", {"start": "2020-01-01", "end": "2025-01-01", "interval": "1d"}),
        ("TEST", {"start": market_data.initial.index[-1].strftime("%Y-%m-%d"),
                  "end": "2026-11-29"}),
    ]
    assert settings == [{
        "n_components": 2, "covariance_type": "full", "min_covar": 1e-4,
        "n_iter": 100, "algorithm": "viterbi", "init_params": "stmc",
    }]
    assert results["State"].tolist() == [0, 1, 0]
    assert results["Signal"].tolist() == [1, 0, 1]
    pd.testing.assert_frame_equal(market_data.initial, original_initial)
    pd.testing.assert_frame_equal(market_data.recent, original_recent)


def test_rolling_fits_use_only_preceding_observations(market_data, install_models):
    model = _ScriptedHMM()
    install_models(model)

    _, results = model_trainer.ModelTrainer("TEST", "start", "end").train_new_day_model(1)

    # Independently calculate features over raw prices, retaining the replacement
    # overlap row from the recent download. Do not call the production feature helper.
    raw = pd.concat([market_data.initial, market_data.recent])
    raw = raw[~raw.index.duplicated(keep="last")]
    expected = pd.DataFrame({
        "Returns": np.log(raw["Close"] / raw["Close"].shift(1)),
        "Range": (raw["High"] - raw["Low"]) / raw["Close"],
    })
    training_end = int(len(market_data.initial) * 0.7)
    np.testing.assert_allclose(
        model.fit_inputs[0], expected.iloc[1:training_end].to_numpy()
    )
    assert len(model.fit_inputs) == len(results) + 1
    for date, fitted in zip(results.index, model.fit_inputs[1:]):
        position = expected.index.get_loc(date)
        np.testing.assert_allclose(fitted, expected.iloc[position - 252:position].to_numpy())
    np.testing.assert_allclose(results[["Returns", "Range"]], expected.loc[results.index])
    assert results.index.is_unique


@pytest.mark.parametrize(
    ("candidate_states", "winner"),
    [
        ([(1, 1, 1), (0, 0, 0), (1, 0, 1)], 1),
        ([(0, 0, 0), (0, 0, 0)], 0),
        ([(1, 0, 1), (1, 0, 0)], 1),
    ],
    ids=["middle-candidate-wins", "tie-keeps-first", "all-scores-negative"],
)
def test_selection_returns_winning_model_and_its_own_outputs(
    market_data, install_models, candidate_states, winner
):
    models = [_ScriptedHMM(states=states) for states in candidate_states]
    settings = install_models(*models)

    selected, results = model_trainer.ModelTrainer("TEST", "start", "end").train_new_day_model(len(models))

    assert selected is models[winner]
    assert len(settings) == len(models)
    assert results["State"].tolist() == list(candidate_states[winner])
    assert results["Signal"].tolist() == [1 - state for state in candidate_states[winner]]


@pytest.mark.parametrize("failure_phase", ["fit", "predict"])
@pytest.mark.parametrize(
    ("failures", "expected_states", "expected_signals"),
    [
        ((0,), [0, 1, 0], [0, 0, 1]),
        ((1,), [0, 0, 0], [1, 1, 1]),
        ((1, 2), [0, 0, 0], [1, 1, 1]),
        ((0, 1), [0, 0, 0], [0, 0, 1]),
        ((0, 1, 2), [0, 0, 0], [0, 0, 0]),
    ],
    ids=["first-window", "middle-window", "consecutive", "recovery", "all-windows"],
)
def test_rolling_failure_falls_back_once_per_date_and_can_recover(
    market_data, install_models, failures, failure_phase, expected_states, expected_signals
):
    model = _ScriptedHMM(failures=failures, failure_phase=failure_phase)
    install_models(model)

    selected, results = model_trainer.ModelTrainer("TEST", "start", "end").train_new_day_model(1)

    assert selected is model
    assert results["State"].tolist() == expected_states
    assert results["Signal"].tolist() == expected_signals
    assert len(model.fit_inputs) == len(results) + 1
    assert results.index.is_unique


def test_rolling_signal_rechecks_return_and_volatility_after_each_fit(market_data, install_models):
    model = _ScriptedHMM(
        states=(0, 0, 0),
        means_by_window=[
            [[0.01, 0.02], [-0.01, 0.03]],
            [[-0.01, 0.02], [0.01, 0.03]],
            [[0.01, 0.08], [-0.01, 0.03]],
        ],
    )
    install_models(model)

    _, results = model_trainer.ModelTrainer("TEST", "start", "end").train_new_day_model(1)

    assert results["State"].tolist() == [0, 0, 0]
    assert results["Signal"].tolist() == [1, 0, 0]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="ModelTrainer recalculates features on the already-trimmed test frame for each candidate.",
)
def test_each_candidate_receives_identical_initial_test_observations(market_data, install_models):
    first, second = _ScriptedHMM(), _ScriptedHMM()
    install_models(first, second)

    model_trainer.ModelTrainer("TEST", "start", "end").train_new_day_model(2)

    np.testing.assert_array_equal(first.test_inputs[0], second.test_inputs[0])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="A 252-row raw buffer loses one return row, so rolling evaluation skips the first new day.",
)
def test_rolling_results_include_every_new_trading_day(market_data, install_models):
    install_models(_ScriptedHMM(states=(0, 0, 0, 0)))

    _, results = model_trainer.ModelTrainer("TEST", "start", "end").train_new_day_model(1)

    expected_dates = market_data.recent.index[1:]
    pd.testing.assert_index_equal(results.index, expected_dates)
