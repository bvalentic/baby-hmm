import datetime as dt
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import evaluation


@pytest.fixture
def market_results():
    return pd.DataFrame(
        {
            "Signal": [1, 0, 1, 0],
            "Returns": [0.10, -0.20, 0.30, -0.40],
            "Close": [100.0, 90.0, 110.0, 120.0],
            "Strategy_Returns": [np.nan, -0.20, 0.0, -0.40],
        },
        index=pd.DatetimeIndex(
            ["2024-01-02", "2024-01-04", "2024-01-05", "2024-01-08"], name="Date"
        ),
    )


@pytest.fixture
def mock_metrics(monkeypatch):
    def configure(hmm=2.0, persistence=1.0, ma=0.75, rw_mean=0.5, rw_p95=1.5):
        scores = iter([hmm, persistence, ma])
        monkeypatch.setattr(evaluation, "sharpe_ratio", lambda returns: next(scores))
        monkeypatch.setattr(
            evaluation,
            "random_walk_baseline_sharpe",
            lambda returns, n_sims: (rw_mean, rw_p95),
        )
        return {
            "hmm_sharpe": hmm,
            "persistence_sharpe": persistence,
            "random_walk_mean": rw_mean,
            "random_walk_p95": rw_p95,
            "ma_sharpe": ma,
        }

    return configure


@pytest.mark.parametrize(
    ("bull_regimes", "expected_regimes"),
    [([], []), (np.array([0, 2], dtype=np.int64), [0, 2])],
    ids=["no-bull-regimes", "numpy-state-labels"],
)
def test_passing_evaluation_saves_model_and_matching_metadata(
    market_results, mock_metrics, monkeypatch, tmp_path, capsys, bull_regimes, expected_regimes
):
    expected_metrics = mock_metrics()
    model = {"trained_parameters": [0.1, 0.2], "model_id": "winning-model"}
    out_dir = tmp_path / "nested" / "models"

    class FixedDatetime:
        @staticmethod
        def now():
            return dt.datetime(2026, 11, 29, 12, 34, 56)

    monkeypatch.setattr(evaluation, "dt", SimpleNamespace(datetime=FixedDatetime))

    results = evaluation.evaluate_and_maybe_save(
        model, market_results, bull_regimes, 0.07, 252,
        ma_window=2, n_random_sims=37, out_dir=out_dir,
    )

    assert results == expected_metrics
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "hmm_20261129_123456.pkl", "hmm_20261129_123456_metrics.json"
    ]
    assert evaluation.joblib.load(out_dir / "hmm_20261129_123456.pkl") == model
    metadata = json.loads((out_dir / "hmm_20261129_123456_metrics.json").read_text())
    assert metadata == {
        **expected_metrics,
        "bull_regimes": expected_regimes,
        "volatility_threshold": 0.07,
        "window_size": 252,
        "ma_window": 2,
        "as_of": "20261129_123456",
    }
    assert all(type(regime) is int for regime in metadata["bull_regimes"])
    assert "Saving model." in capsys.readouterr().out


@pytest.mark.parametrize(
    "overrides",
    [
        {"hmm": 0.0, "persistence": -1.0, "ma": -1.0, "rw_p95": -1.0},
        {"hmm": -0.5, "persistence": -1.0, "ma": -1.0, "rw_p95": -1.0},
        {"hmm": np.nan},
        {"persistence": 3.0},
        {"persistence": 2.0},
        {"ma": 3.0},
        {"ma": 2.0},
        {"rw_p95": 3.0},
        {"rw_p95": 2.0},
        {"rw_p95": np.nan},
    ],
    ids=[
        "zero-sharpe", "negative-sharpe", "undefined-hmm",
        "loses-persistence", "ties-persistence", "loses-ma", "ties-ma",
        "loses-random-p95", "ties-random-p95", "undefined-random-p95",
    ],
)
def test_rejected_evaluation_returns_metrics_without_creating_output(
    market_results, mock_metrics, tmp_path, capsys, overrides
):
    expected = mock_metrics(**overrides)
    out_dir = tmp_path / "models"

    results = evaluation.evaluate_and_maybe_save(
        {"model_id": "rejected"}, market_results, [0], 0.07, 252, out_dir=out_dir
    )

    assert results == pytest.approx(expected, nan_ok=True)
    assert not out_dir.exists()
    assert "Did not clear all baselines" in capsys.readouterr().out


def test_rejected_evaluation_leaves_existing_artifacts_untouched(
    market_results, mock_metrics, tmp_path
):
    mock_metrics(hmm=-1.0)
    out_dir = tmp_path / "models"
    out_dir.mkdir()
    previous_model = out_dir / "previous.pkl"
    previous_model.write_bytes(b"existing model artifact")

    evaluation.evaluate_and_maybe_save(
        {}, market_results, [0], 0.07, 252, out_dir=out_dir
    )

    assert list(out_dir.iterdir()) == [previous_model]
    assert previous_model.read_bytes() == b"existing model artifact"


@pytest.mark.parametrize(
    ("options", "expected_window", "expected_sims", "expected_ma_returns"),
    [
        ({}, 50, 500, [np.nan, 0.0, 0.0, 0.0]),
        ({"ma_window": 2, "n_random_sims": 37}, 2, 37, [np.nan, 0.0, 0.0, -0.40]),
    ],
    ids=["default-settings", "custom-settings"],
)
def test_evaluation_uses_same_dates_and_correct_signal_lags(
    market_results, monkeypatch, tmp_path,
    options, expected_window, expected_sims, expected_ma_returns,
):
    original = market_results.copy(deep=True)
    real_persistence = evaluation.persistence_signal
    real_ma = evaluation.ma_trend_signal
    scored_returns = []
    scores = iter([-1.0, 1.0, 0.75])
    calls = []

    def persistence(returns):
        pd.testing.assert_series_equal(returns, original["Returns"])
        calls.append("persistence")
        return real_persistence(returns)

    def moving_average(close, window):
        pd.testing.assert_series_equal(close, original["Close"])
        assert window == expected_window
        calls.append("ma")
        return real_ma(close, window=window)

    def random_walk(returns, n_sims):
        pd.testing.assert_series_equal(returns, original["Returns"])
        assert n_sims == expected_sims
        calls.append("random")
        return 0.5, 1.5

    def sharpe(returns):
        scored_returns.append(returns.copy())
        return next(scores)

    monkeypatch.setattr(evaluation, "persistence_signal", persistence)
    monkeypatch.setattr(evaluation, "ma_trend_signal", moving_average)
    monkeypatch.setattr(evaluation, "random_walk_baseline_sharpe", random_walk)
    monkeypatch.setattr(evaluation, "sharpe_ratio", sharpe)

    evaluation.evaluate_and_maybe_save(
        {}, market_results, [0], 0.07, 252, out_dir=tmp_path / "models", **options
    )

    assert sorted(calls) == ["ma", "persistence", "random"]
    assert len(scored_returns) == 3
    # HMM returns arrive already lagged; persistence requires no lag;
    # the contemporaneous MA signal must be shifted exactly once.
    pd.testing.assert_series_equal(scored_returns[0], original["Strategy_Returns"])
    pd.testing.assert_series_equal(scored_returns[1], original["Returns"], check_names=False)
    pd.testing.assert_series_equal(
        scored_returns[2],
        pd.Series(expected_ma_returns, index=original.index),
        check_names=False,
    )
    pd.testing.assert_frame_equal(market_results, original)


@pytest.mark.parametrize("missing_baseline", ["persistence", "ma"])
def test_current_policy_allows_undefined_persistence_or_ma_baseline(
    market_results, mock_metrics, tmp_path, missing_baseline
):
    # Record the existing policy: these NaNs count as beaten, whereas an
    # undefined random-walk p95 prevents saving (covered above).
    mock_metrics(**{missing_baseline: np.nan})
    out_dir = tmp_path / "models"

    results = evaluation.evaluate_and_maybe_save(
        {}, market_results, [0], 0.07, 252, out_dir=out_dir
    )

    assert np.isnan(results[f"{missing_baseline}_sharpe"])
    assert len(list(out_dir.glob("hmm_*.pkl"))) == 1


@pytest.mark.parametrize("random_mean", [3.0, np.nan], ids=["higher-mean", "undefined-mean"])
def test_random_walk_gate_compares_percentile_instead_of_mean(
    market_results, mock_metrics, tmp_path, random_mean
):
    mock_metrics(rw_mean=random_mean, rw_p95=1.5)
    out_dir = tmp_path / "models"

    results = evaluation.evaluate_and_maybe_save(
        {}, market_results, [0], 0.07, 252, out_dir=out_dir
    )

    assert results["random_walk_p95"] == 1.5
    assert len(list(out_dir.glob("hmm_*.pkl"))) == 1
