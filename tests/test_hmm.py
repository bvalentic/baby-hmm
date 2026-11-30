import os
import runpy
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import hmm as hmm_workflow


class _ScriptedHMM:
    def __init__(self, states=(0, 1, 0), failures=(), failure_phase="fit",
                 means_by_window=None, transitions_by_window=None):
        self.states = states
        self.failures = set(failures)
        self.failure_phase = failure_phase
        self.means_by_window = means_by_window
        self.transitions_by_window = transitions_by_window
        self.means_ = np.array([[0.01, 0.02], [-0.01, 0.03]])
        self.transmat_ = np.array([[0.8, 0.2], [0.3, 0.7]])
        self.fit_inputs = []
        self.predict_inputs = []

    def fit(self, features):
        self.fit_inputs.append(features.copy())
        window = len(self.fit_inputs) - 1
        if window in self.failures and self.failure_phase == "fit":
            raise RuntimeError("scripted fit failure")
        if self.means_by_window is not None:
            self.means_ = np.array(self.means_by_window[window])
        if self.transitions_by_window is not None:
            self.transmat_ = np.array(self.transitions_by_window[window])
        if window in self.failures and self.failure_phase == "forecast":
            # Force a late failure when the loop reads the next-state probabilities.
            self.transmat_ = np.empty((0, 0))
        return self

    def predict(self, features):
        self.predict_inputs.append(features.copy())
        window = len(self.fit_inputs) - 1
        if window in self.failures and self.failure_phase == "predict":
            raise RuntimeError("scripted prediction failure")
        state = self.states[window]
        # Earlier decoded states deliberately differ from the final observation.
        decoded = np.full(len(features), 1 - state, dtype=int)
        decoded[-1] = state
        return decoded


@pytest.fixture
def feature_frame():
    # Store columns in a different order from the expected HMM features.
    return pd.DataFrame(
        {
            "Range": [0.11, 0.12, 0.13, 0.14, 0.15],
            "Returns": [-0.01, 0.02, 0.03, -0.04, 0.05],
            "Close": [100.0, 102.0, 105.0, 101.0, 106.0],
        },
        index=pd.DatetimeIndex(
            ["2024-01-02", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-10"],
            name="Date",
        ),
    )


def test_import_does_not_download_fit_plot_or_evaluate(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("Import unexpectedly started the application workflow")

    monkeypatch.setattr(hmm_workflow.yf, "download", unexpected)
    monkeypatch.setattr(hmm_workflow.hmm, "GaussianHMM", unexpected)
    monkeypatch.setattr(hmm_workflow.plt, "show", unexpected)
    monkeypatch.setattr(sys.modules["evaluation"], "evaluate_and_maybe_save", unexpected)

    namespace = runpy.run_path(hmm_workflow.__file__, run_name="hmm_import_test")

    assert callable(namespace["main"])
    assert callable(namespace["run_rolling_window"])
    assert capsys.readouterr().out == ""


def test_prepare_rolling_frame_keeps_window_size_warmup_before_cutoff():
    index = pd.date_range("2025-08-25", periods=8, freq="D")
    frame = pd.DataFrame({"Close": range(8)}, index=index)

    rolling = hmm_workflow.prepare_rolling_frame(frame, "2025-09-01", 3)

    assert rolling.index[:3].equals(index[4:7])
    assert rolling.index[3:].equals(index[7:])
    assert rolling.index[3] == pd.Timestamp("2025-09-01")


def test_prepare_rolling_frame_rejects_missing_warmup_or_evaluation():
    index = pd.date_range("2025-08-30", periods=3, freq="D")
    frame = pd.DataFrame({"Close": range(3)}, index=index)

    with pytest.raises(RuntimeError, match="Insufficient historical data"):
        hmm_workflow.prepare_rolling_frame(frame, "2025-09-01", 3)

    with pytest.raises(RuntimeError, match="No trading days"):
        hmm_workflow.prepare_rolling_frame(frame.iloc[:0], "2025-09-01", 0)


def test_two_state_regime_plot_uses_bullish_green_and_bearish_red(monkeypatch):
    frame = pd.DataFrame(
        {"Close": [100.0, 101.0, 99.0]},
        index=pd.date_range("2025-01-01", periods=3),
    )
    plotted = []

    monkeypatch.setattr(hmm_workflow.plt, "figure", lambda **kwargs: None)
    monkeypatch.setattr(
        hmm_workflow.plt,
        "plot",
        lambda *args, **kwargs: plotted.append(kwargs),
    )
    monkeypatch.setattr(hmm_workflow.plt, "legend", lambda: None)
    monkeypatch.setattr(hmm_workflow.plt, "title", lambda *args: None)
    monkeypatch.setattr(hmm_workflow.plt, "show", lambda: None)

    hmm_workflow.plot_regimes(
        frame,
        states=[0, 1, 0],
        bull_mask=[False, True, False],
        title="test",
        data_set="SPY",
        colors=["blue", "orange"],
        n_components=2,
    )

    assert [plot["color"] for plot in plotted] == ["grey", "green", "red"]
    assert [plot["label"] for plot in plotted] == ["SPY", "Bullish", "Bearish"]


def test_rolling_window_uses_past_features_and_decodes_through_current_day(feature_frame):
    model = _ScriptedHMM()
    original = feature_frame.copy(deep=True)
    initial_bull_regimes = [0]

    results = hmm_workflow.run_rolling_window(model, feature_frame, 2, 0.07, 0, initial_bull_regimes)

    expected_features = np.array([
        [-0.01, 0.11], [0.02, 0.12], [0.03, 0.13], [-0.04, 0.14], [0.05, 0.15]
    ])
    assert len(model.fit_inputs) == 3
    assert len(model.predict_inputs) == 3
    for window in range(3):
        np.testing.assert_array_equal(model.fit_inputs[window], expected_features[window:window + 2])
        np.testing.assert_array_equal(model.predict_inputs[window], expected_features[window:window + 3])
    assert results["states"] == [0, 1, 0]
    assert results["signals"] == [1, 0, 1]
    assert initial_bull_regimes == [0]
    pd.testing.assert_frame_equal(feature_frame, original)


def test_rolling_window_scores_previous_forecasts_against_observed_returns(feature_frame):
    results = hmm_workflow.run_rolling_window(_ScriptedHMM(), feature_frame, 2, 0.07, 0, [0])

    # Initial bull forecast: +0.8 on an up day. Next bull forecast: -0.8
    # on a down day. State 1 then forecasts bear with confidence 0.7: -0.7 on an up day.
    assert results == {
        "run_count": 3,
        "signals": [1, 0, 1],
        "states": [0, 1, 0],
        "exception_list": [],
        "empty_bull_regime_windows": [],
        "model_score": pytest.approx(-0.7),
        "correct_predictions": 1,
        "scored_count": 3,
    }


@pytest.mark.parametrize(
    ("bull_probability", "observed_return", "expected_score", "expected_correct"),
    [
        (0.2, 0.1, -0.8, 0),
        (0.2, 0.0, 0.8, 1),
        (0.2, -0.1, 0.8, 1),
        (0.5, 0.1, 0.5, 1),
        (0.5, 0.0, -0.5, 0),
        (0.8, 0.1, 0.8, 1),
        (0.8, -0.1, -0.8, 0),
    ],
)
def test_forecast_threshold_confidence_and_zero_return_policy(
    feature_frame, bull_probability, observed_return, expected_score, expected_correct
):
    frame = feature_frame.iloc[:3].copy()
    frame.loc[frame.index[-1], "Returns"] = observed_return
    model = _ScriptedHMM(states=(0,))
    model.transmat_[0] = [bull_probability, 1.0 - bull_probability]

    results = hmm_workflow.run_rolling_window(model, frame, 2, 0.07, 0, [0])

    assert results["model_score"] == pytest.approx(expected_score)
    assert results["correct_predictions"] == expected_correct
    assert results["scored_count"] == 1


@pytest.mark.parametrize(
    ("initial_state", "bull_regimes", "expected_score"),
    [(1, [0], -0.7), (0, [1], -0.8), (0, [], -1.0)],
    ids=["initial-state-one", "initial-bull-label-one", "initial-no-bull-regimes"],
)
def test_initial_forecast_uses_supplied_state_and_bull_regimes(
    feature_frame, initial_state, bull_regimes, expected_score
):
    results = hmm_workflow.run_rolling_window(
        _ScriptedHMM(states=(0,)), feature_frame.iloc[:3], 2, 0.07, initial_state, bull_regimes
    )

    assert results["model_score"] == pytest.approx(expected_score)
    assert results["correct_predictions"] == 0


def test_forecast_sums_probabilities_across_all_bull_regimes(feature_frame):
    model = _ScriptedHMM(states=(0,))
    model.means_ = np.array([[0.01, 0.02], [0.02, 0.03], [-0.01, 0.05]])
    model.transmat_ = np.array([[0.35, 0.25, 0.40], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]])

    results = hmm_workflow.run_rolling_window(model, feature_frame.iloc[:3], 2, 0.07, 0, [0, 1])

    # The most likely individual next state is bearish, but total bull probability is 0.6.
    assert results["model_score"] == pytest.approx(0.6)
    assert results["correct_predictions"] == 1


def test_state_label_changes_between_fits_do_not_change_directional_scores(feature_frame):
    baseline = _ScriptedHMM()
    means = baseline.means_.copy()
    transitions = baseline.transmat_.copy()
    relabeled = _ScriptedHMM(
        states=(1, 1, 1),
        means_by_window=[means[::-1], means, means[::-1]],
        transitions_by_window=[transitions[::-1, ::-1], transitions, transitions[::-1, ::-1]],
    )

    expected = hmm_workflow.run_rolling_window(baseline, feature_frame, 2, 0.07, 0, [0])
    actual = hmm_workflow.run_rolling_window(relabeled, feature_frame, 2, 0.07, 0, [0])

    assert actual["states"] == [1, 1, 1]
    assert actual["signals"] == expected["signals"]
    assert actual["model_score"] == pytest.approx(expected["model_score"])
    assert actual["correct_predictions"] == expected["correct_predictions"]
    assert actual["scored_count"] == expected["scored_count"]


@pytest.mark.parametrize(
    ("threshold", "expected_signals", "empty_windows", "expected_score"),
    [(0.07, [1, 0, 1], [3], -1.0), (0.09, [1, 1, 1], [], 0.7)],
)
def test_refits_recompute_bull_regimes_with_requested_volatility_threshold(
    feature_frame, threshold, expected_signals, empty_windows, expected_score
):
    model = _ScriptedHMM(means_by_window=[
        [[0.01, 0.02], [-0.01, 0.03]],
        [[-0.01, 0.02], [0.01, 0.08]],
        [[0.01, 0.02], [-0.01, 0.03]],
    ])

    results = hmm_workflow.run_rolling_window(model, feature_frame, 2, threshold, 0, [0])

    assert results["signals"] == expected_signals
    assert results["empty_bull_regime_windows"] == empty_windows
    assert results["model_score"] == pytest.approx(expected_score)


@pytest.mark.parametrize("failure_phase", ["fit", "predict"])
@pytest.mark.parametrize(
    ("failures", "states", "signals", "scored_count", "correct_count", "score"),
    [
        ((0,), [0, 1, 0], [0, 0, 1], 1, 0, -0.7),
        ((1,), [0, 0, 0], [1, 1, 1], 1, 1, 0.8),
        ((1, 2), [0, 0, 0], [1, 1, 1], 1, 1, 0.8),
        ((0, 1), [0, 0, 0], [0, 0, 1], 0, 0, 0.0),
        ((0, 1, 2), [0, 0, 0], [0, 0, 0], 0, 0, 0.0),
    ],
    ids=["first-window", "middle-window", "consecutive", "recovery", "all-windows"],
)
def test_failures_fall_back_once_and_skip_unavailable_forecasts(
    feature_frame, failure_phase, failures, states, signals, scored_count, correct_count, score
):
    model = _ScriptedHMM(failures=failures, failure_phase=failure_phase)

    results = hmm_workflow.run_rolling_window(model, feature_frame, 2, 0.07, 0, [0])

    assert results["states"] == states
    assert results["signals"] == signals
    assert results["exception_list"] == [window + 2 for window in failures]
    assert results["run_count"] == 3
    assert results["scored_count"] == scored_count
    assert results["correct_predictions"] == correct_count
    assert results["model_score"] == pytest.approx(score)


@pytest.mark.parametrize("row_count", [0, 2], ids=["empty", "history-only"])
def test_no_evaluation_observations_return_empty_diagnostics(feature_frame, row_count):
    model = _ScriptedHMM(states=())

    results = hmm_workflow.run_rolling_window(model, feature_frame.iloc[:row_count], 2, 0.07, 0, [0])

    assert results == {
        "run_count": 0, "signals": [], "states": [], "exception_list": [],
        "empty_bull_regime_windows": [], "model_score": 0,
        "correct_predictions": 0, "scored_count": 0,
    }
    assert model.fit_inputs == []
    assert model.predict_inputs == []


def test_appending_future_observations_preserves_existing_outputs(feature_frame):
    original_model = _ScriptedHMM(states=(0, 1))
    extended_model = _ScriptedHMM(states=(0, 1, 0))

    original = hmm_workflow.run_rolling_window(original_model, feature_frame.iloc[:4], 2, 0.07, 0, [0])
    extended = hmm_workflow.run_rolling_window(extended_model, feature_frame, 2, 0.07, 0, [0])

    assert original["signals"] == extended["signals"][:2]
    assert original["states"] == extended["states"][:2]
    for before, after in zip(original_model.predict_inputs, extended_model.predict_inputs[:2]):
        np.testing.assert_array_equal(before, after)


def test_late_forecast_failure_still_emits_one_output_per_window(feature_frame):
    model = _ScriptedHMM(states=(0,), failures=(0,), failure_phase="forecast")

    results = hmm_workflow.run_rolling_window(model, feature_frame.iloc[:3], 2, 0.07, 0, [0])

    assert results["exception_list"] == [2]
    assert len(results["signals"]) == results["run_count"] == 1
    assert len(results["states"]) == results["run_count"]
