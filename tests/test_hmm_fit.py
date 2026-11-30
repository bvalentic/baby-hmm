import copy
import os
import runpy
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import hmm_fit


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
            self.transmat_ = np.empty((0, 0))
        return self

    def predict(self, features):
        self.predict_inputs.append(features.copy())
        window = len(self.fit_inputs) - 1
        if window in self.failures and self.failure_phase == "predict":
            raise RuntimeError("scripted prediction failure")
        state = self.states[window]
        decoded = np.full(len(features), 1 - state, dtype=int)
        decoded[-1] = state
        return decoded


@pytest.fixture
def feature_frame():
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


def test_import_does_not_download_or_construct_models(monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("Import unexpectedly started the model workflow")

    monkeypatch.setattr(hmm_fit.yf, "download", unexpected)
    monkeypatch.setattr(hmm_fit.hmm, "GaussianHMM", unexpected)

    namespace = runpy.run_path(hmm_fit.__file__, run_name="hmm_fit_import_test")

    assert callable(namespace["main"])
    assert callable(namespace["run_rolling_window"])
    assert callable(namespace["select_best_model"])
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("data", [None, pd.DataFrame()], ids=["none", "empty"])
def test_main_rejects_missing_initial_market_data(monkeypatch, data):
    monkeypatch.setattr(hmm_fit.yf, "download", lambda *args, **kwargs: data)

    with pytest.raises(RuntimeError, match="No initial market data returned"):
        hmm_fit.main()


@pytest.mark.parametrize("row_count", [1, 4, 5])
def test_main_rejects_insufficient_train_test_history(monkeypatch, row_count):
    data = pd.DataFrame({"Close": [100.0] * row_count})
    monkeypatch.setattr(hmm_fit.yf, "download", lambda *args, **kwargs: data)

    with pytest.raises(RuntimeError, match="Insufficient initial market data"):
        hmm_fit.main()


def test_rolling_fits_exclude_current_day_and_decoding_includes_it(feature_frame):
    original = feature_frame.copy(deep=True)
    bull_regimes = [0]
    model = _ScriptedHMM()

    results = hmm_fit.run_rolling_window(model, feature_frame, 2, 0, bull_regimes)

    expected_features = np.array([
        [-0.01, 0.11], [0.02, 0.12], [0.03, 0.13], [-0.04, 0.14], [0.05, 0.15]
    ])
    assert len(model.fit_inputs) == len(model.predict_inputs) == 3
    for window in range(3):
        np.testing.assert_array_equal(model.fit_inputs[window], expected_features[window:window + 2])
        np.testing.assert_array_equal(model.predict_inputs[window], expected_features[window:window + 3])
    assert results["signals"] == [1, 0, 1]
    assert results["states"] == [0, 1, 0]
    assert bull_regimes == [0]
    pd.testing.assert_frame_equal(feature_frame, original)


def test_previous_forecasts_are_scored_against_observed_return_direction(feature_frame):
    results = hmm_fit.run_rolling_window(_ScriptedHMM(), feature_frame, 2, 0, [0])

    # Correct bull forecast (+0.8), incorrect bull forecast (-0.8),
    # then an incorrect bear forecast (-0.7).
    assert results == {
        "run_count": 3, "signals": [1, 0, 1], "states": [0, 1, 0],
        "exception_list": [], "model_score": pytest.approx(-0.7),
        "correct_predictions": 1, "scored_count": 3, "win_rate": pytest.approx(1 / 3),
    }


@pytest.mark.parametrize(
    ("bull_probability", "observed_return", "expected_score", "correct"),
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
    feature_frame, bull_probability, observed_return, expected_score, correct
):
    frame = feature_frame.iloc[:3].copy()
    frame.loc[frame.index[-1], "Returns"] = observed_return
    model = _ScriptedHMM(states=(0,))
    model.transmat_[0] = [bull_probability, 1.0 - bull_probability]

    results = hmm_fit.run_rolling_window(model, frame, 2, 0, [0])

    assert results["model_score"] == pytest.approx(expected_score)
    assert results["correct_predictions"] == correct
    assert results["scored_count"] == 1
    assert results["win_rate"] == correct


@pytest.mark.parametrize(
    ("initial_state", "bull_regimes", "expected_score"),
    [(1, [0], -0.7), (0, [1], -0.8), (0, [], -1.0)],
    ids=["initial-state-one", "initial-bull-label-one", "no-initial-bull-regimes"],
)
def test_initial_forecast_uses_supplied_state_and_regime_labels(
    feature_frame, initial_state, bull_regimes, expected_score
):
    results = hmm_fit.run_rolling_window(
        _ScriptedHMM(states=(0,)), feature_frame.iloc[:3], 2, initial_state, bull_regimes
    )

    assert results["model_score"] == pytest.approx(expected_score)
    assert results["win_rate"] == 0.0


def test_forecast_sums_probability_of_all_bull_regimes(feature_frame):
    model = _ScriptedHMM(states=(0,))
    model.means_ = np.array([[0.01, 0.02], [0.02, 0.20], [-0.01, 0.03]])
    model.transmat_ = np.array([[0.35, 0.25, 0.40], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]])

    results = hmm_fit.run_rolling_window(model, feature_frame.iloc[:3], 2, 0, [0, 1])

    assert results["model_score"] == pytest.approx(0.6)
    assert results["win_rate"] == 1.0


def test_each_refit_uses_positive_returns_without_a_volatility_cutoff(feature_frame):
    model = _ScriptedHMM(means_by_window=[
        [[0.01, 0.10], [-0.01, 0.02]],
        [[0.0, 0.02], [0.01, 0.20]],
        [[-0.01, 0.01], [0.0, 0.01]],
    ])

    results = hmm_fit.run_rolling_window(model, feature_frame, 2, 0, [0])

    assert results["states"] == [0, 1, 0]
    assert results["signals"] == [1, 1, 0]
    assert results["model_score"] == pytest.approx(0.7)
    assert results["win_rate"] == pytest.approx(2 / 3)


def test_changing_state_labels_between_fits_preserves_directional_accuracy(feature_frame):
    baseline = _ScriptedHMM()
    means = baseline.means_.copy()
    transitions = baseline.transmat_.copy()
    relabeled = _ScriptedHMM(
        states=(1, 1, 1),
        means_by_window=[means[::-1], means, means[::-1]],
        transitions_by_window=[transitions[::-1, ::-1], transitions, transitions[::-1, ::-1]],
    )

    expected = hmm_fit.run_rolling_window(baseline, feature_frame, 2, 0, [0])
    actual = hmm_fit.run_rolling_window(relabeled, feature_frame, 2, 0, [0])

    assert actual["states"] == [1, 1, 1]
    assert actual["signals"] == expected["signals"]
    assert actual["model_score"] == pytest.approx(expected["model_score"])
    assert actual["correct_predictions"] == expected["correct_predictions"]
    assert actual["scored_count"] == expected["scored_count"]
    assert actual["win_rate"] == expected["win_rate"]


@pytest.mark.parametrize("failure_phase", ["fit", "predict"])
@pytest.mark.parametrize(
    ("failures", "states", "signals", "correct", "score", "win_rate"),
    [
        ((0,), [0, 1, 0], [0, 0, 1], 0, -0.7, 0.0),
        ((1,), [0, 0, 0], [1, 1, 1], 1, 0.8, 1.0),
        ((1, 2), [0, 0, 0], [1, 1, 1], 1, 0.8, 1.0),
    ],
    ids=["first-window", "middle-window", "consecutive"],
)
def test_failures_reuse_previous_output_and_exclude_unavailable_forecasts(
    feature_frame, failure_phase, failures, states, signals, correct, score, win_rate
):
    model = _ScriptedHMM(failures=failures, failure_phase=failure_phase)

    results = hmm_fit.run_rolling_window(model, feature_frame, 2, 0, [0])

    assert results["states"] == states
    assert results["signals"] == signals
    assert results["exception_list"] == [window + 2 for window in failures]
    assert results["run_count"] == 3
    assert results["scored_count"] == 1
    assert results["correct_predictions"] == correct
    assert results["model_score"] == pytest.approx(score)
    assert results["win_rate"] == win_rate


@pytest.mark.parametrize("failure_phase", ["fit", "predict"])
@pytest.mark.parametrize("failures", [(0, 1), (0, 1, 2)], ids=["recovery-without-forecast", "all-fail"])
def test_candidate_without_scored_forecasts_is_rejected(feature_frame, failures, failure_phase):
    model = _ScriptedHMM(failures=failures, failure_phase=failure_phase)

    with pytest.raises(RuntimeError, match="No rolling forecasts were scored successfully"):
        hmm_fit.run_rolling_window(model, feature_frame, 2, 0, [0])

    assert len(model.fit_inputs) == 3


@pytest.mark.parametrize("row_count", [0, 2], ids=["empty", "history-only"])
def test_candidate_without_evaluation_observations_is_rejected(feature_frame, row_count):
    model = _ScriptedHMM(states=())

    with pytest.raises(RuntimeError, match="No rolling forecasts were scored successfully"):
        hmm_fit.run_rolling_window(model, feature_frame.iloc[:row_count], 2, 0, [0])

    assert model.fit_inputs == []
    assert model.predict_inputs == []


@pytest.mark.parametrize(
    ("win_rates", "winner"),
    [([0.25, 0.75, 0.5], 1), ([0.75, 0.75, 0.5], 0),
     ([0.1, 0.2, 0.9], 2), ([0.0, 0.0, 0.0], 0), ([0.4], 0)],
    ids=["middle-wins", "tie-keeps-first", "last-wins", "all-zero", "single-candidate"],
)
def test_selection_returns_winner_and_matching_outputs_without_mutating_inputs(win_rates, winner):
    models = [object() for _ in win_rates]
    outputs = [([index % 2, 1], [index, index + 1]) for index in range(len(models))]
    original_outputs = copy.deepcopy(outputs)
    original_rates = win_rates.copy()

    results = hmm_fit.select_best_model(models, win_rates, outputs)

    assert results == {
        "index": winner, "model": models[winner],
        "signals": original_outputs[winner][0], "states": original_outputs[winner][1],
    }
    assert results["model"] is models[winner]
    assert outputs == original_outputs
    assert win_rates == original_rates


def test_selection_prefers_accuracy_over_confidence_weighted_score(feature_frame):
    frame = pd.concat([
        feature_frame,
        pd.DataFrame({"Range": [0.16], "Returns": [-0.06], "Close": [100.0]},
                     index=pd.DatetimeIndex(["2024-01-11"], name="Date")),
    ])

    def transitions(bull_probability):
        return [[bull_probability, 1.0 - bull_probability], [0.3, 0.7]]

    accurate = _ScriptedHMM(
        states=(0, 0, 0, 0),
        transitions_by_window=[transitions(p) for p in [0.49, 0.51, 0.99, 0.99]],
    )
    accurate.transmat_ = np.array(transitions(0.51))
    confident = _ScriptedHMM(
        states=(0, 0, 0, 0),
        transitions_by_window=[transitions(p) for p in [0.51, 0.99, 0.51, 0.51]],
    )
    confident.transmat_ = np.array(transitions(0.99))
    models = [confident, accurate]
    trials = [hmm_fit.run_rolling_window(model, frame, 2, 0, [0]) for model in models]

    selected = hmm_fit.select_best_model(
        models, [trial["win_rate"] for trial in trials],
        [(trial["signals"], trial["states"]) for trial in trials],
    )

    assert trials[0]["model_score"] == pytest.approx(0.96)
    assert trials[1]["model_score"] == pytest.approx(0.54)
    assert trials[0]["win_rate"] == 0.5
    assert trials[1]["win_rate"] == 0.75
    assert selected["model"] is accurate
    assert selected["index"] == 1


def test_future_observations_do_not_change_existing_signals_or_states(feature_frame):
    original_model = _ScriptedHMM(states=(0, 1))
    extended_model = _ScriptedHMM(states=(0, 1, 0))

    original = hmm_fit.run_rolling_window(original_model, feature_frame.iloc[:4], 2, 0, [0])
    extended = hmm_fit.run_rolling_window(extended_model, feature_frame, 2, 0, [0])

    assert original["signals"] == extended["signals"][:2]
    assert original["states"] == extended["states"][:2]
    for before, after in zip(original_model.predict_inputs, extended_model.predict_inputs[:2]):
        np.testing.assert_array_equal(before, after)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="A late forecasting failure appends both today's output and a fallback, duplicating the date.",
)
def test_late_forecast_failure_still_emits_one_output_per_window(feature_frame):
    model = _ScriptedHMM(states=(0,), failures=(0,), failure_phase="forecast")

    results = hmm_fit.run_rolling_window(model, feature_frame.iloc[:3], 2, 0, [0])

    assert results["exception_list"] == [2]
    assert len(results["signals"]) == results["run_count"] == 1
    assert len(results["states"]) == results["run_count"]
