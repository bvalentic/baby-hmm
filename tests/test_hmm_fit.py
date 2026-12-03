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


def test_late_forecast_failure_still_emits_one_output_per_window(feature_frame):
    model = _ScriptedHMM(states=(0,), failures=(0,), failure_phase="forecast")

    results = hmm_fit.run_rolling_window(model, feature_frame.iloc[:3], 2, 0, [0])

    assert results["exception_list"] == [2]
    assert len(results["signals"]) == results["run_count"] == 1
    assert len(results["states"]) == results["run_count"]


def test_failed_final_refit_keeps_matching_model_and_forecast(feature_frame):
    model = _ScriptedHMM(failures=(2,), failure_phase="forecast")
    rolling = hmm_fit.evaluate_candidate(model, feature_frame, 2)

    assert rolling["states"] == [0, 1, 1]
    assert rolling["forecast"] == {
        "as_of": "2024-01-08", "state": 1, "bull_regimes": [0],
        "probabilities": [0.3, 0.7],
    }
    np.testing.assert_array_equal(rolling["model"].transmat_[1], [0.3, 0.7])
    assert model.fit_inputs == []


def test_historical_child_is_seeded_from_an_independent_copy():
    class Trainable:
        init_params = ""
        means_ = np.array([[0.01, 0.02], [-0.01, 0.03]])

        def fit(self, training):
            self.input_means = self.means_.copy()
            return self

    parent = Trainable()
    parent.means_ = parent.means_.copy()
    original = parent.means_.copy()
    training = np.array([[0.04, 0.01], [-0.02, 0.06], [-0.04, 0.07]])
    rng = np.random.default_rng(42)
    expected = original + rng.normal(size=(2, 2)) * 0.1 * training.std(axis=0)
    child = hmm_fit.fit_historical(training, np.random.default_rng(42), parent)

    np.testing.assert_allclose(child.input_means, expected)
    np.testing.assert_array_equal(parent.means_, original)
    assert child.init_params == ""


def test_rounds_reuse_ranked_leaders_and_finish_the_winning_round(monkeypatch, feature_frame):
    settings = hmm_fit.SearchSettings(candidates_per_round=3, top_n=2, max_rounds=3)
    scores = iter([0.5, 0.4, 0.4, np.nan, 0.45, 0.6, 0.6])
    win_rates = iter([0.6, 0.8, 1.0, 0.9, 0.7, 0.7])
    parents = []

    def fit(training, rng, parent):
        parents.append(parent)
        return len(parents)

    monkeypatch.setattr(hmm_fit, "fit_historical", fit)
    monkeypatch.setattr(hmm_fit, "evaluate_candidate",
                        lambda *args: {"signals": [1, 0, 1], "win_rate": next(win_rates)})
    monkeypatch.setattr(hmm_fit.functions, "sharpe_ratio", lambda _: next(scores))

    winner, target_met = hmm_fit.search_models(None, feature_frame, 2, settings)

    assert target_met
    assert winner.number == 5
    assert parents == [None, None, None, 2, 1, 2]


@pytest.mark.parametrize("sharpe", [0.5, np.nan])
def test_exhaustion_returns_best_usable_candidate(monkeypatch, feature_frame, sharpe):
    settings = hmm_fit.SearchSettings(candidates_per_round=2, top_n=1, max_rounds=2)
    scores = iter([0.5, sharpe, sharpe, sharpe])
    candidates = iter([1, 2, 3, 4])

    def fit(training, rng, parent):
        number = next(candidates)
        if number == 2:
            raise ValueError("failed historical fit")
        return number

    monkeypatch.setattr(hmm_fit, "fit_historical", fit)
    monkeypatch.setattr(hmm_fit, "evaluate_candidate",
                        lambda model, *_: {"signals": [1, 0, 1], "win_rate": 1 / model})
    monkeypatch.setattr(hmm_fit.functions, "sharpe_ratio", lambda _: next(scores))

    winner, target_met = hmm_fit.search_models(None, feature_frame, 2, settings)

    assert not target_met
    assert winner.number == 1


def test_search_fails_clearly_when_all_candidates_fail(monkeypatch, feature_frame):
    settings = hmm_fit.SearchSettings(candidates_per_round=1, top_n=1, max_rounds=2)

    def fail(*args):
        raise RuntimeError("Failed fit")

    monkeypatch.setattr(hmm_fit, "fit_historical", fail)
    with pytest.raises(RuntimeError, match="No usable candidate"):
        hmm_fit.search_models(None, feature_frame, 2, settings)


def test_period_aligns_sharpe_returns_and_lags_trading_signals(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=56)
    closes = pd.Series(np.arange(100.0, 156.0), index=dates)
    results = pd.DataFrame({
        "Open": closes.iloc[-4:] - 0.5,
        "Close": closes.iloc[-4:],
        "Signal": [1, 0, 1, 0],
        "Returns": [0.01, 0.02, -0.03, 0.04],
    }, index=dates[-4:])
    scored = []
    random_input = []

    def random_baseline(returns, *, rng):
        random_input.append(returns.copy())
        assert rng.integers(1000) == np.random.default_rng(42).integers(1000)
        return 0.0, 1.0

    monkeypatch.setattr(hmm_fit.baselines, "random_walk_baseline_sharpe", random_baseline)
    monkeypatch.setattr(hmm_fit.functions, "sharpe_ratio", lambda values: scored.append(values) or 0.0)
    metrics = hmm_fit.period_metrics(results, closes, [True, None, False, True], 42)

    assert len(scored) == 3
    for values in scored:
        pd.testing.assert_index_equal(values.index, dates[-3:])
    np.testing.assert_allclose(scored[0], [0.02, 0.0, 0.04])
    np.testing.assert_allclose(scored[1], [0.02, -0.03, 0.04])
    np.testing.assert_allclose(scored[2], scored[1])
    pd.testing.assert_series_equal(random_input[0], results["Returns"])
    assert metrics["scored_count"] == 3
    assert metrics["correct_predictions"] == 2
    assert metrics["full_allocation_value"] != metrics["moderate_value"]


def test_holdout_returns_cannot_affect_winner(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=12)
    close = np.linspace(100.0, 102.0, len(dates))
    prices = pd.DataFrame({
        "Close": close, "Open": close - 0.5, "Range": 0.03,
        "Returns": [0.01, 0.01, 0.02, -0.01, 0.04, 0.01, -0.02, 0.03,
                    0.04, 0.01, -0.03, 0.01],
    }, index=dates)
    settings = hmm_fit.SearchSettings(candidates_per_round=2, top_n=1, max_rounds=2)
    seed_draws = []

    def fit(training, rng, parent):
        draw = int(rng.integers(100))
        seed_draws.append(draw)
        return _ScriptedHMM(states=(draw % 2, (draw + 1) % 2) * 5)

    monkeypatch.setattr(hmm_fit, "prepare_data", lambda *args: (None, prices, 6))
    monkeypatch.setattr(hmm_fit, "fit_historical", fit)
    monkeypatch.setattr(hmm_fit.baselines, "random_walk_baseline_sharpe",
                        lambda returns, *, rng: (0.0, 1.0))
    original = hmm_fit.run_search(settings, 2)
    original_draws = seed_draws[:]
    seed_draws.clear()

    prices.loc[dates[8:], "Returns"] *= -1
    changed = hmm_fit.run_search(settings, 2)

    assert changed["candidate"] == original["candidate"]
    assert changed["target_met"] == original["target_met"]
    assert changed["search"] == original["search"]
    assert changed["holdout"]["buy_and_hold_sharpe"] != original["holdout"]["buy_and_hold_sharpe"]
    assert seed_draws == original_draws


@pytest.mark.parametrize("target_met", [True, False])
def test_bundle_round_trips_and_main_recalls_offline(monkeypatch, tmp_path, capsys, target_met):
    model = hmm_fit.hmm.GaussianHMM(n_components=2, covariance_type="full")
    model.n_features = 2
    model.startprob_ = np.array([0.5, 0.5])
    model.transmat_ = np.array([[0.8, 0.2], [0.3, 0.7]])
    model.means_ = np.array([[0.01, 0.02], [-0.01, 0.03]])
    model.covars_ = np.tile(np.eye(2), (2, 1, 1))
    metrics = dict.fromkeys(hmm_fit._METRIC_FIELDS, 0)
    metrics.update(start="2024-01-02", end="2024-01-08")
    holdout = {**metrics, "hmm_sharpe": np.nan}
    bundle = {
        "version": hmm_fit.BUNDLE_VERSION, "model": model, "ticker": "SPY",
        "candidate": 4, "target_met": target_met, "settings": {},
        "search": metrics, "holdout": holdout, "latest_date": "2024-01-10",
        "forecast": {"as_of": "2024-01-08", "state": 1, "bull_regimes": [0],
                     "probabilities": [0.3, 0.7]},
    }
    path = tmp_path / "models" / "spy.joblib"
    monkeypatch.setattr(hmm_fit, "run_search", lambda *args: bundle)
    hmm_fit.main(["--save", str(path)])
    capsys.readouterr()

    def unexpected(*args):
        pytest.fail("Offline recall tried to fetch market data or run the search")

    monkeypatch.setattr(hmm_fit, "run_search", unexpected)
    monkeypatch.setattr(hmm_fit.yf, "download", unexpected)
    loaded = hmm_fit.main(["--load", str(path)])
    output = capsys.readouterr().out

    assert loaded["forecast"] == bundle["forecast"]
    assert loaded["search"] == metrics
    pd.testing.assert_series_equal(pd.Series(loaded["holdout"]), pd.Series(holdout))
    assert loaded["target_met"] is target_met
    np.testing.assert_array_equal(loaded["model"].covars_, model.covars_)
    assert "2024-01-08 (stale, last observation 2024-01-10)" in output
    assert "70.00%" in output
    assert "HMM Sharpe n/a" in output
    assert list(path.parent.iterdir()) == [path]


def test_recall_explains_missing_corrupt_and_unsupported_files(tmp_path):
    path = tmp_path / "spy.joblib"
    with pytest.raises(RuntimeError, match="Could not read model bundle"):
        hmm_fit.load_bundle(path)
    path.write_text("invalid bundle")
    with pytest.raises(RuntimeError, match="Could not read model bundle"):
        hmm_fit.load_bundle(path)
    hmm_fit.joblib.dump({"version": -1}, path)
    with pytest.raises(ValueError, match="Unsupported model bundle"):
        hmm_fit.load_bundle(path)
