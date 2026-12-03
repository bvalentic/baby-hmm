# HMM fit
# "slim" version of program that runs n models and prints the latest results, no plots

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import joblib
import numpy as np
import pandas as pd
import yfinance as yf
from hmmlearn import hmm

import baby_algo
import baselines
import functions


def run_rolling_window(model, full_df, window_size, initial_state, train_bull_regimes,
                       *, preserve_fit=False):
    """Refit and score one candidate on an already-prepared feature frame.

    Bull regimes use positive mean returns, matching this script's original
    policy. With preserve_fit, commit only successful fits and include the
    dated forecast and daily accuracy scores for the search and holdout.
    """
    signals = []
    states = []
    exception_list = []
    direction_scores = []
    last_forecast = None

    forecast_bull_probability = float(model.transmat_[initial_state][train_bull_regimes].sum())
    forecast_bull = forecast_bull_probability >= 0.5
    forecast_confidence = max(forecast_bull_probability, 1.0 - forecast_bull_probability)
    model_score = 0
    correct_predictions = 0
    scored_count = 0

    for i in range(window_size, len(full_df)):
        direction_scores.append(None)
        X_train = full_df.iloc[i-window_size:i][['Returns', 'Range']].values
        current_features = full_df.iloc[i:i+1][['Returns', 'Range']].values

        try:
            fitted = deepcopy(model) if preserve_fit else model
            fitted.fit(X_train)
            current_state = fitted.predict(np.vstack((X_train, current_features)))[-1]
            bull_regimes = np.flatnonzero(fitted.means_[:, 0] > 0).tolist()

            signal = 1 if current_state in bull_regimes else 0

            # Score yesterday's direction forecast against today's observed return.
            if forecast_bull is not None:
                actual_up = float(full_df['Returns'].iloc[i]) > 0
                correct = forecast_bull == actual_up
                correct_predictions += int(correct)
                model_score += forecast_confidence if correct else -forecast_confidence
                scored_count += 1
                direction_scores[-1] = correct
            # Forecast the next day's direction using this fit's state labels.
            next_probabilities = fitted.transmat_[current_state]
            if preserve_fit and (not np.isfinite(next_probabilities).all()
                                 or (next_probabilities < 0).any()
                                 or not np.isclose(next_probabilities.sum(), 1.0)):
                raise ValueError("Invalid next-state probabilities.")
            forecast_bull_probability = float(next_probabilities[bull_regimes].sum())
            forecast_bull = forecast_bull_probability >= 0.5
            forecast_confidence = max(forecast_bull_probability, 1.0 - forecast_bull_probability)

            if preserve_fit:
                last_forecast = {
                    "as_of": full_df.index[i].date().isoformat(),
                    "state": int(current_state),
                    "bull_regimes": bull_regimes,
                    "probabilities": next_probabilities.tolist(),
                }
                model = fitted
            signals.append(signal)
            states.append(current_state)

        except Exception as e:
            # if model fails to converge, use signal from previous day
            print(f"Exception caught on window {i}! Exception: {e}")

            signals.append(signals[-1] if signals else 0)
            states.append(states[-1] if states else 0)
            exception_list.append(i)
            forecast_bull = None
            continue

    if scored_count == 0:
        raise RuntimeError("No rolling forecasts were scored successfully.")
    win_rate = correct_predictions / scored_count

    result = {
        "run_count": len(signals),
        "signals": signals,
        "states": states,
        "exception_list": exception_list,
        "model_score": model_score,
        "correct_predictions": correct_predictions,
        "scored_count": scored_count,
        "win_rate": win_rate,
    }
    if preserve_fit:
        if last_forecast is None:
            raise RuntimeError("No rolling fit produced a usable forecast.")
        result.update(model=model, forecast=last_forecast, direction_scores=direction_scores)
    return result


def select_best_model(model_list, win_rate_list, signals_and_states):
    """Select the highest directional accuracy and its matching outputs.

    Ties retain the first candidate, matching numpy.argmax's existing behavior.
    """
    # determine winningest model and use that one
    high_index = np.argmax(win_rate_list)
    high_model = model_list[high_index]
    model = high_model
    winning_signals = signals_and_states[high_index][0]
    winning_states = signals_and_states[high_index][1]

    return {
        "index": high_index,
        "model": model,
        "signals": winning_signals,
        "states": winning_states,
    }


@dataclass(frozen=True)
class SearchSettings:
    ticker: str = "SPY"
    start_date: date = date(2019, 1, 1)
    history_end: date = date(2025, 1, 1)
    candidates_per_round: int = 16
    top_n: int = 4
    max_rounds: int = 3
    seed: int = 42


@dataclass
class Candidate:
    number: int
    historical_model: hmm.GaussianHMM
    sharpe: float
    win_rate: float

    def rank(self):
        sharpe = self.sharpe if np.isfinite(self.sharpe) else -np.inf
        return sharpe, self.win_rate, -self.number


WINDOW_SIZE = 252
BUNDLE_VERSION = 1


def prepare_data(settings, window_size):
    history = yf.download(settings.ticker, start=settings.start_date.isoformat(),
                          end=settings.history_end.isoformat(), interval="1d")
    if history is None or history.empty:
        raise RuntimeError("No initial market data returned.")
    history = functions.flatten_yfinance_columns(history)
    history = history.loc[~history.index.duplicated(keep="last")].sort_index()
    train_size = int(len(history) * 0.70)
    if train_size < 4 or len(history) - train_size < 2:
        raise RuntimeError("Insufficient initial market data to train and test the HMM.")

    train_data = history.iloc[:train_size].copy()
    functions.get_two_state_data(train_data)
    training = functions.get_two_state_values(train_data)
    if len(training) < 3 or not np.isfinite(training).all():
        raise RuntimeError("Insufficient valid training observations after feature creation.")

    test_data = history.iloc[train_size:]
    if len(test_data) < window_size + 1:
        raise RuntimeError("Insufficient historical data for the rolling window.")
    last_date = test_data.index[-1]
    recent = yf.download(settings.ticker, start=last_date.date().isoformat(), interval="1d")
    if recent is None or recent.empty:
        raise RuntimeError("No recent market data returned.")
    recent = functions.flatten_yfinance_columns(recent)

    prices = pd.concat([test_data.tail(window_size + 1), recent])
    prices = prices.loc[~prices.index.duplicated(keep="last")].sort_index()
    functions.get_two_state_data(prices)
    warmup = prices.loc[:last_date].tail(window_size)
    evaluation = prices.loc[prices.index > last_date]
    if len(warmup) < window_size:
        raise RuntimeError("Insufficient valid historical observations for the rolling window.")
    search_days = len(evaluation) * 4 // 5
    if search_days < 3 or len(evaluation) - search_days < 3:
        raise RuntimeError("Search and holdout each need at least three rolling observations.")
    full_df = pd.concat([warmup, evaluation])
    features_and_prices = full_df[["Returns", "Range", "Open", "Close"]].to_numpy()
    if not np.isfinite(features_and_prices).all() or (full_df[["Open", "Close"]] <= 0).any().any():
        raise RuntimeError("Rolling observations contain invalid features or prices.")
    return training, full_df, search_days


def fit_historical(training, rng, parent=None):
    if parent is None:
        model = hmm.GaussianHMM(
            n_components=2, covariance_type="full", min_covar=1e-4, n_iter=100,
            algorithm="viterbi", init_params="stmc", params="stmc",
            random_state=int(rng.integers(2**32)),
        )
    else:
        model = deepcopy(parent)
        noise = rng.normal(size=model.means_.shape) * (0.1 * training.std(axis=0))
        model.means_ += noise
    model.fit(training)
    model.init_params = ""
    return model


def evaluate_candidate(model, full_df, window_size):
    # Decode the last pre-evaluation bar from observations already available.
    history = functions.get_two_state_values(full_df.iloc[:window_size])
    initial_state = model.predict(history)[-1]
    bull_regimes = np.flatnonzero(model.means_[:, 0] > 0).tolist()
    return run_rolling_window(
        model, full_df, window_size, initial_state, bull_regimes, preserve_fit=True,
    )


def beats_buy_and_hold(strategy_sharpe, market_sharpe):
    return (np.isfinite(strategy_sharpe) and np.isfinite(market_sharpe)
            and strategy_sharpe > market_sharpe)


def search_models(training, search_frame, window_size, settings):
    rng = np.random.default_rng(settings.seed)
    market_returns = search_frame["Returns"].iloc[window_size + 1:]
    market_sharpe = functions.sharpe_ratio(market_returns)
    parents = []
    best = None
    attempted = 0

    for round_number in range(1, settings.max_rounds + 1):
        candidates = []
        for position in range(settings.candidates_per_round):
            attempted += 1
            parent = parents[position % len(parents)].historical_model if parents else None
            try:
                model = fit_historical(training, rng, parent)
                rolling = evaluate_candidate(model, search_frame, window_size)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                print(f"Candidate {attempted} skipped. {exc}")
                continue

            results = search_frame.iloc[window_size:].assign(Signal=rolling["signals"])
            sharpe = functions.sharpe_ratio(baby_algo.hmm_pure_strategy(results).iloc[1:])
            candidates.append(Candidate(attempted, model, sharpe, rolling["win_rate"]))

        if not candidates:
            print(f"Round {round_number} produced no usable candidates.")
            parents = []
            continue

        parents = sorted(candidates, key=Candidate.rank, reverse=True)[:settings.top_n]
        leader = parents[0]
        if best is None or leader.rank() > best.rank():
            best = leader
        print(f"Round {round_number} | {len(candidates)}/{settings.candidates_per_round} usable"
              f" | Candidate {leader.number} | Sharpe {_format_sharpe(leader.sharpe)}"
              f" | Buy-and-hold {_format_sharpe(market_sharpe)} | Win rate {leader.win_rate:.2%}")
        if beats_buy_and_hold(leader.sharpe, market_sharpe):
            return leader, True

    if best is None:
        raise RuntimeError("No usable candidate produced scored rolling forecasts.")
    return best, False


def period_metrics(results, close_history, direction_scores, seed):
    strategy = baby_algo.hmm_pure_strategy(results.copy()).iloc[1:]
    returns = results["Returns"]
    market_returns = baselines.persistence_signal(returns) * returns
    trend_positions = baselines.ma_trend_signal(close_history).shift(1).reindex(results.index)
    random_mean, random_p95 = baselines.random_walk_baseline_sharpe(
        returns, rng=np.random.default_rng(seed),
    )
    scores = [score for score in direction_scores if score is not None]
    return {
        "start": strategy.index[0].date().isoformat(),
        "end": strategy.index[-1].date().isoformat(),
        "hmm_sharpe": functions.sharpe_ratio(strategy),
        "buy_and_hold_sharpe": functions.sharpe_ratio(market_returns.iloc[1:]),
        "ma_sharpe": functions.sharpe_ratio((trend_positions * returns).iloc[1:]),
        "random_mean_sharpe": random_mean,
        "random_p95_sharpe": random_p95,
        "correct_predictions": sum(scores),
        "scored_count": len(scores),
        "buy_and_hold_value": baby_algo.buy_and_hold_pure_strategy(results)[-1],
        "moderate_value": baby_algo.signal_trader(results)[-1],
        "full_allocation_value": baby_algo.signal_trader(
            results, buy_percentage=1.0, sell_percentage=1.0,
        )[-1],
    }


def _format_sharpe(value):
    return f"{value:+.4f}" if np.isfinite(value) else "n/a"


def report_metrics(label, metrics):
    count = metrics["scored_count"]
    correct = metrics["correct_predictions"]
    win_rate = f"{correct / count:.2%} ({correct}/{count})" if count else "n/a (0 scored)"
    print(f"\n{label} | Sharpe dates {metrics['start']} through {metrics['end']}")
    print(f"  HMM Sharpe {_format_sharpe(metrics['hmm_sharpe'])}"
          f" | Buy-and-hold {_format_sharpe(metrics['buy_and_hold_sharpe'])}"
          f" | Moving average {_format_sharpe(metrics['ma_sharpe'])}")
    print(f"  Random Sharpe mean {_format_sharpe(metrics['random_mean_sharpe'])}"
          f" | 95th percentile {_format_sharpe(metrics['random_p95_sharpe'])}"
          f" | Directional win rate {win_rate}")
    print(f"  Ending value from $1,000 | Buy-and-hold ${metrics['buy_and_hold_value']:,.2f}"
          f" | Moderate ${metrics['moderate_value']:,.2f}"
          f" | Full allocation ${metrics['full_allocation_value']:,.2f}")


def report_forecast(ticker, forecast, latest_date):
    as_of = forecast["as_of"]
    stale = f" (stale, last observation {latest_date})" if as_of != latest_date else ""
    print(f"\n{ticker} next-session forecast as of {as_of}{stale}")
    print(f"  Most recent decoded state {forecast['state']}")
    for state, probability in enumerate(forecast["probabilities"]):
        bull = " (bullish)" if state in forecast["bull_regimes"] else ""
        print(f"  State {state}{bull} {probability:.2%}")
    probabilities = np.asarray(forecast["probabilities"])
    bull_probability = probabilities[forecast["bull_regimes"]].sum()
    direction = "bullish" if bull_probability >= 0.5 else "bearish"
    print(f"  Most likely state {probabilities.argmax()} | Direction {direction}"
          f" | Bullish probability {bull_probability:.2%}")


def save_bundle(path, bundle):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(bundle, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_bundle(path):
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Could not read model bundle {path}. {exc}") from exc
    if not isinstance(bundle, dict) or bundle.get("version") != BUNDLE_VERSION:
        raise ValueError(f"Unsupported model bundle format or version in {path}.")
    try:
        model = bundle["model"]
        forecast = bundle["forecast"]
        forecast_row = model.transmat_[forecast["state"]]
        if (not isinstance(model, hmm.GaussianHMM)
                or not np.array_equal(forecast_row, forecast["probabilities"])
                or forecast["bull_regimes"] != np.flatnonzero(model.means_[:, 0] > 0).tolist()):
            raise ValueError("Forecast does not match the model.")
        date.fromisoformat(forecast["as_of"])
        date.fromisoformat(bundle["latest_date"])
        if (not isinstance(bundle["ticker"], str) or not isinstance(bundle["target_met"], bool)
                or not isinstance(bundle["candidate"], int) or not isinstance(bundle["settings"], dict)):
            raise ValueError("Invalid search metadata.")
        for label in ("search", "holdout"):
            metrics = bundle[label]
            if not isinstance(metrics, dict) or not _METRIC_FIELDS <= metrics.keys():
                raise ValueError(f"Incomplete {label} metrics.")
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid model bundle in {path}. {exc}") from exc
    return bundle


_METRIC_FIELDS = {
    "start", "end", "hmm_sharpe", "buy_and_hold_sharpe", "ma_sharpe",
    "random_mean_sharpe", "random_p95_sharpe", "correct_predictions", "scored_count",
    "buy_and_hold_value", "moderate_value", "full_allocation_value",
}


def report_bundle(bundle):
    status = "target met" if bundle["target_met"] else "target missed, best candidate returned"
    print(f"\nCandidate {bundle['candidate']} | Search {status}")
    report_metrics("Search", bundle["search"])
    report_metrics("Holdout", bundle["holdout"])
    report_forecast(bundle["ticker"], bundle["forecast"], bundle["latest_date"])


def run_search(settings, window_size):
    training, full_df, search_days = prepare_data(settings, window_size)
    search_frame = full_df.iloc[:window_size + search_days]
    winner, target_met = search_models(training, search_frame, window_size, settings)

    # The selection is fixed before replay. Continuing the same walk-forward
    # path lets the first holdout fit start from the last successful search fit.
    rolling = evaluate_candidate(winner.historical_model, full_df, window_size)
    results = full_df.iloc[window_size:].assign(Signal=rolling["signals"], State=rolling["states"])
    direction_scores = rolling["direction_scores"]
    print("\nRecent rolling states")
    for day, row in results.tail(10).iterrows():
        regime = "bullish" if row["Signal"] else "bearish"
        print(f"{day.date().isoformat()} | State {int(row['State'])} | {regime}")

    return {
        "version": BUNDLE_VERSION,
        "model": rolling["model"],
        "ticker": settings.ticker,
        "settings": {**asdict(settings), "window_size": window_size},
        "candidate": winner.number,
        "target_met": target_met,
        "search": period_metrics(results.iloc[:search_days], search_frame["Close"],
                                 direction_scores[:search_days], settings.seed),
        "holdout": period_metrics(results.iloc[search_days:], full_df["Close"],
                                  direction_scores[search_days:], settings.seed),
        "forecast": rolling["forecast"],
        "latest_date": results.index[-1].date().isoformat(),
    }


def main(argv=()):
    parser = argparse.ArgumentParser(description="Search for a daily HMM or recall a saved forecast.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--save", type=Path, help="Save the selected model and dated forecast.")
    modes.add_argument("--load", type=Path, help="Recall a trusted local bundle offline.")
    search = parser.add_argument_group("search options", "See readme.md for defaults.")
    for name, convert in (
        ("ticker", str), ("start-date", date.fromisoformat), ("history-end", date.fromisoformat),
        ("candidates-per-round", int), ("top-n", int), ("max-rounds", int), ("seed", int),
    ):
        search.add_argument(f"--{name}", type=convert, default=argparse.SUPPRESS)
    options = vars(parser.parse_args(argv))
    save_path, load_path = options.pop("save"), options.pop("load")

    if load_path is not None:
        if options:
            parser.error("--load must be used on its own.")
        bundle = load_bundle(load_path)
    else:
        settings = SearchSettings(**options)
        if not settings.ticker.strip() or settings.start_date >= settings.history_end:
            parser.error("Provide a ticker and a start date before the historical end date.")
        if not 1 <= settings.top_n <= settings.candidates_per_round or settings.max_rounds < 1:
            parser.error("Round counts must be positive and --top-n must fit within a round.")
        if settings.seed < 0:
            parser.error("--seed must be nonnegative.")
        started = time.perf_counter()
        bundle = run_search(settings, WINDOW_SIZE)
        print(f"\nRun time {time.perf_counter() - started:.2f}s")
        if save_path is not None:
            save_bundle(save_path, bundle)
            print(f"Saved model to {save_path}.")

    report_bundle(bundle)
    return bundle


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
