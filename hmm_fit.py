# HMM fit
# "slim" version of program that runs n models and prints the latest results, no plots

import functions

import numpy as np
import pandas as pd
import yfinance as yf
from hmmlearn import hmm
from datetime import datetime

import time

# TODO list:
# - Use highest-scoring models (win rate and Sharpe) and iterate
#   - Run baseline strategies and trading algorithms to see how model performs
#   - Iterate and use top N in another round of modeling until target is achieved
#       - Target a higher Sharpe with model than buy-and-hold for provided dataset
#       - Return best model if X number of iterations have not produced a winner
# - Add ability to save or recall model for later use


def run_rolling_window(model, full_df, window_size, initial_state, train_bull_regimes):
    """Refit and score one candidate on an already-prepared feature frame.

    Bull regimes use positive mean returns, matching this script's original
    policy. Mutates the supplied model and rejects runs with no scored forecasts.
    """
    # now before rolling window, check the model's prediction
    # get the transitional matrix for the final state
    test_prediction_final = initial_state
    test_transmat_final = model.transmat_[test_prediction_final]

    run_count = 0
    signals = []
    states = []
    exception_list = []

    # use prediction from test data
    forecast_bull_probability = float(test_transmat_final[train_bull_regimes].sum())
    forecast_bull = forecast_bull_probability >= 0.5
    forecast_confidence = max(forecast_bull_probability, 1.0 - forecast_bull_probability)
    model_score = 0
    correct_predictions = 0
    scored_count = 0

    for i in range(window_size, len(full_df)):
        run_count += 1
        X_train = full_df.iloc[i-window_size:i][['Returns', 'Range']].values
        current_features = full_df.iloc[i:i+1][['Returns', 'Range']].values

        try:
            model.fit(X_train)
            current_state = model.predict(np.vstack((X_train, current_features)))[-1]

            positive_return_regimes = np.where(model.means_[:, 0] > 0)[0]
            bull_regimes = []
            for regime in positive_return_regimes:
                bull_regimes.append(regime)

            signal = 1 if current_state in bull_regimes else 0

            # Score yesterday's direction forecast against today's observed return.
            if forecast_bull is not None:
                actual_up = float(full_df['Returns'].iloc[i]) > 0
                correct = forecast_bull == actual_up
                correct_predictions += int(correct)
                model_score += forecast_confidence if correct else -forecast_confidence
                scored_count += 1
            # Forecast the next day's direction using this fit's state labels.
            next_probabilities = model.transmat_[current_state]
            forecast_bull_probability = float(next_probabilities[bull_regimes].sum())
            forecast_bull = forecast_bull_probability >= 0.5
            forecast_confidence = max(forecast_bull_probability, 1.0 - forecast_bull_probability)

            # Record successful output only after the window's forecasting work finishes.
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

    return {
        "run_count": run_count,
        "signals": signals,
        "states": states,
        "exception_list": exception_list,
        "model_score": model_score,
        "correct_predictions": correct_predictions,
        "scored_count": scored_count,
        "win_rate": win_rate,
    }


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


def main():
    # use SPY (S&P 500 ETF) for a good mix of regimes
    data_set = "SPY"

    # pick a good start date, far back enough to give the model lots of initial data
    start_date = "2019-01-01"
    end_date = "2025-01-01"

    # interval of less than 1d if start - end < 60 days
    interval = "1d"

    # number of models to run
    # seems to be 1 model ~= 3.23s total runtime
    # (refactor had it down to 1.97s)
    max_model_count = 16
    if max_model_count <= 0:
        raise ValueError("max_model_count must be positive.")

    # we'll do a 1-year rolling window
    # 252 trading days in a year
    window_size = 252

    data = yf.download(data_set, start=start_date, end=end_date, interval=interval)
    if data is not None:
        data = functions.flatten_yfinance_columns(data)

    # separate dataset into training and testing data
    if data is None or data.empty:
        raise RuntimeError("No initial market data returned.")
    train_size = int(len(data) * 0.70)
    train_data = data[:train_size].copy()
    test_data = data[train_size:].copy()
    if len(train_data) < 4 or len(test_data) < 2:
        raise RuntimeError("Insufficient initial market data to train and test the HMM.")

    # more data
    last_date = test_data.index[-1].strftime("%Y-%m-%d")
    most_recent_date = datetime.today().strftime("%Y-%m-%d")
    new_data = yf.download(data_set, start=last_date)
    if new_data is None:
        raise RuntimeError("No recent market data returned.")
    new_data = functions.flatten_yfinance_columns(new_data)

    # using returns and volatility:
    train_data['Returns'], train_data['Range'] = functions.get_two_state_data(train_data)

    # hmmlearn expects a 2D array of shape (n_samples, n_features)
    X = functions.get_two_state_values(train_data)
    if len(X) < 3:
        raise RuntimeError("Insufficient training observations after feature creation.")

    # prepare the test features (must be the same columns as training)
    test_data['Returns'], test_data['Range'] = functions.get_two_state_data(test_data)

    X_test = functions.get_two_state_values(test_data)
    if len(X_test) < 1:
        raise RuntimeError("No test observations remain after feature creation.")

    # combine with a bit of old data so the first "new" prediction has a training window
    # use most recent trading year from old data

    # drop the 'Returns' and 'Range' columns from the tail of test_data
    # so they don't create NaN columns in the new_data section during concat
    # then concatenate and remove duplicates (the overlapping last_date)
    buffer_data = test_data.tail(window_size + 1)[['Open', 'High', 'Low', 'Close', 'Volume']]
    if len(buffer_data) < window_size + 1:
        raise RuntimeError("Insufficient historical data for the rolling window.")
    # doing iloc and copy as suggested makes the model quicker, but seems to drop values
    # buffer_data = test_data.iloc[window_size:][['Open', 'High', 'Low', 'Close', 'Volume']].copy()
    full_df = pd.concat([buffer_data, new_data])
    full_df = full_df[~full_df.index.duplicated(keep='last')]
    full_df['Returns'], full_df['Range'] = functions.get_two_state_data(full_df)
    if len(full_df) <= window_size:
        raise RuntimeError("No new trading days are available for rolling evaluation.")

    # number of market regimes
    n_components = 2
    # "full" allows features to correlate within a state
    # "diag" allows features to be modeled w/o diagonal correlation
    covariance_type = "full"
    # number of model iterations
    n_iter = 100
    # add min_covar to prevent "non-positive definite" error
    min_covar=1e-4
    # use Viterbi algorithm
    algorithm = "viterbi"
    # "" keeps set variables
    # "stmc" reinitializes parameters each time
    init_params = "stmc"

    model_number = 0
    model_list = []
    score_list = []
    win_rate_list = []
    signals_and_states = []

    # before loop, start time
    start = time.time()

    while model_number < max_model_count:

        model = hmm.GaussianHMM(
            n_components=n_components,
            covariance_type=covariance_type,
            min_covar=min_covar,
            n_iter=n_iter,
            algorithm=algorithm,
            init_params=init_params
        )
        model.fit(X)

        # model estimates which "hidden state" generated the data for each day
        hidden_states = functions.causal_states(model, X)

        # add states back to the dataframe for analysis
        train_data['State'] = hidden_states

        positive_return_regimes = np.where(model.means_[:, 0] > 0)[0]

        train_bull_regimes = []
        for i in positive_return_regimes:
            train_bull_regimes.append(i)

        # predict uses the existing model parameters to predict the next state
        test_states = functions.causal_states(model, X_test, history=X)
        test_data['State'] = test_states

        # next phase - rolling window and walk-forward
        # roll up to present day;
        # guess latest regime for most recent market close;
        # compare with actual results for a final test.
        # then apply model to the next day?

        # flatten MultiIndex columns if they exist
        # if isinstance(new_data.columns, pd.MultiIndex):
        #     new_data.columns = new_data.columns.get_level_values(0)

        rolling = run_rolling_window(
            model, full_df, window_size, test_states[-1], train_bull_regimes
        )
        run_count = rolling["run_count"]
        signals = rolling["signals"]
        states = rolling["states"]
        exception_list = rolling["exception_list"]
        model_score = rolling["model_score"]
        correct_predictions = rolling["correct_predictions"]
        scored_count = rolling["scored_count"]
        win_rate = rolling["win_rate"]

        model_list.append(model)
        score_list.append(model_score)
        win_rate_list.append(win_rate)
        signals_and_states.append((signals, states))

        # add model number and continue loop
        model_number += 1

    end = time.time()

    winning = select_best_model(model_list, win_rate_list, signals_and_states)
    high_index = winning["index"]
    high_model = winning["model"]
    model = high_model
    winning_signals = winning["signals"]
    winning_states = winning["states"]

    print(f"\nRun time: {end - start:.2f}s")
    print(f"Model count: {len(model_list)}")
    print(f"Winning model: {high_index}")
    print(f"High score: {score_list[high_index]:.2f}")
    print(f"Highest directional forecast accuracy: {win_rate_list[high_index]:.2%}")

    # set new bullish states in case they've changed
    # special case if all regimes are bull regimes? Redo, grab next model, or just notate it?
    winning_positive_return_regimes = np.where(model.means_[:, 0] > 0)[0]
    winning_bull_regimes = []
    for i in winning_positive_return_regimes:
        winning_bull_regimes.append(i)

    # Add the signals and states to dataframe
    full_results = full_df.copy()
    new_results = full_results.iloc[window_size:].copy() # avoid SettingWithCopyWarning
    new_results['Signal'] = winning_signals
    new_results['State'] = winning_states

    # Get the latest state decoded during the winning rolling run.
    most_recent_state = winning_states[-1]

    # access the transition matrix
    # a matrix of [Current State, Next State] probabilities
    # shape is (n_components, n_components)
    transition_matrix = model.transmat_

    # find the most likely next state
    probs_for_next_state = transition_matrix[most_recent_state]
    next_predicted_state = np.argmax(probs_for_next_state)

    # check if future state is bullish
    is_bullish = 1 if next_predicted_state in winning_bull_regimes else 0

    # print means and variances
    print("\nMeans and variances of each state:")
    for i in range(model.n_components):
        print(f"State {i}{" (Bullish)" if i in winning_bull_regimes else ""}:")
        print(f"  Mean Returns: {model.means_[i][0]:.5f}")
        print(f"  Mean Volatility: {model.means_[i][1]:.5f}")

    # print table of recent states and prediction
    functions.print_most_recent_dates_and_states_table(10, data_set, new_results, winning_bull_regimes)

    print(f"Most recent date used: {new_results.index[-1].strftime("%Y-%m-%d")}")
    print(f"Model prediction of most recent state: {most_recent_state}")
    print("Probabilities for tomorrow:")

    for i in range(0, probs_for_next_state.size):
        print(f"  State {i}{" (Bullish)" if i in winning_bull_regimes else ""}: {probs_for_next_state[i]:.2%}")

    print(f"Predicted state for {data_set} tomorrow: {next_predicted_state}")
    print(f"Action for {data_set} Tomorrow: {'🚀 BUY BUY BUY' if is_bullish else '💰 SELL SELL SELL'}")


if __name__ == "__main__":
    main()
