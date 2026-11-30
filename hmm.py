## An HMM-based algorithmic trading system in Python
import functions
import baby_algo as algo
from evaluation import evaluate_and_maybe_save

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from hmmlearn import hmm
from datetime import datetime


# TODO list:
# - Attempt adding a third parameter, or substituting one; candidates include:
#   - Difference between last day's close and next day's open
#   - Macroeconomic indicators (interest rate, unemployment, major events)?
#   - Replace Range with better volatility estimators
#     - True Range, Parkinson, Garman-Klass)?
#   - Replace Returns with candle shape
#     - More than just Close to calculate Returns - something like (Close - Low) / (High - Low)


ROLLING_EVALUATION_START = pd.Timestamp("2025-09-01")


def prepare_rolling_frame(full_df, evaluation_start, window_size):
    """Keep a contiguous warm-up window followed by the evaluation period."""
    evaluation_start = pd.Timestamp(evaluation_start)
    warmup = full_df.loc[full_df.index < evaluation_start].tail(window_size)
    evaluation = full_df.loc[full_df.index >= evaluation_start]

    if len(warmup) < window_size:
        raise RuntimeError("Insufficient historical data before the rolling evaluation start.")
    if evaluation.empty:
        raise RuntimeError("No trading days are available for rolling evaluation.")

    return pd.concat([warmup, evaluation])


def plot_regimes(data_frame, states, bull_mask, title, data_set, colors, n_components):
    """Plot close prices with stable bullish/bearish colors for two states."""
    states = np.asarray(states)
    bull_mask = np.asarray(bull_mask, dtype=bool)

    if len(states) != len(data_frame) or len(bull_mask) != len(data_frame):
        raise ValueError("Regime plot inputs must have the same length as the data frame.")

    plt.figure(figsize=(12, 6))
    plt.plot(data_frame.index, data_frame['Close'], '-', label=f"{data_set}", color='grey', markersize=1)

    if n_components == 2:
        for is_bullish, label, color in (
            (True, "Bullish", "green"),
            (False, "Bearish", "red"),
        ):
            state_mask = bull_mask == is_bullish
            plt.plot(
                data_frame.index[state_mask],
                data_frame['Close'][state_mask],
                '.',
                label=label,
                color=color,
                markersize=3,
            )
    else:
        for state_id in range(n_components):
            state_mask = states == state_id
            plt.plot(
                data_frame.index[state_mask],
                data_frame['Close'][state_mask],
                '.',
                label=f"State {state_id}",
                color=colors[state_id],
                markersize=3,
            )

    plt.legend()
    plt.title(title)
    plt.show()


def run_rolling_window(model, full_df, window_size, volatility_threshold, initial_state, bull_regimes):
    """Refit and score rolling forecasts using an already-prepared feature frame.

    Mutates the supplied model through refitting. Returns the signals, states,
    counters, and diagnostics used by the script's reporting and evaluation.
    """
    # now before rolling window, check the model's prediction
    # get the transitional matrix for the final state
    test_prediction_final = initial_state
    test_transmat_final = model.transmat_[test_prediction_final]

    run_count = 0
    signals = []
    states = []
    exception_list = []
    empty_bull_regime_windows = []

    # use prediction from test data
    forecast_bull_probability = float(test_transmat_final[bull_regimes].sum())
    forecast_bull = forecast_bull_probability >= 0.5
    forecast_confidence = max(forecast_bull_probability, 1.0 - forecast_bull_probability)
    model_score = 0
    correct_predictions = 0
    scored_count = 0
    # add high streak?

    for i in range(window_size, len(full_df)):
        run_count += 1
        X_train = full_df.iloc[i-window_size:i][['Returns', 'Range']].values
        current_features = full_df.iloc[i:i+1][['Returns', 'Range']].values

        try:
            model.fit(X_train)
            current_state = model.predict(np.vstack((X_train, current_features)))[-1]

            bull_regimes = functions.compute_bull_regimes(model, volatility_threshold)
            if not bull_regimes:
                empty_bull_regime_windows.append(i)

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

    return {
        "run_count": run_count,
        "signals": signals,
        "states": states,
        "exception_list": exception_list,
        "empty_bull_regime_windows": empty_bull_regime_windows,
        "model_score": model_score,
        "correct_predictions": correct_predictions,
        "scored_count": scored_count,
    }


def main():
    print("\n|Phase 1: Fetch data|")

    # use SPY (S&P 500 ETF) for a good mix of regimes
    data_set = "SPY"
    # BTC-USD for regimes in crypto
    # Silver? Oil? Anything?
    print(f"Market: {data_set}")

    # pick a good start date?
    start_date = "2019-01-01"
    end_date = "2025-01-01"

    # interval of less than 1d if start - end < 60 days
    interval = "1d"

    data = yf.download(data_set, start=start_date, end=end_date, interval=interval)
    if data is not None:
        data = functions.flatten_yfinance_columns(data)

    # separate dataset into training and testing data
    if data is None or data.empty:
        raise RuntimeError(
            f"No data returned for {data_set} between {start_date} and {end_date} "
            "-- check the ticker symbol and date range."
        )

    train_size = int(len(data) * 0.70)
    train_data = data[:train_size].copy()
    test_data = data[train_size:].copy()
    if len(train_data) < 4 or len(test_data) < 2:
        raise RuntimeError("Insufficient initial market data to train and test the HMM.")
    # get the initial start and end dates of testing
    test_start = test_data['Close'].index[0]
    test_end = test_data['Close'].index[-1]

    # using returns and volatility:
    train_data['Returns'], train_data['Range'] = functions.get_two_state_data(train_data)

    # hmmlearn expects a 2D array of shape (n_samples, n_features)
    X = functions.get_two_state_values(train_data)
    if len(X) < 3:
        raise RuntimeError("Insufficient training observations after feature creation.")

    print("\n|Phase 2: Build & train model|")

    # number of market regimes
    n_components = 2
    # "spherical" - each state uses a single variance value that applies to all features (default)
    # "diag" - each state uses a diagonal covariance matrix
    # "full" - each state uses a full (i.e. unrestricted) covariance matrix
    # (originally said it 'allows features to correlate within a state')
    # "tied" - all states use the same full covariance matrix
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

    print("Creating model...")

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

    print("Initial model training complete.")

    # define colors for up to 6 states
    colors = ['green', 'red', 'blue', 'orange', "purple", "brown"]

    # list out names of parameters for easier printing
    two_state_shape = ['Returns', 'Volatility']
    four_state_shape = ['Open', 'High', 'Low', 'Close']
    six_state_shape = ['Returns', 'Range', 'Open', 'High', 'Low', 'Close']


    # try adding volatility check
    volatility_threshold = 0.070
    bull_regimes = functions.compute_bull_regimes(model, volatility_threshold)

    print("Means and variances of each state (Returns & Volatility):")
    for i in range(model.n_components):
        print(f"State {i}{" (Bullish)" if i in bull_regimes else ""}:")
        for j in range(X.shape[1]):
            print(f"  Mean {two_state_shape[j]}: {model.means_[i][j]:.5f}")

    print("\n|Phase 3: Plot and verify|")

    print("Plotting model's detected regimes over market close:\n")
    plot_regimes(
        train_data,
        hidden_states,
        np.isin(hidden_states, bull_regimes),
        'Regimes Detected by HMM - Training',
        data_set,
        colors,
        model.n_components,
    )

    print("\n|Phase 4: Test against training data|")
    train_bull_state_list = []
    # create a signal: 1 if in bullish state, 0 otherwise
    print("Setting bull market signal...")
    train_data['Signal'] = np.where(train_data['State'].isin(bull_regimes), 1, 0)

    # calculate returns on HMM
    train_data['Buy_and_Hold_Returns'] = algo.buy_and_hold_pure_strategy(train_data)
    train_data['Moderate_Strategy_Returns'] = algo.signal_trader(train_data)
    train_data['Extreme_Strategy_Returns'] = algo.signal_trader(
        train_data,
        shares=0,
        buy_percentage=1,
        sell_percentage=1
        )

    # Plot using the index explicitly for X-axis stability
    print("Plotting portfolio returns:\n")
    plt.figure(figsize=(12, 6))
    plt.plot(train_data.index, train_data['Buy_and_Hold_Returns'],
             label='Pure Buy and Hold', color='green')
    plt.plot(train_data.index, train_data['Moderate_Strategy_Returns'],
             label='Moderate Signal Trader', color='orange')
    plt.plot(train_data.index, train_data['Extreme_Strategy_Returns'],
             label='Extreme Signal Trader', color='red')
    plt.title(f'{data_set}: Portfolio Returns - Training')
    plt.legend()
    plt.show()

    # calculate returns on HMM
    # We shift signal by 1 because we trade at the close based on today's state for tomorrow
    train_data['Strategy_Returns'] = train_data['Signal'].shift(1) * train_data['Returns']
    # python HATES using this function in the manner intended
    # train_data['Strategy_Returns'] = algo.hmm_pure_strategy(train_data)

    # calculate cumulative returns
    train_data['Cumulative_Market'] = np.exp(train_data['Returns'].cumsum())
    train_data['Cumulative_Strategy'] = np.exp(train_data['Strategy_Returns'].cumsum())

    # plot training performance
    print("Plotting training performance:\n")
    plt.figure(figsize=(12, 6))
    plt.plot(train_data['Cumulative_Market'], label='Buy & Hold', color='gray')
    plt.plot(train_data['Cumulative_Strategy'], label='HMM Strategy', color='orange')
    plt.title('HMM Strategy vs Buy & Hold - Training')
    plt.legend()
    plt.show()

    print("\n|Phase 5: Analyze training results|")

    print("Return on investment during training period:")
    market_final_train = train_data['Cumulative_Market'].iloc[-1]
    strategy_final_train = train_data['Cumulative_Strategy'].iloc[-1]

    print(f"  Training Period Market Return: {(market_final_train - 1):.2%}")
    print(f"  Training Period Strategy Return: {(strategy_final_train - 1):.2%}")

    if market_final_train > strategy_final_train:
        print("📈 Buy & Hold outperformed the HMM in training.")
    else:
        print("🤖 The HMM strategy beat the market in training!")

    print("\nChecking Sharpe ratio for training window:")
    current_interest_rate = 0.035
    functions.print_sharpe_block("Training", train_data['Strategy_Returns'], train_data['Returns'], current_interest_rate)

    # check if the model makes a good prediction:
    # get the transitional matrix for the final state
    train_prediction_final = hidden_states[-1]
    train_transmat_final = model.transmat_[train_prediction_final]
    print(f"Probabilities for next state: {train_transmat_final}")
    # get largest state, to see if first index of new model.predict matches
    train_predicted_chance_final = train_transmat_final.max()
    train_predicted_state_final = np.where(train_transmat_final == train_predicted_chance_final)[0][0]

    print("\n|Phase 6: Initial test on new data|")

    # prepare the test features (must be the same columns as training)
    test_data['Returns'], test_data['Range'] = functions.get_two_state_data(test_data)

    X_test = functions.get_two_state_values(test_data)
    if len(X_test) < 1:
        raise RuntimeError("No test observations remain after feature creation.")

    # predict uses the existing model parameters to predict the next state
    test_states = functions.causal_states(model, X_test, history=X)
    test_data['State'] = test_states
    print(f"Size of test data frame: {len(test_data['State'])}")

    # now, check the training predicted state with the first testing state
    test_prediction_first = test_states[0]
    print(f"Model predicted {train_predicted_state_final} with a {train_predicted_chance_final:.2%} chance")
    print(f"First test prediction: {test_prediction_first}")

    # add to dataframe and calculate returns
    test_data = test_data.copy() # Avoid SettingWithCopyWarning
    print("Resetting bull market signal...")
    bull_regimes = functions.compute_bull_regimes(model, volatility_threshold)

    print("Bull regime(s):")
    for i in range(0, len(bull_regimes)):
        print(f"  {bull_regimes[i]}")

    test_data['Signal'] = np.where(test_data['State'].isin(bull_regimes), 1, 0)

    print("Plotting predicted regimes:\n")
    plot_regimes(
        test_data,
        test_states,
        np.isin(test_states, bull_regimes),
        f'{data_set}: Regimes Detected by HMM - Backtesting',
        data_set,
        colors,
        model.n_components,
    )

    # calculate returns on HMM
    test_data['Buy_and_Hold_Returns'] = algo.buy_and_hold_pure_strategy(test_data)
    test_data['Moderate_Strategy_Returns'] = algo.signal_trader(test_data)
    test_data['Extreme_Strategy_Returns'] = algo.signal_trader(
        test_data,
        shares=0,
        buy_percentage=1,
        sell_percentage=1
        )

    # plot portfolio returns for backtesting
    print("Plotting portfolio returns:\n")
    plt.figure(figsize=(12, 6))
    plt.plot(test_data.index, test_data['Buy_and_Hold_Returns'],
             label='Pure Buy and Hold', color='green')
    plt.plot(test_data.index, test_data['Moderate_Strategy_Returns'],
             label='Moderate Signal Trader', color='orange')
    plt.plot(test_data.index, test_data['Extreme_Strategy_Returns'],
             label='Extreme Signal Trader', color='red')
    plt.title(f'{data_set}: Portfolio Returns - Backtesting')
    plt.legend()
    plt.show()

    # calculate returns
    test_data['Strategy_Returns'] = test_data['Signal'].shift(1) * test_data['Returns']

    # calculate cumulative growth
    test_data['Cumulative_Market'] = np.exp(test_data['Returns'].cumsum())
    test_data['Cumulative_Strategy'] = np.exp(test_data['Strategy_Returns'].cumsum())

    # plot test performance
    print("Plotting initial test performance:\n")
    plt.figure(figsize=(12, 6))
    plt.plot(test_data['Cumulative_Market'], label='Buy & Hold', color='gray')
    plt.plot(test_data['Cumulative_Strategy'], label='HMM Strategy', color='orange')
    plt.title(f'{data_set}: HMM Strategy vs Buy & Hold - Backtesting')
    plt.legend()
    plt.show()

    market_final_test = test_data['Cumulative_Market'].iloc[-1]
    strategy_final_test = test_data['Cumulative_Strategy'].iloc[-1]

    print("Return on investment during initial testing period:")
    print(f"  Test Period Market Return: {(market_final_test - 1):.2%}")
    print(f"  Test Period Strategy Return: {(strategy_final_test - 1):.2%}")

    if strategy_final_test > market_final_test:
        print("\n✅ The HMM beat the market in backtesting!")
    else:
        print("\n❌ The HMM underperformed. It might need different features or state counts.")

    print("\nChecking Sharpe ratio for backtesting window:")
    functions.print_sharpe_block("Backtesting", test_data['Strategy_Returns'], test_data['Returns'], current_interest_rate)

    # next phase - rolling window and walk-forward
    # roll up to present day;
    # guess latest regime for most recent market close;
    # compare with actual results for a final test.
    # then apply model to the next day?

    print("\n|Phase 7: Rolling window|")
    last_date = test_data.index[-1].strftime("%Y-%m-%d")
    most_recent_date = datetime.today().strftime("%Y-%m-%d")
    print(f"Last date of test window: {last_date}")
    print(f"Fetching data up to {most_recent_date}")

    # don't include #end=most_recent_date; it excludes it from results
    new_data = yf.download(data_set, start=last_date)
    if new_data is None:
        raise RuntimeError("No recent market data returned.")
    new_data = functions.flatten_yfinance_columns(new_data)

    # we'll do a 1-year rolling window
    # 252 trading days in a year
    window_size = 252

    # combine with a bit of old data so the first "new" prediction has a training window
    print("Creating new data series for rolling window...")

    # use most recent trading year from old data
    # drop the 'Returns' and 'Range' columns from the tail of test_data
    # so they don't create NaN columns in the new_data section during concat
    # then concatenate and remove duplicates (the overlapping last_date)
    buffer_data = test_data.tail(window_size)[['Open', 'High', 'Low', 'Close', 'Volume']]
    if len(buffer_data) < window_size:
        raise RuntimeError("Insufficient historical data for the rolling window.")
    full_df = pd.concat([buffer_data, new_data])
    full_df = full_df[~full_df.index.duplicated(keep='last')]
    print(f"Size of full data frame: {len(full_df)}")

    full_df['Returns'], full_df['Range'] = functions.get_two_state_data(full_df)
    print(f"New data successfully merged. Total rows: {len(full_df)}")
    print(f"End date: {full_df.index[-1].strftime("%Y-%m-%d")}")
    print(f"Compare with end date on test_data: {test_end.strftime("%Y-%m-%d")}")

    # plot market in new data to get an idea of how it has behaved in recent past
    print("Plotting market between training date and now:\n")
    plt.figure(figsize=(12, 6))
    plt.plot(full_df['Close'], label=data_set, color='black')
    plt.title(f'{data_set} Market Outlook - Rolling Window')
    plt.legend()
    plt.show()

    print("\n!|--Last chance to verify data before rolling window logs--|!\n")

    rolling_df = prepare_rolling_frame(full_df, ROLLING_EVALUATION_START, window_size)
    print(
        f"Executing {window_size}-day rolling window for evaluation from "
        f"{ROLLING_EVALUATION_START.strftime('%Y-%m-%d')} to {most_recent_date}:"
    )
    rolling = run_rolling_window(
        model, rolling_df, window_size, volatility_threshold, test_states[-1], bull_regimes
    )
    run_count = rolling["run_count"]
    signals = rolling["signals"]
    states = rolling["states"]
    exception_list = rolling["exception_list"]
    empty_bull_regime_windows = rolling["empty_bull_regime_windows"]
    model_score = rolling["model_score"]
    correct_predictions = rolling["correct_predictions"]
    scored_count = rolling["scored_count"]

    print("\nRolling window complete.")
    print(f"Executed {run_count}/{len(rolling_df)-window_size} runs.")
    print(f"Exceptions: {exception_list}\n")
    print(f"Windows with no bullish regime detected (fully out of market): {len(empty_bull_regime_windows)}\n")
    print("Compiling data...\n")

    print(f"Model score: {model_score:.4f}")
    if scored_count == 0:
        raise RuntimeError("No rolling forecasts were scored successfully.")
    win_rate = correct_predictions / scored_count
    print(f"Directional forecast accuracy: {win_rate:.2%} ({correct_predictions}/{scored_count})")

    # set new bullish states in case they've changed
    # (shouldn't change after rolling window, but just to be safe)
    bull_regimes = functions.compute_bull_regimes(model, volatility_threshold)

    # add the signals to dataframe
    new_results = rolling_df[window_size:].copy()
    new_results['Signal'] = signals
    new_results['State'] = states

    new_results['Buy_and_Hold_Returns'] = algo.buy_and_hold_pure_strategy(new_results)
    new_results['Moderate_Strategy_Returns'] = algo.signal_trader(new_results)
    new_results['Extreme_Strategy_Returns'] = algo.signal_trader(
        new_results,
        buy_percentage=1.00,
        sell_percentage=1.00
        )

    # get returns for cumulative and Sharpe
    new_results['Strategy_Returns'] = new_results['Signal'].shift(1) * new_results['Returns']

    # get "control group" of random guesses
    new_results_guesses = functions.guess_list(signals, n_components)
    new_results['Guesses'] = new_results_guesses

    # compare with signal
    guess_score = 0
    for item in range(len(signals)):
        if signals[item] == new_results_guesses[item]:
            guess_score += 1
    guess_win_rate = guess_score / len(signals)

    print(f"Guessing win rate: {guess_win_rate:.2%}\n")

    print("Plotting predicted regimes with rolling window:\n")
    plot_regimes(
        new_results,
        states,
        new_results['Signal'].to_numpy() == 1,
        f'{data_set}: Regimes Detected by HMM - Rolling Window',
        data_set,
        colors,
        model.n_components,
    )

    print("Plotting rolling window returns:\n")
    # plot algorithm portfolio
    plt.figure(figsize=(12, 6))
    plt.plot(new_results.index, new_results['Buy_and_Hold_Returns'],
             label='Pure Buy and Hold', color='green')
    plt.plot(new_results.index, new_results['Moderate_Strategy_Returns'],
             label='Moderate Strategy', color='orange')
    plt.plot(new_results.index, new_results['Extreme_Strategy_Returns'],
             label='Extreme Strategy', color='red')
    plt.title(f'{data_set}: Portfolio on HMM - Rolling Window')
    plt.legend()
    plt.show()

    new_results['Cumulative_Market'] = np.exp(new_results['Returns'].cumsum())
    new_results['Cumulative_Strategy'] = np.exp(new_results['Strategy_Returns'].cumsum())

    market_final = new_results['Cumulative_Market'].iloc[-1]
    strategy_final = new_results['Cumulative_Strategy'].iloc[-1]

    # plot "old" method of market + buy & hold
    print("Plotting rolling window performance:\n")
    plt.figure(figsize=(12, 6))
    plt.plot(new_results['Cumulative_Market'], label='Buy & Hold', color='black')
    plt.plot(new_results['Cumulative_Strategy'], label='HMM Strategy', color='green')
    plt.title(f'{data_set}: HMM Strategy vs Buy & Hold - Rolling Window')
    plt.legend()
    plt.show()

    print(f"From {last_date} to {most_recent_date}:")
    print(f"  Classic Market Final Return:")
    print(f"    {(market_final - 1):.2%}")

    print(f"  Rolling Strategy Final Return:")
    print(f"    {(strategy_final - 1):.2%}")

    print("\nChecking Sharpe ratio for rolling window:")
    functions.print_sharpe_block("Rolling Window", new_results['Strategy_Returns'], new_results['Returns'], current_interest_rate)

    print("Bull state(s):")
    for i in range(0, len(bull_regimes)):
        print(f"  {bull_regimes[i]}")

    print("\n|Work: Baseline comparison & save gate|")
    evaluate_and_maybe_save(model, new_results, bull_regimes, volatility_threshold, window_size)

    print("\n|Phase 8: Recent states and prediction|")

    # get the state for today
    # the rolling loop above already has this as the last entry
    # of `states` / new_results['State'] for the most recent row
    today_state = new_results['State'].iloc[-1]

    # access the transition matrix
    # a matrix of [Current State, Next State] probabilities
    # shape is (n_components, n_components)
    transition_matrix = model.transmat_

    # find the most likely next state
    probs_for_tomorrow = transition_matrix[today_state]
    next_predicted_state = np.argmax(probs_for_tomorrow)

    # check if future state is bullish
    is_bullish = 1 if next_predicted_state in bull_regimes else 0

    print("Means and variances of each state (Returns & Volatility):")
    for i in range(model.n_components):
        print(f"State {i}{" (Bullish)" if i in bull_regimes else ""}:")
        for j in range(X.shape[1]):
            print(f"  Mean {two_state_shape[j]}: {model.means_[i][j]:.5f}")

    functions.print_most_recent_dates_and_states_table(
        end_date_range=10,
        data_set=data_set,
        data_frame=new_results,
        bull_regimes=bull_regimes
        )
    print(f"Most recent date used: {new_results.index[-1].strftime("%Y-%m-%d")}")
    print(f"Model prediction of most recent state: {today_state}")
    print("Probabilities for tomorrow:")

    for i in range(0, probs_for_tomorrow.size):
        print(f"  State {i}{" (Bullish)" if i in bull_regimes else ""}: {probs_for_tomorrow[i]:.2%}")

    print(f"Predicted state for {data_set} tomorrow: {next_predicted_state}\n")
    print(f"Action for {data_set} Tomorrow: {'🚀 BUY BUY BUY' if is_bullish else '💰 SELL SELL SELL'}\n")
    print("Displaying transitional matrix:\n")
    # plot heatmap of transmat
    plt.imshow(model.transmat_, aspect='auto', cmap='magma')
    plt.title('Generated Transition Matrix')
    plt.xticks([0, 1])
    plt.xlabel('State To')
    plt.yticks([0, 1])
    plt.ylabel('State From')
    plt.show()

    print("Done.")


if __name__ == "__main__":
    main()
