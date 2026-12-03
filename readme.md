# Baby-HMM

AKA Baby's First HMM
A growing set of hidden Markov models

## Getting Started

### Create Virtual Env and Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

### Run Program

```bash
python hmm.py # or whichever py file you want to run
```

### Search for a model and recall its forecast

```bash
python hmm_fit.py --save models/spy.joblib
python hmm_fit.py --load models/spy.joblib
```

The search defaults to SPY with a historical start of `2019-01-01` and an
exclusive historical end of `2025-01-01`. It uses 16 candidates per round, four
leaders, at most three rounds, and seed 42. Run `python hmm_fit.py --help` for
options. The first 80% of the rolling dates are used for selection. The final
20% are reported as a holdout for the selected candidate. The search returns
its best candidate even if it does not beat buy-and-hold.

`--save` writes the selected fitted model, its metrics, and its dated forecast.
`--load` displays those saved results offline. Load only bundles from a trusted
source.

## Concepts

### Summary of Key Concepts

| Concept | Explanation |
| --- | --- |
| **Observation** | The data you see (Returns, Volatility). |
| **Hidden State** | The invisible regime (Bear, Bull, Choppy) causing the observations. |
| **Transition Matrix** | The probability of moving from one state to another (e.g., How likely is it to stay in a Bull market tomorrow if we are in one today?). |
| **Stationarity** | HMMs fail if you feed them raw prices (100, 101, 102). You must feed them changes (returns) or ratios (volatility). |

### Market Regimes

Some examples of regimes found by model:

| n_components | Likely Regimes |
| --- | --- |
| 1 | Market (no variance) |
| 2 | Bull, Bear |
| 3 | Bull, Bear, Crash |
| 4 | Bull, Bear, Crash, Recovery/Spike |
| --- | --- |

| Regime | Description | Mean Returns | Mean Range |
| --- | --- | --- | --- |
| Bull | High growth, low-med volatility | Low positive | Low volume |
| Bear | Low or no growth, low-med volatility | Low negative | High volume |
| Crash | Sharp decline, high volatility | High negative | High volume |
| Recovery | High growth, high volatility | High positive | Low volume |
| --- | --- | --- | --- |

## Phases

The program is broken down into phases:

1. Fetch data
2. Build and train model
3. Plot and show
4. Test against training data
5. Analyze training results
6. Test on new data
7. Use rolling window to train up to present day
8. Return recent states and predict tomorrow's state
