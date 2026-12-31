# Model A · TSX intraday forecasting

A Python and NumPy research project that forecasts the next trading session for eight Canadian depositary receipts. How well can a model distinguish a stock that briefly rises 1% from one that finishes the day up 1%?

The model estimates the high, low and close relative to the opening price. It also estimates the probability of reaching +0.5%, +1% and +2% at least once during the session. Only the close forecast drives the simulated trading decision.

## Run locally

Use Python 3.10 or newer. From the repository folder, run the following in a terminal. On Windows, you can substitute `py` for `python`.

```sh
python -m pip install -r requirements.txt
python model_a.py
python -m unittest -v
```

The default run uses the included data through December 24, 2026 to reproduce the December 29 forecast. It works offline after NumPy is installed. To export the full forecast, including the optional twelfth feature and upper scenarios, run `python model_a.py --json > forecast.json`. Returns and probabilities in JSON are fractions.

## Historical example

The simulated decision was **CASH**. AMZN ranked first, with a predicted gross return of +0.0028% and a net return of −0.0972%. NVDA had the highest estimated probability of touching +1% at 52.8%. A touch does not guarantee execution or a positive close.

| Walk-forward check, Oct 1 to Dec 24, 2026 | Result |
| --- | ---: |
| Trading sessions / stock predictions | 60 / 480 |
| Correct direction | 226 / 480 |
| Mean absolute close-return error | 1.856 percentage points |
| Error from forecasting zero every day | 1.803 percentage points |
| Simulated trades / profitable trades | 31 / 14 |
| Cumulative simulated P&L at CAD 1,000 per trade | −CAD 138.03 |

The zero-return baseline had lower error. The backtest assumes fills at the open and close, a 0.10% cost on sale proceeds and a fixed position size. It excludes spread, slippage and taxes. The program has no brokerage connection and places no orders.

## Method

1. Compute 11 inputs from completed sessions. These include 1-, 3- and 20-day returns, 5-day return relative to XQQ, 1- and 5-day XQQ returns, 20-day volatility, relative volume, close position in the daily range, mean intraday return and a three-day winning streak indicator.
2. Pool all eight tickers. Fit separate ridge regressions for high, low and close returns, and regularized logistic regressions for the three touch levels. Round each target price up to the next cent before labeling touches.
3. Start with 15 training days from September 10, 2026. For each subsequent session, refit using only earlier sessions. Keep all eight tickers for a given day together. Fit scaling parameters on the training set only.
4. Simulate holding the highest-ranked ticker from open to close only if its expected net return is positive. Otherwise hold cash.

A parallel variant adds distance to the 20-day high. The upper scenario adds the 90th percentile of prior high forecast errors for each ticker. Optional news annotations have no fitted weight.

## Data and new runs

`data/history.csv` contains 123 sessions from July 2 to December 24, 2026. The forecast uses CAD prices for NVDA, AMD, TSLA, AAPL, MSFT, GOOG, AMZN and ORAC, plus XQQ as the market benchmark. Sources include [Stock Analysis](https://stockanalysis.com/quote/tsx/NVDA/history/) and [Yahoo Finance](https://finance.yahoo.com/quote/NVDA.TO/history/). Check the data providers’ terms before redistributing the snapshot.

To forecast another session, append complete daily bars for all nine symbols to a copy of the CSV. Preserve the original training dates, use split-consistent CAD prices and set the cutoff to the last complete trading day. The script does not download prices or infer holidays.

```sh
python model_a.py --history data/history.csv --asof 2026-12-24
```

- CSV columns are `date,ticker,open,high,low,close,volume` with ISO dates and symbols without the .TO suffix.
- Use `--opens opens.json --json` with a JSON object mapping all eight tickers to opening prices to convert forecasts into CAD levels.
- Use `--news news.json --json` for a list of records containing `date`, `tickers`, `fact`, `interpretation` and `source` available by the cutoff.
