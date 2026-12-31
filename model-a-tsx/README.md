# Model A · TSX intraday forecasting with X1–X13

A Python and NumPy research project that forecasts the next trading session for eight Canadian depositary receipts. How well can a model distinguish a stock that briefly rises 1% from one that finishes the day up 1%?

The model estimates the high, low and close relative to the opening price. It also estimates the probability of reaching +0.5%, +1% and +2% at least once during the session. Only the close forecast drives the simulated trading decision.

## What the default run shows

| Inputs | Role | Output |
| --- | --- | --- |
| X1–X11 | Original shared regression | Baseline intraday forecasts and simulated pick |
| X12 | Distance to the highest traded price over the last 20 sessions | Separate fit with X1–X12, target probabilities, P90, simulated pick and walk-forward comparison |
| X13 | Company and industry news review | Per-ticker flag, sources, interpretation, risks and open questions. Weight undecided. |

**X12** = (highest daily high in the latest 20 trading sessions − latest close) / latest close. The window includes the cutoff day. Each historical row uses its own trailing window. Both fits run every time. The P90 scenario adds the 90th percentile of that ticker's past walk-forward high errors to its predicted high return.

**X13** records new material developments manually. A flag of 1 means a material update was recorded, 0 means the ticker was reviewed without a new material update, and NA means coverage is unverified. Repeated coverage of an event counts once per ticker. A 1 can be bullish or bearish. No weight has been assigned, so X13 appears in the review and does not change prices, probabilities or rankings.

## Run locally

Use Python 3.10 or newer. From the repository folder, run the following in a terminal. On Windows, you can substitute `py` for `python`.

```sh
python -m pip install -r requirements.txt
python model_a.py
python -m unittest -v
```

The default run uses the included data through December 24, 2026 to reproduce the December 29 forecast. It works offline after NumPy is installed. To export the full forecast, including both fits, the two backtests and the X13 review, run `python model_a.py --json > forecast.json`. Returns and probabilities in JSON are fractions.

## Historical example

The simulated decision was **CASH**. AMZN ranked first, with a predicted gross return of +0.0028% and a net return of −0.0972%. NVDA had the highest estimated probability of touching +1% at 52.8%. A touch does not guarantee execution or a positive close.

| Walk-forward check, Oct 1 to Dec 24, 2026 | X1–X11 | X1–X12 |
| --- | ---: | ---: |
| Sessions / stock predictions | 60 / 480 | 60 / 480 |
| Correct close direction | 226 / 480 | 228 / 480 |
| Mean absolute high-return error | 1.1281 pp | 1.1268 pp |
| Mean absolute close-return error | 1.8565 pp | 1.8573 pp |
| +1% touch Brier score (lower is better) | 0.2445 | 0.2439 |
| Error from forecasting zero close return every day | 1.8033 pp | 1.8033 pp |
| Simulated trades / profitable trades | 31 / 14 | 29 / 13 |
| Simulated P&L at CAD 1,000 per trade | −CAD 138.03 | −CAD 151.76 |

X12 slightly reduced the high forecast error but increased the simulated loss. These results are historical. No complete historical news panel is available to evaluate an X13 weight.

The zero-return baseline had lower error. The backtest assumes fills at the open and close, a 0.10% cost on sale proceeds and a fixed position size. It excludes spread, slippage and taxes. The program has no brokerage connection and places no orders.

## Method

1. Compute 11 inputs from completed sessions. These include 1-, 3- and 20-day returns, 5-day return relative to XQQ, 1- and 5-day XQQ returns, 20-day volatility, relative volume, close position in the daily range, mean intraday return and a three-day winning streak indicator.
2. Pool all eight tickers. Fit separate ridge regressions for high, low and close returns, and regularized logistic regressions for the three touch levels. Round each target price up to the next cent before labeling touches.
3. Start with 15 training days from September 10, 2026. For each subsequent session, refit using only earlier sessions. Keep all eight tickers for a given day together. Fit scaling parameters on the training set only.
4. Simulate holding the highest-ranked ticker from open to close only if its expected net return is positive. Otherwise hold cash.

## Prepare an X13 news review

The included [example](data/news_2026-12-29.json) is a retrospective reconstruction using a [Reuters update](https://www.reuters.com/world/trump-sign-chip-export-controls-into-law-soon-nbc-news-reports-2026-12-24/). It covers NVDA and AMD only, through December 25 at 17:00 Toronto time. The other six tickers stay NA. This example runs only with the bundled price file and default cutoff. Custom histories require their own review.

1. Check company announcements and industry developments. Set `price_date`, the actual `close_et` (including early closes), the target `session` and `reviewed_through_et`. Use Toronto time and the format in the example. Verify the trading calendar manually.
2. List only reviewed symbols in `checked`. Record each material development once under a stable `event_id`. Use the first verified publication time available for the specific update, describe any uncertainty in `time_basis`, and include a link. Only events after the price close and through the review cutoff before the target open qualify.
3. Distinguish fact from interpretation. Include company, industry or market scope, affected tickers, direction, importance, surprise, how much may be priced in, risks, a question and discussion notes. Record unknowns explicitly. There is no automatic news feed.
4. Run `python model_a.py --news data/news_2026-12-29.json`. Use `--json` to export the review. The older date-only list format is still readable as context, with flags left unverified.

## Data and new runs

`data/history.csv` contains 123 sessions from July 2 to December 24, 2026. The forecast uses CAD prices for NVDA, AMD, TSLA, AAPL, MSFT, GOOG, AMZN and ORAC, plus XQQ as the market benchmark. Sources include [Stock Analysis](https://stockanalysis.com/quote/tsx/NVDA/history/) and [Yahoo Finance](https://finance.yahoo.com/quote/NVDA.TO/history/). Check the data providers’ terms before redistributing the snapshot.

To forecast another session, append complete daily bars for all nine symbols to a copy of the CSV. Preserve the original training dates, use split-consistent CAD prices and set the cutoff to the last complete trading day. The script does not download prices or infer holidays.

```sh
python model_a.py --history data/history.csv --asof 2026-12-24
```

- CSV columns are `date,ticker,open,high,low,close,volume` with ISO dates and symbols without the .TO suffix.
- Use `--opens opens.json --json` with a JSON object mapping all eight tickers to opening prices to convert forecasts into CAD levels.
