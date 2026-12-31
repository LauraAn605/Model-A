# Model A · Intraday selling opportunities on the TSX

Imagine NVIDIA opens at $100, reaches $103 during the day and closes at $99. Buying at the open and selling at $103 would earn 3% before costs, while holding until the close would lose 1%. **Could we identify that selling opportunity before the market opens?** Model A uses historical market data to estimate how high each of ten Canadian depositary receipts (CDRs) might trade during the next session and how likely it is to reach a chosen price above the open.

The high is only known afterward. The simulation sets a target in advance and checks whether the price reached it. A printed high cannot guarantee a fill.

## What each input does

| Input | Calculation | What it tells the model |
| --- | --- | --- |
| X1 | Latest one-day close return | How sharply the stock just moved |
| X2 | Three-day close return | Short-term momentum |
| X3 | Five-day stock return minus five-day XQQ return | Whether the stock outperformed the benchmark |
| X4 | Twenty-day close return | The longer trend over roughly one month |
| X5 | One-day XQQ return | The latest broad market move |
| X6 | Five-day XQQ return | The recent direction of the benchmark |
| X7 | Standard deviation of 20 daily returns | How widely returns have varied |
| X8 | Latest volume divided by its 20-day mean | Whether trading activity was unusual |
| X9 | (Close − low) / (high − low), or 0.5 on a flat day | Whether the session ended near its high or low |
| X10 | Mean of 20 open-to-close returns | Whether gains typically occur during trading hours |
| X11 | 1 if the last three daily close returns were positive, otherwise 0 | Whether the stock is on a winning streak |
| X12 | (Highest high in 20 sessions − latest close) / latest close | How far the stock would have to rise to revisit that high |
| X13 | Manual company and industry news review | New information that prices may not yet reflect. Weight remains undecided. |

Both X1–X11 and X1–X12 run every time. X13 is shown separately for each ticker and does not change numerical estimates or rankings.

## Ten stocks in Canadian dollars

Six fixed names, in no particular order, are Anthropic (ANTH), Oracle (ORAC), AMD (AMD), NVIDIA (NVDA), SpaceX (SPCX) and Apple (AAPL). All symbols here refer to TSX listings. Use the .TO suffix on Yahoo Finance.

For each forecast, screen AMZN, AVGO, COIN, GOOG, META, MSFT, MU, PLTR and TSLA using the previous 60 completed sessions. Require median daily turnover of at least C$3 million, estimated as open times volume. Take the four with the most +1% touches, breaking ties by turnover. These are research choices. A higher historical count does not guarantee future gains.

| Added CDR as of Dec 30, 2026 | Days reaching +1% from open | Median turnover |
| --- | ---: | ---: |
| Palantir (PLTR) | 45 / 60 | C$4.02M |
| Micron (MU) | 43 / 60 | C$75.92M |
| Broadcom (AVGO) | 40 / 60 | C$15.63M |
| Tesla (TSLA) | 34 / 60 | C$25.80M |

## Does a separate formula for each stock help?

For each stock $s$ and outcome $k$ (high, low or closing return relative to the open), fit a separate ridge regression:

$$
\hat y_{s,k} = \beta_{0,s,k} + \sum_{j=1}^{p}\beta_{j,s,k}z_{j,s}, \qquad p\in\{11,12\}.
$$

Each input is standardized using its training mean and standard deviation, then clipped to ±3. The high is floored at zero and the low capped at zero. Three separate regularized logistic regressions estimate the probability of touching +0.5%, +1% and +2%. P90 adds the 90th percentile of past signed high errors to the high estimate and requires 20 matched errors.

Compare each stock's fit against one shared fit across all 15 available CDRs. Start scoring after 30 stock-specific training rows. Use the shared fit until at least 20 matched forecasts are available. Then choose the lower mean absolute error separately for high, low and close. Choose one probability model for all three levels using the lower +1% Brier score (mean squared probability error). Ties favor the shared fit. Each replay day uses only prior results in the replay window.

| X1–X12 on Dec 30 | High fit | Touch fit | Shared / individual high error (pp) | Shared / individual +1% Brier |
| --- | --- | --- | ---: | ---: |
| ANTH | shared | shared | Insufficient history | Insufficient history |
| ORAC | shared | shared | 1.6122 / 1.6498 | 0.2347 / 0.2472 |
| AMD | shared | shared | 1.7662 / 1.8213 | 0.2029 / 0.2154 |
| NVDA | individual | shared | 1.3065 / 1.2307 | 0.2385 / 0.2535 |
| SPCX | shared | individual | 1.4520 / 1.6324 | 0.2120 / 0.2021 |
| AAPL | individual | individual | 0.8014 / 0.6339 | 0.2515 / 0.2149 |
| PLTR | shared | individual | 1.3330 / 1.3638 | 0.2146 / 0.1929 |
| MU | shared | shared | 1.7292 / 1.8094 | 0.2038 / 0.2041 |
| AVGO | shared | shared | 1.1827 / 1.2053 | 0.2197 / 0.2468 |
| TSLA | shared | shared | 1.2267 / 1.2318 | 0.2429 / 0.2435 |

These comparisons use the same 60 sessions for each eligible pair. They guide selection and are not an independent test of the final choices. ANTH has 28 sessions, leaving just seven labeled rows after warm-up. Its individual equation is experimental. Shared estimates for a new listing are also uncertain.

## Test the selling opportunity

Each morning the paper simulation selects the eligible watchlist name with the highest estimated probability of reaching +1%. It assumes a C$1,000 entry at the opening price. Compare three separate sell limits rounded up to a cent. If the daily high reaches a limit, assume a fill at that limit. Otherwise exit at the close. The control holds the same stock until closing. The daily benchmark uses fresh fixed capital and one trade per strategy. The next section tests skipping trades.

| Cumulative simulated P&L, Oct 5–Dec 30, 2026 | +0.5% exit | +1% exit | +2% exit | Close only |
| --- | ---: | ---: | ---: | ---: |
| X1–X11 | −C$234.19 | −C$244.64 | −C$130.97 | −C$150.92 |
| X1–X12 | −C$302.95 | −C$361.23 | −C$163.27 | −C$239.66 |

All four rules lost money in both runs. A few large losses on days that miss a target can outweigh many small gains. These 60-session simulations assume a 0.10% cost on sale proceeds and ignore spreads, slippage, taxes and order queues. Daily bars do not show the time of the high. The program places no real orders.

## When should the simulation stay in cash?

The +1% strategy now produces a **trade or CASH** decision alongside the original daily comparison. Keep the same highest-probability candidate. Skip the day if either check fails, without switching to a runner-up.

1. **Expected net return must be positive.** Let p be the estimated probability of reaching +1%. Fit a ridge regression only on prior sessions that missed the rounded target to estimate their conditional close return m. Estimate net return as `(1 + p × 0.01 + (1 − p) × m) × 0.999 − 1`. When no misses are available, stay in cash. The estimate uses a nominal 1% gain before the open. The replay rounds the actual target up to a cent.
2. **Probability of a 2% drop must be at most 25%.** A separate logistic regression estimates whether the low will reach 98% of the open or below. The 25% ceiling is an experimental assumption. Both risk fits use the same shared or individual training pool selected for the upside probability. X13 remains a manual review.

A stock can hit both levels on the same day. The downside estimate covers the whole session, including any drop after a possible sale. It is a pre-entry check, not a stop-loss. The daily data cannot establish which level came first.

### Walk-forward comparison, Oct 5 to Dec 30, 2026

Each cell shows **trades / cumulative net CAD** on the same 60 sessions at C$1,000 per trade. Cash earns zero. All decisions use prior sessions only. This period was already examined during development, so treat these results as exploratory.

| Rule | X1–X11 | X1–X12 |
| --- | ---: | ---: |
| Trade daily, +1% exit | 60 / −244.64 | 60 / −361.23 |
| Positive expected net only | 20 / −5.02 | 19 / −93.77 |
| Downside ceiling only | 1 / −17.80 | 3 / −51.72 |
| Both checks | 1 / −17.80 | 3 / −51.72 |
| Random days, same trade count as both checks (expected total) | 1 / −4.08 | 3 / −18.06 |
| Always cash | 0 / 0.00 | 0 / 0.00 |

The downside ceiling determined every decision in this sample. With X12, both checks skipped 37 winners and 20 losers. Maximum peak-to-trough loss fell from C$390.15 to C$60.92, but the three selected trades lost more than the average three randomly chosen days. The random comparison equals mean daily baseline P&L times the number of accepted trades. There is too little evidence to claim better timing.

In JSON, inspect `paper → X1-X12 → risk_filter` for the next decision, both single-rule checks, downside Brier scores, drawdowns and the daily ledger. The console labels P(-2%) and Net(+1%) show the estimated chance of a 2% decline and expected net return under the +1% exit policy. The original daily simulation remains available as a control.

## Run locally

From this folder with Python 3.10 or later, run the following commands. On Windows, use `py` if needed.

```sh
python -m pip install -r requirements.txt
python model_a.py
python model_a.py --json > forecast.json
python -m unittest -v
```

In the console, sha means shared and ind means individual, in high/touch order. JSON includes both fits, selected forecasts, errors and paper trades. Returns are fractions. Under each ticker and feature set, `individual_formula` holds the mean, scale, intercepts and coefficient rows for high, low and close in that order. Each trade lists date, ticker, predicted +1% probability, then net returns for +0.5%, +1%, +2% and close.

## Data and X13

The included [daily bars](data/universe.csv) come from [Yahoo Finance](https://finance.yahoo.com/quote/ANTH.TO/history/) for the 15 .TO symbols and XQQ.TO through Dec 30, 2026. The earliest date is Dec 31, 2025. Later listings use shorter histories. Check data rights before redistributing. Prices do not refresh automatically.

Append completed, split-consistent CAD bars for all symbols to a copy of the CSV. Keep the original columns, use bare Canadian symbols, and verify the trading calendar. Use `--history updated.csv --asof YYYY-MM-DD` with the last complete session. Supply `--opens opens.json --json` with a mapping of watchlist symbols to actual opening prices for CAD levels.

Use `--news review.json` with a dated manual review following [this earlier example](data/news_2026-12-29.json). Include only new events after the prior close and up to the review cutoff before the next open, using Toronto time. Record affected tickers, sources, direction, importance, surprise, how much may be priced in, risks and open questions. Reuse one event ID for duplicate coverage. A 1 means a material update, 0 means reviewed without a new development, and null means unverified. No news feed or news weight is assumed.

For the original eight-stock close-based experiment and its Dec 29 news example, run `python model_a.py --legacy`. Its historical files and tests are preserved.
