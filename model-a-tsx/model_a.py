"""Model A: X1-X11 baseline, X12 high-distance comparison and X13 news review."""

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np

from news_review import historical_example, review_news

WIDE = ["NVDA", "AMD", "TSLA", "AAPL", "MSFT", "GOOG", "AMZN", "ORAC"]
START = "2026-10-01"
SAMPLE = Path(__file__).resolve().parent / "data" / "history.csv"
SELL_COST = 0.001


def prepare(bars, symbols=WIDE):
    dates = [x[0] for x in bars["XQQ"]]
    if len(set(dates)) != len(dates) or dates != sorted(dates):
        raise ValueError("Duplicate or unordered dates")
    market = np.array([x[4] for x in bars["XQQ"]], float)
    out = {}
    for sym in symbols:
        if [x[0] for x in bars[sym]] != dates:
            raise ValueError("Unaligned dates " + sym)
        o, h, l, c, v = np.array([x[1:] for x in bars[sym]], float).T
        if not (
            np.isfinite([o, h, l, c, v, market]).all()
            and np.min([o, h, l, c, v, market]) > 0
            and (h >= np.maximum(c, o)).all()
            and (l <= np.minimum(c, o)).all()
        ):
            raise ValueError("Bad bar")
        for i in range(20, len(c)):
            w = slice(i - 19, i + 1)
            daily = c[w] / c[i - 20 : i] - 1
            m5 = market[i] / market[i - 5] - 1
            features = [
                daily[-1],
                c[i] / c[i - 3] - 1,
                c[i] / c[i - 5] - 1 - m5,
                c[i] / c[i - 20] - 1,
                market[i] / market[i - 1] - 1,
                m5,
                daily.std(),
                v[i] / v[w].mean(),
                (c[i] - l[i]) / (h[i] - l[i]) if h[i] > l[i] else 0.5,
                (c[w] / o[w] - 1).mean(),
                float((daily[-3:] > 0).all()),
            ]
            # All features end at i. Only the response uses the following session.
            if i + 1 < len(c):
                out.setdefault(dates[i + 1], []).append(
                    features + [c[i + 1] / o[i + 1] - 1]
                )
            else:
                out.setdefault("next", []).append(features)
    return out


def fit_predict(train, test):
    # Fixed ridge penalty. Standardization and clipping use training data only.
    x = train[:, :-1]
    y = train[:, -1]
    center = x.mean(0)
    sd = x.std(0)
    sd[sd < 1.0e-10] = 1
    z = np.clip((x - center) / sd, -3, 3)
    t = np.clip((test - center) / sd, -3, 3)
    t -= z.mean(0)
    z -= z.mean(0)
    weights = np.linalg.solve(
        z.T @ z + len(y) * np.eye(z.shape[1]), z.T @ (y - y.mean())
    )
    return y.mean() + t @ weights


def build(bars, symbols=WIDE, minimum=36):
    # Reuse the original X1..11 and retain the original target ordering.
    panel = prepare(bars, symbols)
    dates = [row[0] for row in bars["XQQ"]]
    for d in dates:
        date.fromisoformat(d)
    if len(dates) < minimum:
        raise ValueError("Insufficient price history")
    for j, s in enumerate(symbols):
        for i in range(20, len(dates)):
            window = bars[s][i - 19 : i + 1]  # through today, inclusive
            close = window[-1][4]
            distance = (max(row[2] for row in window) - close) / close
            if i + 1 == len(dates):
                panel["next"][j].append(distance)
            else:
                d, o, h, l, _c, _ = bars[s][i + 1]
                row = panel[d][j]
                row.insert(11, distance)
                row.extend([h / o - 1, l / o - 1, o])
    return panel


def logistic(x, y, test):
    """Shared L2 logistic model for each binary endpoint, no penalty on intercept."""
    sd = x.std(0)
    sd[sd < 1e-10] = 1

    def design(t):
        return np.column_stack([np.ones(len(t)), np.clip((t - x.mean(0)) / sd, -3, 3)])

    z = design(x)
    if y.min() == y.max():
        return np.full(len(test), (y.sum() + 0.5) / (len(y) + 1))

    def prob(a):
        return 1 / (1 + np.exp(-np.clip(a, -35, 35)))

    b = np.zeros(z.shape[1])
    penalty = np.diag([0.0] + [len(y) * 0.25] * x.shape[1])
    for _ in range(50):
        p = prob(z @ b)
        h = z.T @ ((p * (1 - p))[:, None] * z) + penalty
        step = np.linalg.solve(h, z.T @ (p - y) + penalty @ b)
        b -= step
        if abs(step).max() < 1e-9:
            break
    return prob(design(test) @ b)


def threshold(o, pct):
    # Round a hypothetical sell limit up to a cent before counting any touch.
    return np.ceil(o * (1 + pct / 100) * 100 - 1e-7) / 100 / o - 1


LEVELS = (0.5, 1.0, 2.0)


def score(train, today, n):
    h = train.reshape(-1, 16)
    x = h[:, :n]
    t = today[:, :n]

    def fit(col):
        return fit_predict(np.c_[x, h[:, col]], t)

    probs = [
        logistic(x, (h[:, 13] + 1e-10 >= threshold(h[:, 15], level)).astype(float), t)
        for level in LEVELS
    ]
    return np.column_stack([np.maximum(fit(13), 0), np.minimum(fit(14), 0), *probs])


def predict(bars, asof, notes):
    if any(not bars[s] for s in WIDE + ["XQQ"]):
        raise ValueError("Missing ticker history")
    if any(max(r[0] for r in bars[s]) != asof for s in WIDE + ["XQQ"]):
        raise ValueError("Data cutoff mismatch")
    p = build(bars)
    dates = sorted(d for d in p if "2026-09-10" <= d <= asof)
    if len(dates) < 35 or dates[0] != "2026-09-10" or dates[15] != START:
        raise ValueError("Need the original history and at least 20 replay sessions")
    mat = np.array([p[d] for d in dates])
    t = np.array(p["next"])
    out = {}
    for k in (11, 12):
        now = score(mat, t, k)
        walk = np.array(
            [score(mat[:i], mat[i, :, :12], k) for i in range(15, len(mat))]
        )
        residuals = mat[15:, :, 13] - walk[:, :, 0]
        touches = np.stack(
            [mat[15:, :, 13] + 1e-10 >= threshold(mat[15:, :, 15], v) for v in LEVELS],
            axis=2,
        )
        out[k] = {
            "now": now,
            "high_mae": abs(residuals).mean() * 100,
            "brier": ((walk[:, :, 2:] - touches) ** 2).mean(axis=(0, 1)),
            "upper": now[:, 0] + np.quantile(residuals, 0.9, axis=0),
        }
    reviewed = review_news(asof, notes, WIDE)
    out.update(
        asof=asof,
        training_days=len(mat),
        walk_days=len(mat) - 15,
        distance=t[:, 11],
        news=reviewed,
    )
    return out


def levels(result, opens=None):
    rows = []
    base = result[11]["now"]
    for i in np.argsort(-base[:, 0]):
        s = WIDE[i]
        r = {
            "ticker": s,
            "expected_high_return": base[i, 0],
            "upper_return": result[11]["upper"][i],
            "expected_low_return": base[i, 1],
            "X12_distance": result["distance"][i],
            "X12_high_return": result[12]["now"][i, 0],
            "X12_low_return": result[12]["now"][i, 1],
            "X12_upper_return": result[12]["upper"][i],
            "X13": result["news"][s]["events"] or None,
            "X13_flag": result["news"][s]["flag"],
            "X13_weight": None,
        }
        if opens is not None:
            o = float(opens[s])
            if not np.isfinite(o) or o <= 0:
                raise ValueError("Invalid open")
            r.update(
                open=o,
                expected_high=o * (1 + base[i, 0]),
                expected_low=o * (1 + base[i, 1]),
                upper_scenario=o * (1 + r["upper_return"]),
                X12_upper_scenario=o * (1 + r["X12_upper_return"]),
                X12_high=o * (1 + r["X12_high_return"]),
                X12_low=o * (1 + r["X12_low_return"]),
            )
        r["targets"] = {}
        for j, v in enumerate(LEVELS):
            info = {
                "probability": base[i, j + 2],
                "X12_probability": result[12]["now"][i, j + 2],
            }
            if opens is not None:
                info["price"] = round(o * (1 + threshold(o, v)), 2)
            r["targets"][str(v)] = info
        rows.append(r)
    return rows


def read_history(path, cutoff):
    """Exclude later bars before building features or fitting any transformations."""
    date.fromisoformat(cutoff)
    bars = {s: [] for s in WIDE + ["XQQ"]}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            symbol, day = row["ticker"], row["date"]
            if symbol in bars and day <= cutoff:
                bars[symbol].append(
                    [day]
                    + [
                        float(row[key])
                        for key in ("open", "high", "low", "close", "volume")
                    ]
                )
    return {s: sorted(values) for s, values in bars.items()}


def predict_close(history, today, n=11):
    """Columns 0..10 hold the base features. Column 11 is X12, 12 is the close return."""
    train = history.reshape(-1, 16)
    return fit_predict(np.c_[train[:, :n], train[:, 12]], today[:, :n])


def run(history=SAMPLE, cutoff="2026-12-24", opens=None, news=None):
    bars = read_history(history, cutoff)
    if (
        news is None
        and cutoff == "2026-12-24"
        and Path(history).resolve() == SAMPLE.resolve()
    ):
        news = historical_example()
    result = predict(bars, cutoff, news)
    panel = build(bars)
    days = sorted(d for d in panel if "2026-09-10" <= d <= cutoff)
    matrix = np.array([panel[d] for d in days])
    today = np.array(panel["next"])
    close = predict_close(matrix, today)
    alternative = predict_close(matrix, today, 12)
    net = (1 + close) * (1 - SELL_COST) - 1
    extra_net = (1 + alternative) * (1 - SELL_COST) - 1
    rows = levels(result, opens)
    for row in rows:
        i = WIDE.index(row["ticker"])
        row.update(
            close_return=close[i],
            net_return=net[i],
            X12_close_return=alternative[i],
            X12_net_return=extra_net[i],
        )
        if opens is not None:
            row["X12_close"] = row["open"] * (1 + alternative[i])
            row["expected_close"] = row["open"] * (1 + close[i])
    rows.sort(key=lambda row: row["net_return"], reverse=True)

    return {
        "as_of": cutoff,
        "training_days": len(days),
        "training_samples": len(days) * len(WIDE),
        "sell_cost": SELL_COST,
        "simulated_pick": rows[0]["ticker"] if max(net) > 0 else "CASH",
        "forecasts": rows,
        "backtest": backtest(matrix, days, result, 11),
        "X12_backtest": backtest(matrix, days, result, 12),
        "X12_simulated_pick": WIDE[int(extra_net.argmax())]
        if max(extra_net) > 0
        else "CASH",
        "X13_review": {key: value for key, value in news.items() if key != "events"}
        if isinstance(news, dict)
        else None,
    }


def backtest(matrix, days, result, n):
    # The first 15 trading days are the initial fit. All eight tickers move together in time.
    walk = np.array(
        [predict_close(matrix[:j], matrix[j], n) for j in range(15, len(days))]
    )
    actual = matrix[15:, :, 12]
    selected = np.argmax(walk, axis=1)
    trade = (1 + walk.max(axis=1)) * (1 - SELL_COST) > 1
    realized = (1 + actual[np.arange(len(walk)), selected][trade]) * (1 - SELL_COST) - 1
    return {
        "first_day": days[15],
        "days": len(walk),
        "predictions": actual.size,
        "close_mae_pp": 100 * abs(walk - actual).mean(),
        "zero_mae_pp": 100 * abs(actual).mean(),
        "high_mae_pp": result[n]["high_mae"],
        "touch_brier": dict(zip(map(str, LEVELS), result[n]["brier"])),
        "direction_correct": int((walk * actual > 0).sum()),
        "trades": int(trade.sum()),
        "profitable": int((realized > 0).sum()),
        "pnl_cad_fixed_1000": 1000 * realized.sum(),
    }


def legacy_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=SAMPLE)
    parser.add_argument(
        "--asof", default="2026-12-24", help="Last completed trading day (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--opens",
        type=Path,
        help="Optional JSON map of ticker to next session opening price",
    )
    parser.add_argument(
        "--news",
        type=Path,
        help="X13 pre-trade review JSON, see data/news_2026-12-29.json",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print all fields including X12 and P90"
    )
    args = parser.parse_args()

    def load(path):
        return json.loads(path.read_text(encoding="utf-8-sig")) if path else None

    result = run(args.history, args.asof, load(args.opens), load(args.news))
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return
    print(
        f"Data through {args.asof} | Next session | Simulated pick: {result['simulated_pick']}"
    )
    print("X1-X11 | Original baseline")
    print(
        "Ticker     Close       Net      High       Low   P(+0.5%)    P(+1%)    P(+2%)"
    )
    for row in result["forecasts"]:
        targets = row["targets"]
        print(
            f"{row['ticker']:6}"
            + "".join(
                f"{row[k]:+10.3%}"
                for k in (
                    "close_return",
                    "net_return",
                    "expected_high_return",
                    "expected_low_return",
                )
            )
            + "".join(f"{targets[str(k)]['probability']:10.1%}" for k in LEVELS)
        )
    print(
        "\nX12 | Distance to 20-session high | Simulated pick:",
        result["X12_simulated_pick"],
    )
    print(
        "Ticker   Distance      High       P90       Low     Close       Net   P(+0.5%)    P(+1%)    P(+2%)"
    )
    for row in sorted(result["forecasts"], key=lambda v: -v["X12_high_return"]):
        print(
            f"{row['ticker']:6}"
            + "".join(
                f"{row['X12_' + k]:+10.3%}"
                for k in (
                    "distance",
                    "high_return",
                    "upper_return",
                    "low_return",
                    "close_return",
                    "net_return",
                )
            )
            + "".join(
                f"{row['targets'][str(k)]['X12_probability']:10.1%}" for k in LEVELS
            )
        )
    print("\nX13 | Manual news review | Weight undecided")
    meta = result["X13_review"]
    if meta:
        print(
            "Session",
            meta["session"],
            "| Reviewed through",
            meta["reviewed_through_et"],
            "ET",
        )
        if meta.get("context"):
            print(meta["context"])
    for row in result["forecasts"]:
        print(
            row["ticker"],
            {
                1: "1 material update",
                0: "0 checked, no new material event",
                None: "NA unverified",
            }[row["X13_flag"]],
        )
        for event in row["X13"] or []:
            for key in (
                "published_et",
                "time_basis",
                "scope",
                "fact",
                "interpretation",
                "importance",
                "direction",
                "surprise",
                "priced_in",
                "risks",
                "question",
                "discussion",
                "source",
                "original_source",
            ):
                if event.get(key):
                    print(f"  {key}: {event[key]}")
    for key, label in [("backtest", "X1-X11"), ("X12_backtest", "X1-X12")]:
        stats = result[key]
        print(f"\n{label} | High MAE: {stats['high_mae_pp']:.3f} pp")
        print(
            f"Walk-forward: {stats['days']} days | Close MAE: {stats['close_mae_pp']:.3f} pp | Zero baseline: {stats['zero_mae_pp']:.3f} pp"
        )
        print(
            f"Simulated trades: {stats['trades']} | Profitable: {stats['profitable']} | P&L: CAD {stats['pnl_cad_fixed_1000']:.2f}"
        )


if __name__ == "__main__":
    import sys

    if "--profit" in sys.argv:
        from profit import main

        main()
    elif "--legacy" in sys.argv:
        sys.argv.remove("--legacy")
        legacy_main()
    else:
        from intraday import main

        main()
