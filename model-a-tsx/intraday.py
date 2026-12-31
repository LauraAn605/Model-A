"""Next-session CDR research. All returns are relative to each stock's open."""

import argparse
import csv
import gzip
import json
from datetime import date
from pathlib import Path

import numpy as np

from downside import DROP, assess, decision, risk_fit, summarize
from model_a import LEVELS, SELL_COST, build, score, threshold
from news_review import review_news

CORE = ["ANTH", "ORAC", "AMD", "NVDA", "SPCX", "AAPL"]
CANDIDATES = ["AMZN", "AVGO", "COIN", "GOOG", "META", "MSFT", "MU", "PLTR", "TSLA"]
DATA = Path(__file__).with_name("data") / "universe.csv"
MIN_TRAIN = 30
MIN_COMPARE = 20


def load(path, cutoff):
    date.fromisoformat(cutoff)
    bars = {s: [] for s in CORE + CANDIDATES + ["XQQ"]}
    reader = gzip.open if Path(path).suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s = r["ticker"]
            if s in bars and r["date"] <= cutoff:
                bars[s].append(
                    [r["date"]]
                    + [float(r[k]) for k in ("open", "high", "low", "close", "volume")]
                )
    for rows in bars.values():
        rows.sort()
        if not rows or rows[-1][0] != cutoff:
            raise ValueError("Missing cutoff bar")
    return bars


def screen(bars, before="next"):
    candidates = {}
    for s in CANDIDATES:
        rows = [r for r in bars[s] if r[0] < before][-60:]
        if len(rows) != 60:
            continue
        turnover = float(np.median([r[1] * r[5] for r in rows]))
        hits = sum(bool(r[2] / r[1] - 1 + 1e-10 >= threshold(r[1], 1)) for r in rows)
        candidates[s] = {"hits": hits, "median_cad": turnover}
    eligible = [s for s in candidates if candidates[s]["median_cad"] >= 3_000_000]
    eligible.sort(
        key=lambda s: (candidates[s]["hits"], candidates[s]["median_cad"]), reverse=True
    )
    return CORE + eligible[:4], candidates


def panels(bars):
    data = {}
    for s in CORE + CANDIDATES:
        rows = bars[s]
        market = bars["XQQ"][-len(rows) :]
        p = build({s: rows, "XQQ": market}, [s], minimum=22)
        data[s] = {d: np.array(a[0]) for d, a in p.items()}
    return data


def ridge(train, test, n):
    # Solve high, low and close together, one coefficient vector per outcome.
    x = train[:, :n]
    mean = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-10] = 1
    z = np.clip((x - mean) / sd, -3, 3)
    center = z.mean(0)
    z -= center
    y = train[:, [13, 14, 12]]
    beta = np.linalg.solve(z.T @ z + len(y) * np.eye(n), z.T @ (y - y.mean(0)))
    intercept = y.mean(0) - center @ beta
    value = intercept + np.clip((test[:, :n] - mean) / sd, -3, 3) @ beta
    return value, {
        "mean": mean.tolist(),
        "scale": sd.tolist(),
        "intercept": intercept.tolist(),
        "weights": beta.T.tolist(),
    }


def fit(train, test, n):
    values, formula = ridge(train, test, n)
    predictions = score(train, test, n)
    return np.column_stack([predictions, values[:, 2]]), formula


def exit_return(row, level=1):
    target = threshold(row[15], level)
    gross = target if row[13] + 1e-10 >= target else row[12]
    return float((1 + gross) * (1 - SELL_COST) - 1)


def metrics(history):
    if not history:
        return None
    a = np.asarray(history)
    return {
        "days": len(a),
        "high_mae_pp": float(abs(a[:, 0]).mean() * 100),
        "brier_1": float(a[:, 1].mean()),
        "close_mae_pp": float(abs(a[:, 2]).mean() * 100),
        "low_mae_pp": float(abs(a[:, 3]).mean() * 100),
    }


def choose(history, criterion="brier_1"):
    # Only past matched observations. A tie keeps the shared model.
    if len(history["individual"]) < MIN_COMPARE:
        return "shared"
    return min(("shared", "individual"), key=lambda k: metrics(history[k])[criterion])


def describe(pred, errors):
    return {
        "high": pred[0],
        "low": pred[1],
        "touch": dict(zip(map(str, LEVELS), pred[2:5])),
        "close": pred[5],
        "p90": pred[0] + np.quantile([a[0] for a in errors], 0.9)
        if len(errors) >= MIN_COMPARE
        else None,
    }


def run(path=DATA, cutoff="2026-12-30", news=None, opens=None):
    bars = load(path, cutoff)
    if len(bars["XQQ"]) < 121:
        raise ValueError("Need at least 121 benchmark sessions")
    data = panels(bars)
    watch, screening = screen(bars)
    reviewed = review_news(cutoff, news, list(data))
    days = [r[0] for r in bars["XQQ"]][-60:]
    report = {
        "as_of": cutoff,
        "screen": screening,
        "watchlist": watch,
        "forecasts": {},
        "comparison": {},
        "paper": {},
    }
    for n in (11, 12):
        histories = {s: {"shared": [], "individual": []} for s in data}
        trades = []
        ledger = []
        key = f"X1-X{n}"
        for day in days + ["next"]:
            panel = {
                s: np.array([r for d, r in p.items() if d < day and d != "next"])
                for s, p in data.items()
            }
            valid = [s for s in data if day in data[s] and len(panel[s])]
            pool = np.vstack([a for a in panel.values() if len(a)])
            shared, formula = fit(pool, np.array([data[s][day][:12] for s in valid]), n)
            shared_risk = risk_fit(
                pool, np.array([data[s][day][:12] for s in valid]), n
            )
            risks = {}
            active = screen(bars, day)[0] if day != "next" else watch
            choices = []
            if day == "next":
                report.setdefault("shared_formula", {})[key] = formula
            for i, s in enumerate(valid):
                row = data[s][day]
                history = histories[s]
                local, params = fit(panel[s], row[None, :12], n)
                predictions = {"shared": shared[i], "individual": local[0]}
                mode = choose(history)
                selected = predictions[mode]
                if s in active:
                    choices.append((float(selected[3]), s))
                    # Use the same fit as the upside probability. Never inspect today's labels.
                    down, miss = (
                        shared_risk[i]
                        if mode == "shared"
                        else risk_fit(panel[s], row[None, :12], n)[0]
                    )
                    risks[s] = assess(float(selected[3]), down, miss)
                if day != "next":
                    if len(panel[s]) >= MIN_TRAIN:
                        hit = float(row[13] + 1e-10 >= threshold(row[15], 1))
                        for label, pred in predictions.items():
                            history[label].append(
                                (
                                    row[13] - pred[0],
                                    (pred[3] - hit) ** 2,
                                    row[12] - pred[5],
                                    row[14] - pred[1],
                                )
                            )
                    continue
                if s not in watch:
                    continue
                info = report["forecasts"].setdefault(
                    s,
                    {
                        "training_rows": len(panel[s]),
                        "X12_distance": row[11],
                        "X13": reviewed[s],
                        "X13_weight": None,
                    },
                )
                modes = {
                    outcome: choose(history, outcome + "_mae_pp")
                    for outcome in ("high", "low", "close")
                }
                modes.update(touch=mode, p90=modes["high"])
                info[key] = dict(
                    risk=risks[s],
                    fit_by_target=modes,
                    selected=mode,
                    individual_formula=params,
                    **{
                        label: describe(pred, history[label])
                        for label, pred in predictions.items()
                    },
                )
                info[key]["forecast"] = {
                    outcome: info[key][label][outcome]
                    for outcome, label in modes.items()
                }
                report["comparison"].setdefault(s, {})[key] = {
                    label: metrics(h) for label, h in history.items()
                }
                if opens is not None:
                    o = float(opens[s])
                    if not np.isfinite(o) or o <= 0:
                        raise ValueError("Invalid opening price")
                    info["target_prices"] = {
                        str(t): round(o * (1 + threshold(o, t)), 2) for t in LEVELS
                    }
                    info[key]["high_price"] = o * (1 + info[key]["forecast"]["high"])
            probability, pick = max(choices)
            plan = decision(pick, risks)
            if day != "next":
                actual = data[pick][day]
                realized = exit_return(actual)
                ledger.append(
                    {
                        **plan,
                        "date": day,
                        "baseline_return": realized,
                        "filtered_return": realized if plan["eligible"] else 0.0,
                        "dropped": bool(actual[14] <= -DROP + 1e-10),
                        "prior_drop_rate": float(
                            np.mean(panel[pick][:, 14] <= -DROP + 1e-10)
                        ),
                    }
                )
                trades.append(
                    [
                        day,
                        pick,
                        probability,
                        *[exit_return(actual, t) for t in LEVELS],
                        float((1 + actual[12]) * (1 - SELL_COST) - 1),
                    ]
                )
        report["paper"][key] = {
            "next_highest_probability": pick,
            "risk_filter": {**summarize(ledger), "next": plan},
            "days": len(trades),
            "net_per_1000_cad": {
                label: round(sum(t[j] for t in trades) * 1000, 2)
                for j, label in enumerate(["0.5%", "1%", "2%", "close"], 3)
            },
            "trades": trades,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, default=DATA)
    parser.add_argument("--asof", default="2026-12-30")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--news", type=Path)
    parser.add_argument("--opens", type=Path)
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig")) if path else None

    result = run(args.history, args.asof, read(args.news), read(args.opens))
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
        return
    print("CAD CDRs | Through", args.asof, "| Next session relative to open")
    for key, paper in result["paper"].items():
        print(
            key,
            "| Simulated net CAD on fixed 1,000 per day:",
            paper["net_per_1000_cad"],
        )
        risk = paper["risk_filter"]
        plan = risk["next"]
        print(
            "Paper +1% decision:",
            plan["action"],
            "| Candidate:",
            plan["candidate"],
            "| Reasons:",
            ", ".join(plan["skip_reasons"]) or "passes both checks",
        )
        print(
            "Filtered +1%:",
            risk["trades"],
            "trades,",
            risk["cash_days"],
            "cash days |",
            risk["filtered"],
        )
        print(
            "Ticker High/Touch   Rows     High     P90      Low   P(+0.5%)   P(+1%)   P(+2%)   Close   P(-2%)  Net(+1%)"
        )
        for s, v in result["forecasts"].items():
            choice = "/".join(v[key]["fit_by_target"][k][:3] for k in ("high", "touch"))
            p = v[key]["forecast"]
            risk_row = v[key]["risk"]
            net = risk_row["expected_net"]
            ev = "NA" if net is None else f"{net:.2%}"
            upper = "NA" if p["p90"] is None else f"{p['p90']:.2%}"
            print(
                f"{s:6} {choice:11} {v['training_rows']:4} {p['high']:8.2%} {upper:>7} {p['low']:8.2%} "
                + "".join(f"{val:9.1%}" for val in p["touch"].values())
                + f" {p['close']:8.2%} {risk_row['p_drop_2']:8.1%} {ev:>9}"
            )
    print("X12 distance | X13 manual review (weight undecided)")
    for s, v in result["forecasts"].items():
        print(s, f"{v['X12_distance']:.2%}", json.dumps(v["X13"], ensure_ascii=False))


if __name__ == "__main__":
    main()
