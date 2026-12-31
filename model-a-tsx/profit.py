"""Predict the payoff of a target exit from prior completed daily bars."""

import json
import sys

import numpy as np

from downside import performance
from intraday import DATA, load, screen
from model_a import SELL_COST, build, fit_predict, threshold

LONG = DATA.with_name("long.csv.gz")


def panel(bars):
    data = {}
    market = {r[0]: r for r in bars["XQQ"]}
    for s, rows in bars.items():
        if s == "XQQ":
            continue
        p = build({s: rows, "XQQ": [market[a[0]] for a in rows]}, [s], minimum=22)
        for d, row in p.items():
            data.setdefault(d, {})[s] = row[0]
    return data


def decide(train, x, names, eligible):
    estimates = fit_predict(train, x[:, :12])
    picks = [i for i, s in enumerate(names) if s in eligible and estimates[i] > 0]
    if not picks:
        return None, None
    j = max(picks, key=lambda i: estimates[i])
    return j, float(estimates[j])


def replay(bars, data, target):
    hist = []
    trades = []
    for d, stocks in sorted(data.items()):
        names = list(stocks)
        x = np.array(list(stocks.values()))
        j = None
        if d >= "2024-01-01" and hist:
            j, estimate = decide(np.vstack(hist[-250:]), x, names, screen(bars, d)[0])
            if d == "next":
                return trades, {
                    "candidate": names[j] if j is not None else "CASH",
                    "expected_net": estimate,
                }
        t = threshold(x[:, 15], target)
        hits = x[:, 13] + 1e-10 >= t
        y = (1 + np.where(hits, t, x[:, 12])) * (1 - SELL_COST) - 1
        if j is not None:
            trades.append(
                {
                    "day": d,
                    "ticker": names[j],
                    "estimated": estimate,
                    "net_cad": float(1000 * y[j]),
                    "hit": bool(hits[j]),
                }
            )
        hist.append(np.c_[x[:, :12], y])
    raise ValueError("Missing next forecast")


def summary(rows):
    pnl = [t["net_cad"] for t in rows]
    return {
        **performance(pnl),
        "trades": len(pnl),
        "wins": sum(p > 0 for p in pnl),
        "extra_10bp_cad": round(sum(pnl) - len(pnl), 2),
        "extra_20bp_cad": round(sum(pnl) - 2 * len(pnl), 2),
        "without_best_cad": round(sum(pnl) - max(pnl, default=0), 2),
    }


def run():
    bars = load(LONG, "2026-12-30")
    data = panel(bars)
    results = {}
    for target in (1, 2):
        trades, forward = replay(bars, data, target)
        results[target] = {
            "development": summary([r for r in trades if r["day"] < "2026"]),
            "annual": {
                yr: summary([r for r in trades if r["day"].startswith(yr)])
                for yr in ("2024", "2025", "2026")
            },
            "research_only": forward,
            "ledger": trades,
        }
    chosen = max(results, key=lambda k: results[k]["development"]["net_cad"])
    check = results[chosen]
    robust = all(
        section["extra_10bp_cad"] > 0
        for section in (check["development"], check["annual"]["2026"])
    )
    return {
        "selected_target_pct": chosen,
        "results": results,
        "paper_action": check["research_only"]["candidate"] if robust else "CASH",
        "passes_cost_stress": robust,
    }


def main():
    a = run()
    if "--json" not in sys.argv:
        for item in a["results"].values():
            del item["ledger"]
    print(json.dumps(a, indent=2))


if __name__ == "__main__":
    main()
