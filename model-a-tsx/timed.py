"""Intraday paper research: choose on October-November only, evaluate December once."""

import csv
import gzip
import math
from collections import defaultdict

import numpy as np

from downside import performance
from intraday import DATA, load, panels, screen
from model_a import fit_predict

BARS = DATA.with_name("bars.csv.gz")
SPLIT = "2026-12-01"
RULES = [(side, target) for side in ("momentum", "reversal") for target in (1, 2)]


def read(path=BARS):
    days = defaultdict(lambda: defaultdict(dict))
    with gzip.open(path, "rt") as f:
        for day, s, t, *row in csv.reader(f):
            if (day, s, t) == ("2026-10-16", "AMD", "12:10"):
                continue
            days[day][s][t] = tuple(map(float, row))
    return days


def pick(session, watch, side):
    moves = []
    for s in watch:
        rows = session.get(s, {})
        start = [v for t, v in sorted(rows.items()) if "09:30" <= t < "10:00"]
        if (
            len(start) < 5
            or "09:55" not in rows
            or sum(x[4] * x[3] for x in start) < 100000
        ):
            continue
        change = start[-1][3] / start[0][0] - 1
        if abs(change) >= 0.005 and (change > 0) == (side == "momentum"):
            moves.append((abs(change), s))
    return max(moves)[1] if moves else None


def trade(rows, close, target, drag=0.01):
    if "10:05" not in rows:
        return None
    buy = rows["10:05"][0] + drag
    units = math.floor(1000 / buy)
    limit = math.ceil(buy * (100 + target) - 1e-8) / 100
    stop = math.floor(buy * 99 + 1e-8) / 100
    exit_price, reason, when = close - drag, "close", "close"
    for t, (o, h, l, c, v) in sorted(rows.items()):
        if t < "10:05":
            continue
        if l <= stop:
            exit_price, reason, when = min(stop, o) - drag, "stop", t
            break
        if h >= limit + 0.01 - 1e-8:
            exit_price, reason, when = limit, "target", t
            break
    return {
        "net": units * (exit_price * 0.999 - buy),
        "reason": reason,
        "time": when,
        "buy": buy,
        "sell": exit_price,
        "units": units,
    }


def simulate(bars, daily, rule, drag=0.01):
    side, target = rule
    out = []
    closes = {(s, r[0]): r[4] for s, z in daily.items() for r in z}
    for d, session in sorted(bars.items()):
        watch = screen(daily, d)[0]
        s = pick(session, watch, side)
        result = trade(session[s], closes[s, d], target, drag) if s else None
        out.append(
            {"date": d, "ticker": s, **(result or {"net": 0.0, "reason": "cash"})}
        )
    return out


def stats(rows):
    pnl = [r["net"] for r in rows]
    return {
        **performance(pnl),
        "trades": sum(r["reason"] != "cash" for r in rows),
        "wins": sum(v > 0 for v in pnl),
    }


def select(results):
    scores = {k: stats([r for r in v if r["date"] < SPLIT]) for k, v in results.items()}
    valid = [k for k, v in scores.items() if v["trades"] >= 15]
    return max(valid, key=lambda k: scores[k]["net_cad"]), scores


def direct(bars, daily, target, drag=0.01):
    """Fit realized, cost-adjusted payoffs from previously completed sessions."""
    x = panels(daily)
    history = []
    ledger = []
    for d, session in sorted(bars.items()):
        watch = screen(daily, d)[0]
        candidates = []
        training = []
        for s, panel in x.items():
            if d not in panel:
                continue
            rows = session.get(s, {})
            start = [v for t, v in sorted(rows.items()) if "09:30" <= t < "10:00"]
            if (
                len(start) < 5
                or "09:55" not in rows
                or sum(b[4] * b[3] for b in start) < 100000
            ):
                continue
            o = start[0][0]
            latest = start[-1][3]
            prev = next(r[4] for r in reversed(daily[s]) if r[0] < d)
            features = [
                *panel[d][:12],
                o / prev - 1,
                latest / o - 1,
                max(b[1] for b in start) / o - 1,
                min(b[2] for b in start) / o - 1,
            ]
            if s in watch:
                candidates.append((s, features))
            training.append((s, features))
        chosen = None
        estimate = None
        if candidates and len(history) >= 60:
            pred = fit_predict(np.array(history), np.array([a[1] for a in candidates]))
            estimate = float(max(pred))
            if estimate > 0:
                chosen = candidates[int(pred.argmax())][0]
        result = None
        for s, f in training:
            close = next(r[4] for r in daily[s] if r[0] == d)
            realized = trade(session[s], close, target, drag)
            if realized:
                history.append(f + [realized["net"]])
                if s == chosen:
                    result = realized
        ledger.append(
            {
                "date": d,
                "ticker": chosen,
                "estimate_cad": estimate,
                **(result or {"net": 0.0, "reason": "cash"}),
            }
        )
    return ledger


RULES.extend([("direct", 1), ("direct", 2)])


def evaluate(bars, daily, rule, drag=0.01):
    if rule[0] == "direct":
        return direct(bars, daily, rule[1], drag)
    return simulate(bars, daily, rule, drag)


if __name__ == "__main__":
    daily = load(DATA, "2026-12-30")
    bars = read()
    results = {k: evaluate(bars, daily, k) for k in RULES}
    best, dev = select(results)
    print(
        "Best development result with >=15 trades:",
        best,
        "| Cash beats all development rules" if dev[best]["net_cad"] <= 0 else "",
    )
    for k, v in results.items():
        print(
            k,
            "development",
            dev[k],
            "December",
            stats([r for r in v if r["date"] >= SPLIT]),
        )
