"""Pre-open risk estimates for the existing +1% take-profit simulation."""

import numpy as np

from model_a import SELL_COST, fit_predict, logistic, threshold

DROP = 0.02
MAX_DROP_PROB = 0.25
TARGET = 0.01


def risk_fit(train, test, n):
    """Return P(low/open <= .98) and the conditional mean close on target misses."""
    x = train[:, :n]
    t = test[:, :n]
    down = logistic(x, (train[:, 14] <= -DROP + 1e-10).astype(float), t)
    missed = train[:, 13] + 1e-10 < threshold(train[:, 15], 100 * TARGET)
    if not missed.any():
        return [(float(p), None) for p in down]
    miss_close = fit_predict(np.c_[x[missed], train[missed, 12]], t)
    return [(float(p), float(np.clip(c, -1, TARGET))) for p, c in zip(down, miss_close)]


def assess(p_hit, p_drop, miss_close):
    reasons = []
    net = None
    if miss_close is None:
        reasons.append("insufficient_misses")
    else:
        gross = p_hit * TARGET + (1 - p_hit) * miss_close
        net = (1 + gross) * (1 - SELL_COST) - 1
        if net <= 0:
            reasons.append("nonpositive_expected_net")
    if p_drop > MAX_DROP_PROB:
        reasons.append("downside_limit")
    return {
        "p_hit_1": p_hit,
        "p_drop_2": p_drop,
        "miss_close": miss_close,
        "expected_net": net,
        "skip_reasons": reasons,
        "eligible": not reasons,
    }


def decision(symbol, risks):
    candidate = risks[symbol]
    return {
        "candidate": symbol,
        "action": symbol if candidate["eligible"] else "CASH",
        **candidate,
    }


def performance(pnl):
    path = np.cumsum([0.0, *pnl])
    return {
        "net_cad": round(float(path[-1]), 2),
        "max_drawdown_cad": round(float((np.maximum.accumulate(path) - path).max()), 2),
        "worst_day_cad": round(float(min([0.0, *pnl])), 2),
    }


def summarize(ledger):
    all_days = [1000 * r["baseline_return"] for r in ledger]
    filtered = [1000 * r["filtered_return"] for r in ledger]
    skipped = [r for r in ledger if not r["eligible"]]
    controls = {}
    for reason in ("nonpositive_expected_net", "downside_limit"):
        mask = [reason not in r["skip_reasons"] for r in ledger]
        controls[reason] = {
            "trades": sum(mask),
            **performance([p if ok else 0.0 for p, ok in zip(all_days, mask)]),
        }
    return {
        "single_rule": controls,
        "random_same_trade_count_mean_cad": round(
            sum(all_days) * (len(ledger) - len(skipped)) / len(ledger), 2
        ),
        "days": len(ledger),
        "trades": len(ledger) - len(skipped),
        "cash_days": len(skipped),
        "skipped_winners": sum(r["baseline_return"] > 0 for r in skipped),
        "skipped_losers": sum(r["baseline_return"] < 0 for r in skipped),
        "baseline": performance(all_days),
        "filtered": performance(filtered),
        "cash_only": performance([0.0] * len(ledger)),
        "candidate_drop_brier": float(
            np.mean([(r["p_drop_2"] - r["dropped"]) ** 2 for r in ledger])
        ),
        "historical_rate_brier": float(
            np.mean([(r["prior_drop_rate"] - r["dropped"]) ** 2 for r in ledger])
        ),
        "ledger": ledger,
    }
