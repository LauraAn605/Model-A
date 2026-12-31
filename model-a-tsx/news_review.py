"""X13: one manual news flag per ticker, independent of market-model fitting."""

import json
from datetime import date, datetime, time
from pathlib import Path

EXAMPLE = Path(__file__).with_name("data") / "news_2026-12-29.json"
FIELDS = (
    "event_id",
    "published_et",
    "scope",
    "source",
    "fact",
    "interpretation",
    "direction",
    "importance",
    "priced_in",
    "surprise",
    "risks",
    "question",
)


def _et(value):
    """Compare local Toronto wall times at minute precision."""
    return datetime.strptime(value, "%Y-%m-%dT%H:%M")


def review_news(cutoff, review, symbols):
    if review is None:
        review = {}
    if isinstance(review, list):
        # Accept the original date-only format as context. It cannot verify freshness.
        for note in review:
            if (
                date.fromisoformat(note["date"]) > date.fromisoformat(cutoff)
                or not note["tickers"]
                or not set(note["tickers"]).issubset(symbols)
                or not all(note[k] for k in ("fact", "interpretation", "source"))
            ):
                raise ValueError("Invalid news coverage or date")
        return {
            s: {"flag": None, "events": [n for n in review if s in n["tickers"]]}
            for s in symbols
        }
    result = {s: {"flag": None, "events": []} for s in symbols}
    if not review:
        return result
    if review["price_date"] != cutoff:
        raise ValueError("X13 price_date must match the last price session")
    start = _et(cutoff + "T" + review["close_et"])
    end = _et(review["reviewed_through_et"])
    opening = datetime.combine(date.fromisoformat(review["session"]), time(9, 30))
    if not start <= end < opening or start.date() >= opening.date():
        raise ValueError(
            "Review must end after the price close and before the target open"
        )
    checked = set(review["checked"])
    if not checked.issubset(symbols):
        raise ValueError("Unknown ticker in X13 coverage")
    for s in checked:
        result[s]["flag"] = 0
    seen = set()
    for event in review["events"]:
        if not all(isinstance(event.get(k), str) and event[k].strip() for k in FIELDS):
            raise ValueError("Missing X13 event fields")
        if event["scope"] not in {"company", "industry", "market"} or not event[
            "source"
        ].startswith("https://"):
            raise ValueError("Specify company, industry or market and an HTTPS source")
        if not start < _et(event["published_et"]) <= end:
            raise ValueError("Event outside the pre-trade review window")
        if not event["tickers"] or not set(event["tickers"]).issubset(checked):
            raise ValueError("Event ticker missing from review coverage")
        for s in event["tickers"]:
            key = (s, event["event_id"])
            if key not in seen:
                result[s]["flag"] = 1
                result[s]["events"].append(event)
                seen.add(key)
    return result


def historical_example():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))
