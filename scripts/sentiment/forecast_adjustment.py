"""Create an experimental price adjustment from news available before a forecast."""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

NPT = ZoneInfo("Asia/Kathmandu")
MAX_ADJUSTMENT = 0.005


def parse_time(value):
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.astimezone(timezone.utc) if parsed.tzinfo else None
    except (AttributeError, TypeError, ValueError):
        return None


def adjustment_scores(news_path, as_of, window_hours):
    """Average relevant news published and collected before the forecast cutoff."""
    as_of = as_of.astimezone(timezone.utc)
    cutoff = as_of - timedelta(hours=window_hours)
    scores = {}
    try:
        with Path(news_path).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                published = parse_time(row.get("published_at", ""))
                collected = parse_time(row.get("collected_at", ""))
                if not published or not collected or not (cutoff <= published <= as_of and collected <= as_of):
                    continue
                try:
                    value = float(row["score"])
                    symbols = json.loads(row["matched_symbols"])
                    if not math.isfinite(value) or not -1 <= value <= 1 or not isinstance(symbols, list):
                        continue
                except (KeyError, ValueError, TypeError, json.JSONDecodeError):
                    continue
                for symbol in set(s for s in symbols if isinstance(s, str)):
                    scores.setdefault(symbol, []).append(value)
    except OSError:
        return {}
    return scores


def make_adjusted(ensemble, symbol, scores, as_of):
    """Apply a proportional OHLC adjustment, with an unadjusted fallback."""
    selected = scores.get(symbol) or (scores.get("NEPSE") if symbol != "NEPSE" else None) or []
    scope = "symbol" if scores.get(symbol) else "market" if selected else "unavailable"
    score = sum(selected) / len(selected) if selected else 0.0
    adjustment = MAX_ADJUSTMENT * score
    result = dict(ensemble)
    result["model"] = "Sentiment-adjusted"
    for field in ("predicted_open", "predicted_high", "predicted_low", "predicted_close"):
        result[field] = ensemble[field] * (1 + adjustment)
    result["change"] = result["predicted_close"] - result["today_close"]
    result["change_pct"] = result["change"] / result["today_close"] * 100
    result.update(sentiment_score=round(score, 4), sentiment_article_count=len(selected),
                  sentiment_scope=scope, sentiment_adjustment_pct=round(adjustment * 100, 4),
                  sentiment_as_of=as_of.isoformat(), base_predicted_close=ensemble["predicted_close"],
                  lstm_mae=None, xgboost_mae=None, recommended_model=None)
    return result


def last_market_day(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        dates = [int(float(row["date"])) for row in csv.DictReader(handle) if row.get("date")]
    return datetime.fromtimestamp(max(dates), timezone.utc).date()


def build_adjusted(ensemble, data_dir, news_path, now=None):
    now = (now or datetime.now(timezone.utc)).astimezone(NPT)
    result = {}
    cache = {}
    for symbol, item in ensemble.items():
        base_day = last_market_day(Path(data_dir) / f"{symbol}.csv")
        target_day = datetime.fromisoformat(item["date"]).date()
        if base_day >= target_day:
            raise ValueError(f"{symbol}: market data date must precede forecast target")
        as_of = min(now, datetime.combine(base_day, time(21), NPT))
        hours = 72 if as_of.weekday() == 0 else 24
        key = (as_of, hours)
        if key not in cache:
            cache[key] = adjustment_scores(news_path, as_of, hours)
        result[symbol] = make_adjusted(item, symbol, cache[key], as_of)
    return result
