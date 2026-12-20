"""Market-wide sentiment features for XGBoost trading-date inputs."""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
HISTORICAL = DATA_DIR / "research_daily_sentiment_2026.csv"
LIVE = DATA_DIR / "news_scored.csv"
NPT = ZoneInfo("Asia/Kathmandu")


def parse_timestamp(value):
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result.astimezone(NPT) if result.tzinfo else None
    except (AttributeError, TypeError, ValueError):
        return None


def market_sentiment_for_dates(dates, historical=HISTORICAL, live=LIVE):
    """Return as-of market scores and availability, matching the research windows.

    Historical date-only news is available the next calendar day. Recent news
    must have both been published and collected before local midnight on the
    input day. Missing sentiment is zero only with availability set to zero.
    """
    history = pd.read_csv(historical)
    history = history[history["symbol"] == "NEPSE"].copy()
    if history.empty or history["date"].duplicated().any():
        raise ValueError("Historical market sentiment is missing or has duplicate dates")
    if not (history["window_end_exclusive"] == history["date"]).all():
        raise ValueError("Historical sentiment windows are not aligned to input dates")
    by_date = {str(row.date): (row.sentiment_score, int(row.news_available))
               for row in history.itertuples()}
    history_end = max(by_date)
    articles = []
    if Path(live).exists():
        with Path(live).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                published = parse_timestamp(row.get("published_at", ""))
                collected = parse_timestamp(row.get("collected_at", ""))
                try:
                    score = float(row.get("score", ""))
                    symbols = json.loads(row.get("matched_symbols", "[]"))
                except (ValueError, TypeError, json.JSONDecodeError):
                    continue
                if (published and collected and isinstance(symbols, list) and "NEPSE" in symbols
                        and math.isfinite(score) and -1 <= score <= 1):
                    articles.append((published, collected, score))
    dates = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    result = []
    previous = None
    for day in dates:
        key = day.strftime("%Y-%m-%d")
        if key in by_date:
            score, available = by_date[key]
            if available not in (0, 1) or (available and (not math.isfinite(score) or not -1 <= score <= 1)):
                raise ValueError(f"Invalid historical sentiment for {key}")
            result.append((float(score) if available else 0.0, available))
        elif key > history_end and previous is not None:
            start = datetime.combine(previous.date(), time.min, NPT)
            cutoff = datetime.combine(day.date(), time.min, NPT)
            values = [score for published, collected, score in articles
                      if start <= published < cutoff and collected < cutoff and published <= collected]
            result.append((sum(values) / len(values), 1) if values else (0.0, 0))
        else:
            result.append((0.0, 0))
        previous = day
    return pd.DataFrame(result, columns=["market_sentiment", "sentiment_available"])
