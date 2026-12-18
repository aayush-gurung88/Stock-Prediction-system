"""Export recent NEPSE headline sentiment for the ArthaVed dashboard."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    from .symbols import ACTIVE_SYMBOLS
except ImportError:
    from symbols import ACTIVE_SYMBOLS


NPT = ZoneInfo("Asia/Kathmandu")
SCORED_PATH = Path(__file__).resolve().parents[1] / "data" / "news_scored.csv"
OUTPUT_PATH = Path(__file__).resolve().parents[2] / "web" / "data" / "sentiment.json"


def label_for(score: float) -> str:
    return "Bullish" if score > 0.15 else "Bearish" if score < -0.15 else "Neutral"


def parse_timestamp(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def load_recent(window_hours: int, now: datetime) -> list[dict[str, object]]:
    if not SCORED_PATH.exists():
        return []
    cutoff = now.astimezone(ZoneInfo("UTC")) - timedelta(hours=window_hours)
    articles = []
    with SCORED_PATH.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            value = row.get("published_at", row.get("timestamp", ""))
            published_at = parse_timestamp(value)
            if published_at is None or published_at.tzinfo is None:
                continue
            published_utc = published_at.astimezone(ZoneInfo("UTC"))
            if published_utc < cutoff or published_utc > now.astimezone(ZoneInfo("UTC")):
                continue
            try:
                symbols = json.loads(row.get("matched_symbols", "[]"))
                score = float(row.get("score", 0.0))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            articles.append({
                "timestamp": published_at.isoformat(), "source": row.get("source", ""),
                "title": row.get("title", ""), "url": row.get("url", ""),
                "matched_symbols": symbols, "score": round(max(-1.0, min(1.0, score)), 4),
                "label": row.get("label") or label_for(score),
            })
    return articles


def summary(articles: list[dict[str, object]]) -> dict[str, object]:
    scores = [float(article["score"]) for article in articles]
    score = round(sum(scores) / len(scores), 4) if scores else 0.0
    headlines = sorted(articles, key=lambda item: (abs(float(item["score"])), item["timestamp"]), reverse=True)[:5]
    return {"score": score, "label": label_for(score), "article_count": len(articles), "top_headlines": headlines}


def main() -> int:
    now = datetime.now(NPT)
    window_hours = 72 if now.weekday() == 6 else 24
    articles = load_recent(window_hours, now)
    by_symbol = {}
    for symbol in ACTIVE_SYMBOLS:
        by_symbol[symbol] = summary([article for article in articles if symbol in article["matched_symbols"]])
    payload = {
        "updated_at": now.isoformat(timespec="seconds"),
        "window_hours": window_hours,
        "market_sentiment": by_symbol["NEPSE"],
        "symbols": by_symbol,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {OUTPUT_PATH} with {len(by_symbol)} symbol summaries and {len(articles)} recent article(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

