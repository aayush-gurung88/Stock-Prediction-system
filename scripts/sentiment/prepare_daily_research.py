"""Build research-only daily sentiment from the dated NEPSE news dataset."""

from __future__ import annotations

import csv
import argparse
import hashlib
import io
import json
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

from collector import matched_symbols
from scorer import finbert_scores, is_nepali, lexicon_score, nepali_scores
from research_scorer import adjust_research_score
from symbols import ACTIVE_SYMBOLS

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://huggingface.co/datasets/Vasu911/nepse-news-datasets/resolve/main/clean/news_sentiment.csv"
OUTPUT = ROOT / "data" / "research_daily_sentiment_2026.csv"
REPORT = ROOT / "data" / "research_daily_sentiment_2026_report.json"
START = date(2026, 1, 1)
END = date(2026, 11, 25)


def trading_dates(symbol):
    with (ROOT / "data" / f"{symbol}.csv").open(encoding="utf-8", newline="") as handle:
        return sorted({datetime.fromtimestamp(float(row["date"]), timezone.utc).date()
                       for row in csv.DictReader(handle) if row.get("date")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--routine-neutral", action="store_true", help="Apply experimental Nepali notice rules to separate research files.")
    args = parser.parse_args()
    output_path = OUTPUT.with_name("research_daily_sentiment_2026_routine_neutral.csv") if args.routine_neutral else OUTPUT
    report_path = REPORT.with_name("research_daily_sentiment_2026_routine_neutral_report.json") if args.routine_neutral else REPORT
    response = requests.get(SOURCE, timeout=45)
    response.raise_for_status()
    source_hash = hashlib.sha256(response.content).hexdigest()
    rows = []
    seen = set()
    reader = csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"), newline=""))
    for row in reader:
        try:
            day = date.fromisoformat(row.get("date", ""))
        except ValueError:
            continue
        title = row.get("title", "").strip()
        key = (day, title.casefold())
        if not title or key in seen or not START <= day <= END:
            continue
        seen.add(key)
        symbols = matched_symbols(title)
        if symbols:
            rows.append((day, title, symbols))

    scores = [None] * len(rows)
    for is_ne, score_fn in ((False, finbert_scores), (True, nepali_scores)):
        indices = [i for i, (_, title, _) in enumerate(rows) if is_nepali(title) == is_ne]
        if not indices:
            continue
        print(f"Scoring {len(indices)} {'Nepali' if is_ne else 'English'} headlines", flush=True)
        values = score_fn([rows[i][1] for i in indices], local_files_only=True)
        if values is None or len(values) != len(indices):
            raise RuntimeError("A sentiment model is unavailable. No research output was written.")
        for index, value in zip(indices, values):
            scores[index] = max(-1.0, min(1.0, 0.8 * value + 0.2 * lexicon_score(rows[index][1])))

    changed_count = 0
    if args.routine_neutral:
        for index, (_, title, _) in enumerate(rows):
            scores[index], changed = adjust_research_score(title, scores[index])
            changed_count += changed
    by_day = defaultdict(list)
    for (day, _, symbols), score in zip(rows, scores):
        for symbol in symbols:
            by_day[(symbol, day)].append(score)

    output = []
    report = {"dataset_url": SOURCE, "dataset_sha256": source_hash,
              "start": START.isoformat(), "end": END.isoformat(),
              "matched_headlines": len(rows), "symbols": {},
              "routine_neutral_enabled": args.routine_neutral,
              "routine_neutral_headlines": changed_count,
              "availability_rule": "Date-only headlines are available from the next calendar day. Each trading-date row covers news from the previous trading date through the day before the current date.",
              "limitations": "Research-only publisher content; model-scored headlines; missing news is not neutral; company matching uses existing aliases."}
    for symbol in ACTIVE_SYMBOLS:
        dates = trading_dates(symbol)
        previous = None
        covered = 0
        relevant_dates = 0
        for day in dates:
            if START <= day <= END:
                window_start = max(START, previous or START)
                values = []
                news_day = window_start
                while news_day < day:
                    values.extend(by_day.get((symbol, news_day), []))
                    news_day += timedelta(days=1)
                covered += bool(values)
                relevant_dates += 1
                output.append({"date": day.isoformat(), "symbol": symbol,
                               "window_start": window_start.isoformat(),
                               "window_end_exclusive": day.isoformat(),
                               "sentiment_score": round(sum(values) / len(values), 6) if values else "",
                               "article_count": len(values), "news_available": int(bool(values))})
            previous = day
        report["symbols"][symbol] = {"trading_dates": relevant_dates, "with_news": covered,
                                     "missing_news": relevant_dates - covered}

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {output_path} and {report_path}")
    print(f"[OK] Headlines scored: {len(rows)}")
    print(f"[OK] Routine notices neutralized: {changed_count}")
    for symbol in ("NEPSE", "NABIL", "ADBL", "SBI"):
        print(f"{symbol}: {report['symbols'][symbol]}")


if __name__ == "__main__":
    main()
