#!/usr/bin/env python3
"""Run ArthaVed's scheduled daily data and prediction pipeline safely.

This runner is intentionally non-interactive so it can be launched by Windows
Task Scheduler.  It logs every child process to ``scripts/auto_update.log`` and
only retrains models when the scraper adds data, unless ``--force`` is used.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
LOG_PATH = SCRIPT_DIR / "auto_update.log"
NPT = ZoneInfo("Asia/Kathmandu")
INCLUDE_TODAY_AFTER = time(15, 15)
MAX_STALE_SCHEDULED_DAYS = 3
STEP_TIMEOUTS = {
    "collect_sentiment": 60,
    # FinBERT can take longer than one minute to load on CPU.  It still has a
    # bounded timeout so a stuck scoring process cannot block the pipeline.
    "score_sentiment": 3 * 60,
    "export_sentiment": 60,
    "scrape_stock": 15 * 60,
    "lstm_predict": 4 * 60 * 60,
    "xgboost_predict": 90 * 60,
    "export_predictions": 10 * 60,
    "export_backtest_history": 4 * 60 * 60,
}
PRICE_PREDICTION_SKIP_DAYS = {5, 6}  # Saturday and Sunday


def configure_logging() -> logging.Logger:
    logger = logging.getLogger("arthaved.pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")

    file_handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def pipeline_python() -> Path:
    """Prefer the project's venv even if the runner was launched directly."""
    candidate = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"
    return candidate if candidate.exists() else Path(sys.executable)


def run_step(logger: logging.Logger, label: str, args: list[str]) -> tuple[int, str]:
    command = [str(pipeline_python()), *args]
    timeout_seconds = STEP_TIMEOUTS[label]
    logger.info("STEP START: %s", label)
    logger.info("COMMAND: %s", subprocess.list2cmdline(command))
    logger.info("TIMEOUT: %s seconds", timeout_seconds)

    process = subprocess.Popen(
        command,
        cwd=SCRIPT_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        output, _ = process.communicate(timeout=timeout_seconds)
        return_code = process.returncode
    except subprocess.TimeoutExpired:
        logger.error("STEP TIMEOUT: %s exceeded %s seconds; terminating it.", label, timeout_seconds)
        process.terminate()
        try:
            output, _ = process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            logger.error("STEP KILL: %s did not stop after termination.", label)
            process.kill()
            output, _ = process.communicate()
        return_code = 124

    for line in output.splitlines():
        logger.info("[%s] %s", label, line)

    logger.info("STEP %s: %s (exit code %s)", "SUCCESS" if return_code == 0 else "FAILED", label, return_code)
    return return_code, output


def should_include_today(now_npt: datetime) -> bool:
    """Permit a completed row only on a Sunday-Thursday price-pipeline day."""
    return now_npt.weekday() not in PRICE_PREDICTION_SKIP_DAYS and now_npt.time() >= INCLUDE_TODAY_AFTER


def parse_added_rows(output: str) -> int:
    match = re.search(r"^TOTAL_NEW_ROWS:\s*(\d+)\s*$", output, flags=re.MULTILINE)
    if not match:
        raise ValueError("scrape_stock.py did not emit TOTAL_NEW_ROWS")
    return int(match.group(1))


def parse_response_dates(output: str) -> dict[str, date | None]:
    match = re.search(r"^LATEST_RESPONSE_DATES:\s*(\{.*\})\s*$", output, flags=re.MULTILINE)
    if not match:
        raise ValueError("scrape_stock.py did not emit LATEST_RESPONSE_DATES")
    raw_dates = json.loads(match.group(1))
    return {symbol: date.fromisoformat(value) if value else None for symbol, value in raw_dates.items()}


def scheduled_days_behind(latest_date: date, current_date: date) -> int:
    """Count Sunday-Thursday price-pipeline days after ``latest_date``."""
    missed_days = 0
    candidate = latest_date + timedelta(days=1)
    while candidate <= current_date:
        if candidate.weekday() not in PRICE_PREDICTION_SKIP_DAYS:
            missed_days += 1
        candidate += timedelta(days=1)
    return missed_days


def find_stale_symbols(response_dates: dict[str, date | None], current_date: date) -> list[str]:
    stale = []
    for symbol, latest_date in response_dates.items():
        if latest_date is None:
            stale.append(f"{symbol} (no valid response date)")
        elif scheduled_days_behind(latest_date, current_date) > MAX_STALE_SCHEDULED_DAYS:
            stale.append(f"{symbol} (latest {latest_date.isoformat()})")
    return stale


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ArthaVed's scheduled update pipeline.")
    parser.add_argument("--force", action="store_true", help="Retrain even when no CSV rows were added.")
    parser.add_argument("--dry-run", action="store_true", help="Validate scraping only; do not write data or run models.")
    args = parser.parse_args()

    logger = configure_logging()
    now_npt = datetime.now(NPT)
    logger.info("PIPELINE START: %s", now_npt.isoformat(timespec="seconds"))
    logger.info("Project: %s", PROJECT_DIR)

    for label, script in (
        ("collect_sentiment", "sentiment/collector.py"),
        ("score_sentiment", "sentiment/scorer.py"),
        ("export_sentiment", "sentiment/export_sentiment.py"),
    ):
        return_code, _ = run_step(logger, label, [script])
        if return_code:
            logger.error("PIPELINE RESULT: FAILED (%s exit code %s)", label, return_code)
            return return_code

    if now_npt.weekday() in PRICE_PREDICTION_SKIP_DAYS:
        logger.info("PIPELINE RESULT: SUCCESS (Saturday/Sunday: sentiment updated; price prediction skipped)")
        return 0

    scrape_args = ["scrape_stock.py"]
    if args.dry_run:
        scrape_args.append("--dry-run")
    include_today = should_include_today(now_npt)
    if include_today:
        scrape_args.append("--include-today")
        logger.info("Including today's row: after 15:15 NPT on a scheduled weekday.")
    else:
        logger.info("Excluding today's row: market may still be open or it is not a scheduled weekday.")

    scrape_code, scrape_output = run_step(logger, "scrape_stock", scrape_args)
    if scrape_code:
        logger.error("PIPELINE RESULT: FAILED (scrape_stock exit code %s)", scrape_code)
        return scrape_code

    try:
        new_rows = parse_added_rows(scrape_output)
        response_dates = parse_response_dates(scrape_output)
    except ValueError as error:
        logger.error("PIPELINE RESULT: FAILED (%s)", error)
        return 2
    logger.info("SCRAPE SUMMARY: %s new row(s)", new_rows)

    if include_today:
        stale_symbols = find_stale_symbols(response_dates, now_npt.date())
        if stale_symbols:
            logger.error(
                "PIPELINE RESULT: FAILED (stale NEPSE response: %s)",
                ", ".join(stale_symbols),
            )
            return 3

    if args.dry_run:
        logger.info("PIPELINE RESULT: DRY RUN SUCCESS")
        return 0
    if new_rows == 0 and not args.force:
        logger.info("PIPELINE RESULT: SUCCESS (no new rows; retraining skipped)")
        return 0

    for label, script in (
        ("lstm_predict", "lstm_predict.py"),
        ("xgboost_predict", "xgboost_predict.py"),
        ("export_predictions", "export_predictions.py"),
        ("export_backtest_history", "export_backtest_history.py"),
    ):
        return_code, _ = run_step(logger, label, [script])
        if return_code:
            logger.error("PIPELINE RESULT: FAILED (%s exit code %s)", label, return_code)
            return return_code

    logger.info("PIPELINE RESULT: SUCCESS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
