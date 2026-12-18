#!/usr/bin/env python3
"""Update the project's NEPSE OHLCV CSV files from NEPSE data endpoints.

The old version drove a browser against a third-party website. This version
uses ``nepse-scraper``, validates rows, and merges valid completed trading-day
data into the existing CSV files.

Run from the scripts folder:
    python scrape_stock.py --symbol NABIL --dry-run
    python scrape_stock.py --symbol NABIL
    python scrape_stock.py
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

try:
    from nepse_scraper import NepseScraper
except ImportError as error:
    raise SystemExit(
        "Missing dependency 'nepse-scraper'. Activate .venv and run: "
        "pip install nepse-scraper"
    ) from error


DATA_DIR = Path(__file__).resolve().parent / "data"
SYMBOLS = [
    "NEPSE", "NABIL", "NICA", "SBI", "EBL", "KBL", "ADBL", "CHCL",
    "UPPER", "NHPC", "API", "SHPC", "GUFL", "GFCL", "NLIC", "SICL",
    "HEI", "OHL", "SHL",
]
NPT = ZoneInfo("Asia/Kathmandu")
INCLUDE_TODAY_AFTER = time(15, 15)


def unix_timestamp(business_date: str) -> int:
    """Store business dates as midnight UTC, matching the existing CSV files."""
    return int(pd.Timestamp(business_date, tz="UTC").timestamp())


def last_saved_date(path: Path) -> date | None:
    if not path.exists():
        return None
    existing = pd.read_csv(path, usecols=["date"])
    if existing.empty:
        return None
    return datetime.fromtimestamp(int(existing["date"].max()), tz=timezone.utc).date()


def validate_ohlcv(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Reject incomplete or physically impossible OHLCV records."""
    required = ["date", "open", "high", "low", "close", "volume"]
    frame = frame[required].copy()
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    finite = np.isfinite(frame[required]).all(axis=1)
    valid_range = (
        (frame["low"] <= frame[["open", "close"]].min(axis=1))
        & (frame["high"] >= frame[["open", "close"]].max(axis=1))
        & (frame["high"] >= frame["low"])
        & (frame["volume"] >= 0)
    )
    valid = finite & valid_range
    rejected = int((~valid).sum())
    if rejected:
        print(f"  {symbol}: skipped {rejected} invalid OHLCV row(s)")
    return frame.loc[valid].copy()


def company_rows(payload: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for item in payload.get("content", []):
        if item.get("businessDate"):
            rows.append({
                "date": unix_timestamp(item["businessDate"]),
                "open": item.get("openPrice"),
                "high": item.get("highPrice"),
                "low": item.get("lowPrice"),
                "close": item.get("closePrice"),
                "volume": item.get("totalTradedQuantity"),
            })
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])


def index_rows(payload: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for item in payload.get("content", []):
        if item.get("businessDate"):
            rows.append({
                "date": unix_timestamp(item["businessDate"]),
                "open": item.get("openIndex"),
                "high": item.get("highIndex"),
                "low": item.get("lowIndex"),
                "close": item.get("closingIndex"),
                "volume": item.get("turnoverVolume", 0),
            })
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])


def live_company_rows(client: NepseScraper) -> dict[str, pd.DataFrame]:
    """Return completed OHLCV rows from NEPSE's current-price endpoint."""
    rows_by_symbol: dict[str, pd.DataFrame] = {}
    for item in client.get_today_price():
        symbol = item.get("symbol")
        business_date = item.get("businessDate")
        if symbol not in SYMBOLS or symbol == "NEPSE" or not business_date:
            continue
        frame = pd.DataFrame([{
            "date": unix_timestamp(business_date),
            "open": item.get("openPrice"),
            "high": item.get("highPrice"),
            "low": item.get("lowPrice"),
            "close": item.get("closePrice"),
            "volume": item.get("totalTradedQuantity"),
        }])
        frame = validate_ohlcv(frame, symbol)
        if not frame.empty:
            rows_by_symbol[symbol] = frame
    return rows_by_symbol


def fetch_rows(
    client: NepseScraper,
    symbol: str,
    include_today: bool,
    live_rows: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Fetch the rolling history exposed by NEPSE and normalise it."""
    today = datetime.now(NPT).date()
    if symbol == "NEPSE":
        # The package method uses NEPSE's default page size of 20. Request a
        # larger page explicitly so the full recent index history is retained.
        response = client.session.get(
            "/api/nots/index/history/58",
            params={"startDate": "2025-01-01", "endDate": today.isoformat(), "page": 0, "size": 500},
        )
        payload = response.json()
        frame = index_rows(payload)
    else:
        try:
            payload = client.get_ticker_price_history(symbol, "2025-01-01", today.isoformat(), size=500)
            frame = company_rows(payload)
        except Exception:
            fallback = live_rows.get(symbol)
            if fallback is None:
                raise
            print(f"  [WARN] {symbol}: historical response unavailable; using the completed current-price row")
            frame = fallback.copy()

    if frame.empty:
        return frame

    frame["business_date"] = pd.to_datetime(frame["date"], unit="s", utc=True).dt.date
    # During market hours NEPSE can return an incomplete row for today. Do not
    # train on it unless the caller explicitly opts in after verifying it.
    if not include_today:
        frame = frame[frame["business_date"] < today]
        return frame.drop(columns="business_date")

    live_row = live_rows.get(symbol)
    if live_row is not None and not live_row.empty:
        historical_latest = frame["date"].max() if not frame.empty else None
        live_date = live_row["date"].iloc[0]
        if historical_latest is None or live_date > historical_latest:
            frame = pd.concat([frame.drop(columns="business_date"), live_row], ignore_index=True)
            return frame.drop_duplicates(subset=["date"], keep="last")
    return frame.drop(columns="business_date")


def merge_rows(path: Path, fetched: pd.DataFrame, symbol: str, dry_run: bool) -> tuple[int, date | None]:
    fetched = validate_ohlcv(fetched, symbol)
    if fetched.empty:
        return 0, last_saved_date(path)

    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=fetched.columns)
    existing_last = last_saved_date(path)
    # Use date membership rather than only "after the last date". This also
    # fills a gap if an earlier run only obtained the most recent page.
    existing_dates = set(existing["date"].dropna().astype("int64")) if not existing.empty else set()
    new_rows = fetched[~fetched["date"].astype("int64").isin(existing_dates)]

    newest = pd.to_datetime(fetched["date"].max(), unit="s", utc=True).date()
    if dry_run:
        return len(new_rows), newest
    if new_rows.empty:
        return 0, existing_last

    combined = pd.concat([existing, new_rows], ignore_index=True)
    combined = combined.drop_duplicates(subset=["date"], keep="last").sort_values("date")
    combined.to_csv(path, index=False)
    return len(new_rows), newest


def update_symbol(
    client: NepseScraper,
    symbol: str,
    dry_run: bool,
    include_today: bool,
    live_rows: dict[str, pd.DataFrame],
) -> tuple[bool, int, date | None]:
    path = DATA_DIR / f"{symbol}.csv"
    old_date = last_saved_date(path)
    print(f"\n{symbol}: existing data through {old_date or 'none'}")
    try:
        fetched = fetch_rows(client, symbol, include_today, live_rows)
        added, newest = merge_rows(path, fetched, symbol, dry_run)
    except Exception as error:
        print(f"[ERROR] {symbol}: {type(error).__name__}: {error}")
        return False, 0, None

    action = "would add" if dry_run else "added"
    print(f"  {symbol}: {action} {added} row(s); NEPSE response reaches {newest or 'no valid date'}")
    return True, added, newest


def main() -> int:
    parser = argparse.ArgumentParser(description="sUpdate ArthaVed CSV data from NEPSE.")
    parser.add_argument("--symbol", choices=SYMBOLS, help="Update one symbol first (recommended).")
    parser.add_argument("--dry-run", action="store_true", help="Fetch and validate without modifying CSV files.")
    parser.add_argument(
        "--include-today",
        action="store_true",
        help="Include today's row; use only after the market has closed and data is final.",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    # NEPSE currently has a certificate-chain issue. The library documents this
    # setting; requests carry no credentials and are read-only.
    warnings.filterwarnings("ignore", message=".*Unverified HTTPS request.*")
    client = NepseScraper(verify_ssl=False)
    selected = [args.symbol] if args.symbol else SYMBOLS
    now_npt = datetime.now(NPT)
    include_today = args.include_today or (
        now_npt.weekday() < 5 and now_npt.time() >= INCLUDE_TODAY_AFTER
    )
    live_rows: dict[str, pd.DataFrame] = {}
    if include_today:
        try:
            live_rows = live_company_rows(client)
            print(f"Completed current-price rows available: {len(live_rows)}")
        except Exception as error:
            print(f"[WARN] Current-price endpoint unavailable: {type(error).__name__}: {error}")

    print("ArthaVed NEPSE data update")
    print(f"Mode: {'dry run' if args.dry_run else 'write CSV files'}")
    print("Today's data is included only after 15:15 NPT or with --include-today.")
    results = {
        symbol: update_symbol(client, symbol, args.dry_run, include_today, live_rows)
        for symbol in selected
    }
    succeeded = sum(success for success, _, _ in results.values())
    total_new_rows = sum(added for _, added, _ in results.values())
    response_dates = {
        symbol: newest.isoformat() if newest else None
        for symbol, (_, _, newest) in results.items()
    }
    # Stable machine-readable summary used by run_pipeline.py.
    print(f"\nTOTAL_NEW_ROWS: {total_new_rows}")
    print(f"LATEST_RESPONSE_DATES: {json.dumps(response_dates, sort_keys=True)}")
    print(f"Completed: {succeeded}/{len(selected)} symbol(s) succeeded.")
    return 0 if succeeded == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
