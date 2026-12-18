#!/usr/bin/env python3
"""Report the health of ArthaVed's data, exports, and daily scheduler."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
PREDICTIONS_DIR = SCRIPT_DIR / "predictions"
WEB_DATA_DIR = SCRIPT_DIR.parent / "web" / "data"
AUTO_UPDATE_LOG = SCRIPT_DIR / "auto_update.log"
STOCKS = (
    "NEPSE", "NABIL", "NICA", "SBI", "EBL", "KBL", "ADBL", "CHCL",
    "UPPER", "NHPC", "API", "SHPC", "GUFL", "GFCL", "NLIC", "SICL",
    "HEI", "OHL", "SHL",
)


def tag(ok: bool) -> str:
    return "[OK]" if ok else "[WARN]"


def heading(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def check_stock_data() -> bool:
    heading("STOCK DATA")
    healthy = True
    today = datetime.now().date()

    for symbol in STOCKS:
        path = DATA_DIR / f"{symbol}.csv"
        if not path.exists():
            print(f"[ERROR] {symbol}: missing {path.name}")
            healthy = False
            continue
        try:
            frame = pd.read_csv(path)
            if frame.empty or "date" not in frame or "close" not in frame:
                raise ValueError("missing price rows or required columns")
            latest = pd.to_datetime(frame["date"].iloc[-1], unit="s", utc=True).date()
            age = (today - latest).days
            current = age <= 7
            print(f"{tag(current)} {symbol}: {len(frame)} rows; latest {latest} ({age} days old)")
            healthy &= current
        except Exception as error:
            print(f"[ERROR] {symbol}: {error}")
            healthy = False
    return healthy


def check_prediction_files() -> bool:
    heading("MODEL OUTPUTS")
    healthy = True
    for model, name in (("LSTM", "lstm_predictions.csv"), ("XGBoost", "xgboost_predictions.csv")):
        path = PREDICTIONS_DIR / name
        if not path.exists():
            print(f"[ERROR] {model}: missing {name}")
            healthy = False
            continue
        try:
            frame = pd.read_csv(path)
            symbols = set(frame["symbol"].dropna()) if "symbol" in frame else set()
            active_count = len(symbols.intersection(STOCKS))
            archived_count = len(symbols.difference(STOCKS))
            current = not frame.empty and active_count == len(STOCKS)
            archived_note = f"; {archived_count} archived symbol(s) excluded" if archived_count else ""
            print(f"{tag(current)} {model}: {len(frame)} rows across {active_count} active symbols{archived_note}")
            healthy &= current
        except Exception as error:
            print(f"[ERROR] {model}: {error}")
            healthy = False
    return healthy


def check_web_exports() -> bool:
    heading("WEB EXPORTS")
    forecasts = WEB_DATA_DIR / "predictions.json"
    history = WEB_DATA_DIR / "history.json"
    backtest = WEB_DATA_DIR / "backtest_history.json"
    healthy = True

    for path in (forecasts, history, backtest):
        if not path.exists():
            print(f"[ERROR] Missing {path.name}")
            healthy = False
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            print(f"[OK] {path.name}: valid JSON")
            if path == forecasts:
                symbols = payload.get("symbols", [])
                models = payload.get("models", {})
                current = len(symbols) == len(STOCKS) and all(model in models for model in ("LSTM", "XGBoost", "Ensemble"))
                print(f"{tag(current)} predictions: {len(symbols)}/{len(STOCKS)} symbols; models: {', '.join(models)}")
                healthy &= current
        except (OSError, json.JSONDecodeError) as error:
            print(f"[ERROR] {path.name}: {error}")
            healthy = False
    return healthy


def check_scheduler() -> bool:
    heading("AUTO-UPDATE STATUS")
    query = (
        "$task = Get-ScheduledTask -TaskName 'ArthaVed Daily Update' -ErrorAction Stop; "
        "$info = Get-ScheduledTaskInfo -TaskName 'ArthaVed Daily Update'; "
        "$formatDate = { param($value) if ($value -and $value.Year -ge 2000) { "
        "$value.ToString('yyyy-MM-dd HH:mm:ss') } else { 'Never' } }; "
        "[pscustomobject]@{State=$task.State.ToString(); NextRun=& $formatDate $info.NextRunTime; "
        "LastRun=& $formatDate $info.LastRunTime; LastResult=$info.LastTaskResult} | ConvertTo-Json -Compress"
    )
    task_ok = False
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", query],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode == 0:
            task = json.loads(result.stdout)
            last_result = "not run yet" if task["LastResult"] == 267011 else task["LastResult"]
            print(
                f"[OK] Task: {task['State']}; next run: {task['NextRun']}; "
                f"last run: {task['LastRun']}; last result: {last_result}"
            )
            task_ok = True
        else:
            detail = (result.stderr or result.stdout).strip().splitlines()
            print(f"[WARN] Task Scheduler: {detail[-1] if detail else 'task is not registered'}")
    except FileNotFoundError:
        print("[WARN] Task Scheduler is unavailable on this system")

    if not AUTO_UPDATE_LOG.exists():
        print("[WARN] Pipeline log: no run recorded")
        return False
    lines = AUTO_UPDATE_LOG.read_text(encoding="utf-8", errors="replace").splitlines()
    final = next((line for line in reversed(lines) if "PIPELINE RESULT:" in line), None)
    if final:
        success = "SUCCESS" in final
        print(f"{tag(success)} Pipeline log: {final}")
        return task_ok and success
    print("[WARN] Pipeline log: no completed run recorded")
    return False


def main() -> int:
    print("ARTHAVED STATUS REPORT")
    results = (check_stock_data(), check_prediction_files(), check_web_exports(), check_scheduler())
    print(f"\n{'[OK]' if all(results) else '[WARN]'} Status check complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
