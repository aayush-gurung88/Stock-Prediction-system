# ArthaVed

ArthaVed is a NEPSE price-forecasting project. It updates market data with
`nepse-scraper`, trains LSTM and XGBoost models, exports an ensemble forecast,
and presents the results in a light-mode web dashboard.

## Active universe

The dashboard tracks 20 current symbols:

`NEPSE`, `NABIL`, `NICA`, `SBI`, `EBL`, `KBL`, `ADBL`, `CHCL`, `UPPER`,
`NHPC`, `API`, `SHPC`, `GUFL`, `GFCL`, `NLIC`, `SICL`, `HEI`, `OHL`, and `SHL`.

Historical delisted-company data is archived and is no longer part of the
active universe.

## Setup

Use Python 3.11 or later and create a virtual environment at the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## Daily pipeline

The supported runner is `update_arthaved.bat`, which uses the project virtual
environment and starts `scripts/run_pipeline.py`.

```powershell
.\update_arthaved.bat
.\update_arthaved.bat --force
```

The runner performs these steps in order:

1. `scrape_stock.py`
2. `lstm_predict.py`
3. `xgboost_predict.py`
4. `export_predictions.py`
5. `export_backtest_history.py`

It includes the current trading day only after 15:15 Nepal Time on a weekday.
If no rows are added, it skips model retraining unless `--force` is supplied.
Each step has a timeout and is written to `scripts/auto_update.log`.

## Windows scheduling

Register the daily task once from PowerShell:

```powershell
.\scripts\setup_daily_task.ps1
```

This creates **ArthaVed Daily Update** every day at 20:00 local
time. The task is configured to run as soon as possible after a missed start.
Use a computer configured for Nepal Time (UTC+05:45).

The sentiment update runs every day. Price-model retraining and forecast
exports are skipped on Friday and Saturday.

To change the run time:

```powershell
.\scripts\setup_daily_task.ps1 -RunAt "09:30"
```

To pause the schedule, disable **ArthaVed Daily Update** in Windows Task
Scheduler. Re-run the setup command to enable or update it.

## Dashboard

Serve the `web` directory rather than opening `index.html` directly, so the
browser can load the JSON exports.

```powershell
cd web
..\.venv\Scripts\python.exe -m http.server 8000
```

Open `http://localhost:8000`. The dashboard supports stock search, model
switching, 7/30/60-day chart ranges, watchlist selection, manual refresh, and
an optional dark theme.

## Project layout

```text
scripts/
  scrape_stock.py              Fetch and validate NEPSE data
  run_pipeline.py              Scheduled pipeline runner
  setup_daily_task.ps1         Task Scheduler registration
  lstm_predict.py              LSTM forecasts
  xgboost_predict.py           XGBoost forecasts
  export_predictions.py        Dashboard forecast and history exports
  export_backtest_history.py   Dashboard backtest export
  backtest_comparison.py       Optional offline model comparison
  status_check.py              Data, export, log, and scheduler diagnostics
web/
  index.html, styles.css, app.js
  data/                         Generated dashboard JSON
archive/delisted_hgi/           Historical delisted-company data
```

## Checks

Run the status report after a pipeline update:

```powershell
.\.venv\Scripts\python.exe scripts\status_check.py
```

`backtest_comparison.py` is optional research tooling that generates
`scripts/predictions/model_accuracy.json` for model metrics. It is not part of
the daily scheduled run.
