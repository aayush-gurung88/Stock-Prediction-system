"""Compare price-only and sentiment-input XGBoost on historical NEPSE closes."""

from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
from xgboost_predict import WINDOW_SIZE, create_feature_rows

DAILY = SCRIPT_DIR / "data" / "research_daily_sentiment_2026.csv"
PRICES = SCRIPT_DIR / "data" / "NEPSE.csv"
RESULTS = SCRIPT_DIR / "data" / "research_xgboost_sentiment_results.json"
PREDICTIONS = SCRIPT_DIR / "data" / "research_xgboost_sentiment_predictions.csv"


def prepare(daily_path=DAILY):
    prices = pd.read_csv(PRICES)
    prices["date"] = pd.to_datetime(prices["date"], unit="s", utc=True).dt.tz_localize(None)
    prices = prices.sort_values("date").reset_index(drop=True)
    features = create_feature_rows(prices, WINDOW_SIZE)
    features["date"] = prices["date"]
    features["target_date"] = prices["date"].shift(-1)
    features["actual_close"] = prices["close"].shift(-1)
    features["target_return"] = features["actual_close"] / features["base_close"] - 1

    daily = pd.read_csv(daily_path)
    daily = daily[daily["symbol"] == "NEPSE"].copy()
    daily["date"] = pd.to_datetime(daily["date"])
    if daily["date"].duplicated().any():
        raise ValueError("Duplicate NEPSE sentiment dates")
    if not (daily["window_end_exclusive"] == daily["date"].dt.strftime("%Y-%m-%d")).all():
        raise ValueError("News window does not end before the prediction input date")
    end = daily["date"].max()
    result = features.merge(daily[["date", "sentiment_score", "news_available"]], on="date", how="inner", validate="one_to_one")
    base_columns = [c for c in features.columns if c.endswith("_return") and c != "target_return" or "_lag" in c or c == "volume_log"]
    result = result.dropna(subset=base_columns + ["target_return", "actual_close", "target_date"])
    result = result[result["target_date"] <= end].sort_values("date").reset_index(drop=True)
    if not result["news_available"].isin([0, 1]).all():
        raise ValueError("Invalid sentiment availability flag")
    if result.loc[result["news_available"] == 1, "sentiment_score"].isna().any():
        raise ValueError("Available sentiment is missing its score")
    result["sentiment_score"] = result["sentiment_score"].fillna(0.0)
    return result, base_columns


def metrics(actual, prediction):
    errors = np.asarray(prediction) - np.asarray(actual)
    return {"mae_points": round(float(np.mean(np.abs(errors))), 4),
            "rmse_points": round(float(np.sqrt(np.mean(errors ** 2))), 4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--routine-neutral", action="store_true", help="Use the experimental news scores and separate output files.")
    args = parser.parse_args()
    daily = DAILY.with_name("research_daily_sentiment_2026_routine_neutral.csv") if args.routine_neutral else DAILY
    results = RESULTS.with_name("research_xgboost_routine_neutral_results.json") if args.routine_neutral else RESULTS
    predictions_path = PREDICTIONS.with_name("research_xgboost_routine_neutral_predictions.csv") if args.routine_neutral else PREDICTIONS
    data, columns = prepare(daily)
    split = int(len(data) * 0.8)
    if split < 30 or len(data) - split < 10:
        raise ValueError("Not enough dated observations for a chronological comparison")
    train, test = data.iloc[:split], data.iloc[split:]
    if train["target_date"].max() > test["date"].min():
        raise ValueError("Training outcomes extend past the first test forecast date")
    models = {}
    predictions = {}
    for name, inputs in (("price_only", columns), ("price_and_sentiment", columns + ["sentiment_score", "news_available"])):
        model = XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                             subsample=0.8, colsample_bytree=0.8, random_state=42,
                             n_jobs=2)
        model.fit(train[inputs], train["target_return"])
        predicted_returns = model.predict(test[inputs])
        predictions[name] = test["base_close"].to_numpy() * (1 + predicted_returns)
        models[name] = metrics(test["actual_close"], predictions[name])

    models["previous_close"] = metrics(test["actual_close"], test["base_close"])
    export = test[["date", "target_date", "base_close", "actual_close", "sentiment_score", "news_available"]].copy()
    export.loc[export["news_available"] == 0, "sentiment_score"] = np.nan
    export["price_only_close"] = predictions["price_only"]
    export["price_and_sentiment_close"] = predictions["price_and_sentiment"]
    report = {
        "symbol": "NEPSE", "target": "next trading day close in index points",
        "train_samples": len(train), "test_samples": len(test),
        "train_input_dates": [train["date"].min().date().isoformat(), train["date"].max().date().isoformat()],
        "test_input_dates": [test["date"].min().date().isoformat(), test["date"].max().date().isoformat()],
        "test_target_dates": [test["target_date"].min().date().isoformat(), test["target_date"].max().date().isoformat()],
        "train_news_available": int(train["news_available"].sum()),
        "test_news_available": int(test["news_available"].sum()),
        "sentiment_dataset": daily.name,
        "models": models,
        "limitations": "Single chronological split, historical date-only headlines delayed to next calendar day, market sentiment only; Nepali scoring and historical dataset quality are unvalidated. Missing sentiment is represented by zero plus a separate availability flag. Models have not been deployed.",
    }
    export.to_csv(predictions_path, index=False)
    results.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Wrote {predictions_path}")


if __name__ == "__main__":
    main()
