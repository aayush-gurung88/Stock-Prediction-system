"""Compare price-only and sentiment-input LSTMs on the same NEPSE dates."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
from lstm_predict import WINDOW_SIZE, build_lstm_model
from sentiment.xgboost_features import HISTORICAL, market_sentiment_for_dates

DATA_DIR = SCRIPT_DIR / "data"
RESULTS = DATA_DIR / "research_lstm_sentiment_results.json"
PREDICTIONS = DATA_DIR / "research_lstm_sentiment_predictions.csv"
SEED = 42
PRICE_COLUMNS = ["open", "high", "low", "close"]


def prepare_data(prices, historical=HISTORICAL, window_size=WINDOW_SIZE):
    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"], unit="s", utc=True).dt.tz_localize(None)
    prices = prices.sort_values("date").reset_index(drop=True)
    if prices["date"].duplicated().any():
        raise ValueError("Duplicate market-data dates")
    sentiment = pd.read_csv(historical)
    sentiment = sentiment[sentiment["symbol"] == "NEPSE"]
    if sentiment.empty:
        raise ValueError("Historical market sentiment is unavailable")
    first_day = pd.to_datetime(sentiment["date"]).min()
    last_day = pd.to_datetime(sentiment["date"]).max()

    previous_close = prices["close"].shift(1)
    returns = prices[PRICE_COLUMNS].div(previous_close, axis=0).sub(1).replace([np.inf, -np.inf], np.nan)
    market = market_sentiment_for_dates(prices["date"], historical=historical)
    candidate_indices = [i for i in range(window_size + 1, len(prices))
                         if first_day <= prices["date"].iloc[i] <= last_day
                         and not returns.iloc[i-window_size:i+1].isna().any().any()
                         and prices["close"].iloc[i-1] > 0]
    if len(candidate_indices) < 60:
        raise ValueError("Not enough matching examples for chronological training and testing")
    split = int(len(candidate_indices) * 0.8)
    train_indices, test_indices = candidate_indices[:split], candidate_indices[split:]
    if prices["date"].iloc[train_indices[-1]] > prices["date"].iloc[test_indices[0] - 1]:
        raise ValueError("Training targets overlap the test forecast period")

    # Fit all transforms using only rows available in the training period.
    training_rows = np.unique(np.concatenate([np.arange(i-window_size, i+1) for i in train_indices]))
    scaler = MinMaxScaler().fit(returns.iloc[training_rows])
    scaled_returns = scaler.transform(returns.fillna(0))
    inputs = []
    extra = []
    outputs = []
    for index in candidate_indices:
        inputs.append(scaled_returns[index-window_size:index])
        extra.append(market.iloc[index-window_size:index].to_numpy(dtype=float))
        outputs.append(scaled_returns[index])
    return prices, market, scaler, np.asarray(inputs), np.asarray(extra), np.asarray(outputs), candidate_indices, split


def metrics(actual, predicted, previous):
    errors = predicted - actual
    return {
        "mae_points": round(float(np.mean(np.abs(errors))), 4),
        "rmse_points": round(float(np.sqrt(np.mean(errors ** 2))), 4),
        "directional_accuracy_pct": round(float(np.mean(np.sign(predicted - previous) == np.sign(actual - previous)) * 100), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError("Epochs must be positive")
    prices = pd.read_csv(DATA_DIR / "NEPSE.csv")
    prices, sentiment, scaler, x_price, x_news, y, indices, split = prepare_data(prices)
    print(f"[INFO] Training examples: {split}; test examples: {len(indices) - split}; epochs: {args.epochs}", flush=True)
    actual = prices["close"].iloc[indices[split:]].to_numpy(dtype=float)
    base = prices["close"].iloc[np.array(indices[split:]) - 1].to_numpy(dtype=float)
    forecasts = {}
    results = {}
    for name, x in (("price_only", x_price), ("price_and_sentiment", np.concatenate((x_price, x_news), axis=2))):
        tf.keras.backend.clear_session()
        random.seed(SEED)
        np.random.seed(SEED)
        tf.keras.utils.set_random_seed(SEED)
        model = build_lstm_model((window_size := x.shape[1], x.shape[2]))
        print(f"[INFO] Training {name} LSTM with {x.shape[2]} input features", flush=True)
        model.fit(x[:split], y[:split], epochs=args.epochs, batch_size=32, shuffle=False, verbose=0)
        pred_scaled = model.predict(x[split:], verbose=0)
        predicted_returns = scaler.inverse_transform(pred_scaled)[:, 3]
        forecast = base * (1 + predicted_returns)
        if not np.isfinite(forecast).all():
            raise ValueError(f"{name} produced non-finite forecasts")
        forecasts[name] = forecast
        results[name] = metrics(actual, forecast, base)
        print(f"[OK] {name}: {results[name]}", flush=True)
    results["previous_close"] = metrics(actual, base, base)
    test_indices = np.asarray(indices[split:])
    frame = pd.DataFrame({
        "input_date": prices["date"].iloc[test_indices - 1].dt.strftime("%Y-%m-%d").to_numpy(),
        "target_date": prices["date"].iloc[test_indices].dt.strftime("%Y-%m-%d").to_numpy(),
        "previous_close": base, "actual_close": actual,
        "market_sentiment": sentiment["market_sentiment"].iloc[test_indices - 1].to_numpy(),
        "sentiment_available": sentiment["sentiment_available"].iloc[test_indices - 1].to_numpy(),
        "price_only_close": forecasts["price_only"],
        "price_and_sentiment_close": forecasts["price_and_sentiment"],
    })
    frame.loc[frame["sentiment_available"] == 0, "market_sentiment"] = np.nan
    report = {
        "symbol": "NEPSE", "target": "next trading day close in index points",
        "training_samples": split, "test_samples": len(frame), "epochs": args.epochs,
        "window_size": window_size, "seed": SEED,
        "training_target_dates": [prices["date"].iloc[indices[0]].date().isoformat(), prices["date"].iloc[indices[split - 1]].date().isoformat()],
        "test_target_dates": [frame["target_date"].iloc[0], frame["target_date"].iloc[-1]],
        "test_latest_input_sentiment_available": int(frame["sentiment_available"].sum()),
        "models": results,
        "limitations": "One chronological split and one seed; market-wide sentiment only; historical dates lack times and are delayed to the next calendar day. Nepali sentiment quality is unvalidated. These experimental models are not deployed.",
    }
    frame.to_csv(PREDICTIONS, index=False)
    RESULTS.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
