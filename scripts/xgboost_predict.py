import pandas as pd
import numpy as np
from xgboost import XGBRegressor
import os
import json
import atexit
import shutil
import tempfile
from datetime import timedelta
from sentiment.xgboost_features import market_sentiment_for_dates

# Window size for features
WINDOW_SIZE = 60
PREDICTION_FILE = os.path.join("predictions", "xgboost_predictions.csv")


def next_trading_day(last_date):
    """Return the next usual NEPSE trading day (Monday through Friday)."""
    candidate = pd.Timestamp(last_date).normalize() + timedelta(days=1)
    while candidate.weekday() >= 5:  # Saturday and Sunday
        candidate += timedelta(days=1)
    return candidate


def repair_ohlc(open_price, high_price, low_price, close_price):
    """Return a finite forecast with valid OHLC bounds.

    Preserve the model's open and close forecast, expanding only the high or
    low when needed to enforce Low <= Open/Close <= High.
    """
    values = np.asarray([open_price, high_price, low_price, close_price], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Model produced a non-finite OHLC forecast")

    open_price, high_price, low_price, close_price = values
    return (
        open_price,
        max(high_price, open_price, close_price),
        min(low_price, open_price, close_price),
        close_price,
    )


def evaluate_close_predictions(base_closes, actual_returns, predicted_returns):
    """Measure next-day close predictions on a chronological holdout."""
    base = np.asarray(base_closes, dtype=float)
    actual_returns = np.asarray(actual_returns, dtype=float)
    predicted_returns = np.asarray(predicted_returns, dtype=float)
    if (not len(base) or not (len(base) == len(actual_returns) == len(predicted_returns))
            or not np.isfinite(base).all() or not np.isfinite(actual_returns).all()
            or not np.isfinite(predicted_returns).all() or (base <= 0).any()):
        raise ValueError("Invalid close evaluation inputs")
    actual = base * (1 + actual_returns)
    predicted = base * (1 + predicted_returns)
    if (actual <= 0).any():
        raise ValueError("Actual close must be positive for evaluation")
    errors = np.abs(predicted - actual)
    return {
        "directional_accuracy_pct": float(np.mean(np.sign(predicted_returns) == np.sign(actual_returns)) * 100),
        "close_mae": float(np.mean(errors)),
        "within_one_pct": float(np.mean(errors / actual <= 0.01) * 100),
        "test_samples": len(base),
    }


def create_feature_rows(df, window_size=60, include_sentiment=False):
    """Create lagged return features without exposing Rupee price levels."""
    df = df.sort_values('date').reset_index(drop=True)
    previous_close = df['close'].shift(1)
    features_df = pd.DataFrame({
        'base_close': df['close'],
        'volume_log': np.log1p(df['volume'].clip(lower=0)),
    })
    for column in ('open', 'high', 'low', 'close'):
        features_df[f'{column}_return'] = (df[column] / previous_close) - 1.0
    for lag in range(1, window_size + 1):
        for column in ('open_return', 'high_return', 'low_return', 'close_return'):
            features_df[f'{column}_lag{lag}'] = features_df[column].shift(lag)
    if include_sentiment:
        sentiment = market_sentiment_for_dates(df['date'])
        features_df = pd.concat([features_df, sentiment], axis=1)
    return features_df.replace([np.inf, -np.inf], np.nan)

def create_features(df, window_size=60, include_sentiment=False):
    """
    Create lag features for XGBoost
    """
    df = df.sort_values('date').reset_index(drop=True)
    features_df = create_feature_rows(df, window_size, include_sentiment=include_sentiment)
    features_df['date'] = df['date']
    
    # Tomorrow's OHLC is expressed as a return from today's close.
    features_df['target_open'] = features_df['open_return'].shift(-1)
    features_df['target_high'] = features_df['high_return'].shift(-1)
    features_df['target_low'] = features_df['low_return'].shift(-1)
    features_df['target_close'] = features_df['close_return'].shift(-1)
    
    # Remove NaN rows
    features_df = features_df.dropna()
    
    return features_df

def train_and_predict_xgboost(symbol, epochs=100):
    """
    Train XGBoost and predict tomorrow's prices
    """
    print(f"\n{'='*60}")
    print(f"XGBoost Prediction for {symbol}")
    print(f"{'='*60}")
    
    # Load data
    csv_path = f"data/{symbol}.csv"
    if not os.path.exists(csv_path):
        print(f"Data file not found: {csv_path}")
        return None
    
    df = pd.read_csv(csv_path)
    df['date'] = pd.to_datetime(df['date'], unit='s')
    print(f"Loaded {len(df)} days of data")
    
    # Create features
    features_df = create_features(df, WINDOW_SIZE, include_sentiment=True)
    # Historical sentiment coverage begins in 2026. Do not train on years of
    # synthetic missing-news indicators before that dataset begins.
    features_df = features_df[features_df['date'] >= pd.Timestamp('2026-01-01')]
    print(f"Created features for {len(features_df)} samples")
    print(f"Samples with market news: {int(features_df['sentiment_available'].sum())}")
    
    # Separate features and targets
    target_cols = ['target_open', 'target_high', 'target_low', 'target_close']
    feature_cols = [
        col for col in features_df.columns
        if col not in target_cols and col not in {'date', 'base_close'}
    ]
    
    X = features_df[feature_cols].values
    y_open = features_df['target_open'].values
    y_high = features_df['target_high'].values
    y_low = features_df['target_low'].values
    y_close = features_df['target_close'].values
    
    # Preserve time order: train on earlier observations and evaluate on the
    # newest held-out period. A random split would leak future market regimes
    # into the training set and overstate test accuracy.
    split_index = int(len(X) * 0.8)
    if split_index == 0 or split_index == len(X):
        raise ValueError("Not enough feature rows to create chronological train/test sets")

    X_train, X_test = X[:split_index], X[split_index:]
    y_open_train, y_open_test = y_open[:split_index], y_open[split_index:]
    y_high_train, y_high_test = y_high[:split_index], y_high[split_index:]
    y_low_train, y_low_test = y_low[:split_index], y_low[split_index:]
    y_close_train, y_close_test = y_close[:split_index], y_close[split_index:]
    
    print(f"Training set: {len(X_train)} | Test set: {len(X_test)}")
    
    # Train separate models for each target
    print(f"\nTraining XGBoost models...")
    
    models = {}
    mae_scores = {}
    
    for target, y_train, y_test in [
        ('open', y_open_train, y_open_test),
        ('high', y_high_train, y_high_test),
        ('low', y_low_train, y_low_test),
        ('close', y_close_train, y_close_test)
    ]:
        model = XGBRegressor(
            n_estimators=epochs,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=0
        )
        model.fit(X_train, y_train, verbose=False)
        
        # Evaluate
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        train_mae = np.mean(np.abs(train_pred - y_train))
        test_mae = np.mean(np.abs(test_pred - y_test))
        if target == 'close':
            close_metrics = evaluate_close_predictions(
                features_df['base_close'].iloc[split_index:].values, y_test, test_pred
            )
            test_bases = features_df['base_close'].iloc[split_index:].to_numpy(dtype=float)
            evaluation_rows = [
                {'input_date': date.strftime('%Y-%m-%d'), 'base': float(base),
                 'actual': float(base * (1 + actual)), 'predicted': float(base * (1 + pred))}
                for date, base, actual, pred in zip(features_df['date'].iloc[split_index:], test_bases, y_test, test_pred)
            ]
        
        models[target] = model
        mae_scores[target] = test_mae
        print(f"  {target.upper():6} | Train return MAE: {train_mae:.5f} | Test return MAE: {test_mae:.5f}")
    
    # Predict the next trading day using the most recent completed day. The
    # training matrix omits that row because its next-day target is unknown.
    latest_feature_rows = create_feature_rows(df, WINDOW_SIZE, include_sentiment=True).dropna()
    last_features = latest_feature_rows[feature_cols].iloc[-1].values.reshape(1, -1)
    
    pred_open_return = models['open'].predict(last_features)[0]
    pred_high_return = models['high'].predict(last_features)[0]
    pred_low_return = models['low'].predict(last_features)[0]
    pred_close_return = models['close'].predict(last_features)[0]

    # Convert modelled returns back to Rupees for the unchanged output schema.
    today = df.iloc[-1]
    pred_open = today['close'] * (1.0 + pred_open_return)
    pred_high = today['close'] * (1.0 + pred_high_return)
    pred_low = today['close'] * (1.0 + pred_low_return)
    pred_close = today['close'] * (1.0 + pred_close_return)
    pred_open, pred_high, pred_low, pred_close = repair_ohlc(
        pred_open, pred_high, pred_low, pred_close
    )
    
    # Display predictions
    print(f"\n{'='*60}")
    print(f"TOMORROW'S XGBOOST PREDICTION for {symbol}")
    print(f"{'='*60}")
    print(f"Today's Close:      {today['close']:.2f}")
    print(f"\nPredicted Tomorrow:")
    print(f"  Open:             {pred_open:.2f}")
    print(f"  High:             {pred_high:.2f}")
    print(f"  Low:              {pred_low:.2f}")
    print(f"  Close:            {pred_close:.2f}")
    
    # Calculate expected change
    change = pred_close - today['close']
    change_pct = (change / today['close']) * 100
    print(f"\nExpected Change:    {change:+.2f} ({change_pct:+.2f}%)")
    
    if change > 0:
        print(f"Trend: BULLISH")
    elif change < 0:
        print(f"Trend: BEARISH")
    else:
        print(f"Trend: NEUTRAL")
    
    print(f"{'='*60}\n")
    
    # Save predictions
    forecast_date = next_trading_day(today['date'])
    sentiment_row = latest_feature_rows.iloc[-1]
    print(f"Market sentiment input: {sentiment_row['market_sentiment']:.4f}; "
          f"news available: {int(sentiment_row['sentiment_available'])}")
    save_xgboost_prediction(symbol, pred_open, pred_high, pred_low, pred_close, today['close'], forecast_date,
                            sentiment_row['market_sentiment'], int(sentiment_row['sentiment_available']),
                            today['date'], close_metrics,
                            features_df['date'].iloc[split_index], features_df['date'].iloc[-1], evaluation_rows)
    
    return {
        'symbol': symbol,
        'model': 'XGBoost',
        'predicted_open': pred_open,
        'predicted_high': pred_high,
        'predicted_low': pred_low,
        'predicted_close': pred_close,
        'today_close': today['close'],
        'change': change,
        'change_pct': change_pct,
        'mae_close': mae_scores['close']
    }

def save_xgboost_prediction(symbol, pred_open, pred_high, pred_low, pred_close, today_close, forecast_date,
                            market_sentiment=None, sentiment_available=None, sentiment_input_date=None,
                            evaluation=None, evaluation_start=None, evaluation_end=None, evaluation_rows=None):
    """
    Save XGBoost predictions to CSV
    """
    os.makedirs("predictions", exist_ok=True)
    pred_file = PREDICTION_FILE
    
    new_row = {
        "date": forecast_date.strftime("%Y-%m-%d"),
        "symbol": symbol,
        "today_close": today_close,
        "predicted_open": pred_open,
        "predicted_high": pred_high,
        "predicted_low": pred_low,
        "predicted_close": pred_close,
        "change": pred_close - today_close,
        "change_pct": ((pred_close - today_close) / today_close) * 100
    }
    new_row.update({
        "market_sentiment": market_sentiment,
        "sentiment_available": sentiment_available,
        "sentiment_input_date": sentiment_input_date.strftime("%Y-%m-%d") if sentiment_input_date is not None else "",
        "forecast_variant": "market_sentiment_input_v1",
    })
    if evaluation is not None:
        new_row.update({
            "evaluation_directional_accuracy_pct": evaluation["directional_accuracy_pct"],
            "evaluation_close_mae": evaluation["close_mae"],
            "evaluation_within_one_pct": evaluation["within_one_pct"],
            "evaluation_test_samples": evaluation["test_samples"],
            "evaluation_input_start": evaluation_start.strftime("%Y-%m-%d"),
            "evaluation_input_end": evaluation_end.strftime("%Y-%m-%d"),
            "evaluation_rows": json.dumps(evaluation_rows, separators=(',', ':'), allow_nan=False),
        })
    
    if os.path.exists(pred_file):
        preds_df = pd.read_csv(pred_file)
        # A rerun should refresh this forecast, not append a duplicate for the
        # same stock and target day.
        preds_df = preds_df[
            ~((preds_df["symbol"] == symbol) & (preds_df["date"] == new_row["date"]))
        ]
        preds_df = pd.concat([preds_df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        preds_df = pd.DataFrame([new_row])
    
    preds_df.to_csv(pred_file, index=False)
    print(f"Prediction saved to {pred_file}")

if __name__ == "__main__":
    os.makedirs("predictions", exist_ok=True)
    final_prediction_file = PREDICTION_FILE
    temporary_fd, PREDICTION_FILE = tempfile.mkstemp(prefix="xgboost_staged_", suffix=".csv", dir="predictions")
    os.close(temporary_fd)
    if os.path.exists(final_prediction_file):
        shutil.copyfile(final_prediction_file, PREDICTION_FILE)
    else:
        os.remove(PREDICTION_FILE)
    atexit.register(lambda: os.remove(PREDICTION_FILE) if os.path.exists(PREDICTION_FILE) else None)
    # Diverse stocks from different sectors
    symbols = [
        # Index
        "NEPSE",
        # Commercial Banks
        "NABIL", "NICA", "SBI", "EBL", "KBL", "ADBL",
        # Hydro Power
        "CHCL", "UPPER", "NHPC", "API", "SHPC",
        # Finance Companies
        "GUFL", "GFCL",
        # Insurance
        "NLIC", "SICL", "HEI",
        # Hotels
        "OHL", "SHL",
        # Manufacturing
    ]
    
    print(f"\n{'='*60}")
    print(f"XGBoost Predictions for {len(symbols)} stocks")
    print(f"{'='*60}\n")
    
    results = []
    failed_symbols = []
    for i, symbol in enumerate(symbols, 1):
        print(f"\n[{i}/{len(symbols)}] Processing {symbol}...")
        try:
            result = train_and_predict_xgboost(symbol, epochs=100)
            if result:
                results.append(result)
            else:
                failed_symbols.append(symbol)
        except Exception as e:
            print(f"Error predicting {symbol}: {e}")
            import traceback
            traceback.print_exc()
            failed_symbols.append(symbol)
    
    # Summary
    if results:
        print(f"\n{'='*60}")
        print(f"XGBOOST PREDICTION SUMMARY")
        print(f"{'='*60}")
        for r in results:
            print(f"{r['symbol']:8} | Close: {r['predicted_close']:8.2f} | Change: {r['change']:+7.2f} ({r['change_pct']:+6.2f}%)")
        print(f"{'='*60}\n")

    if failed_symbols:
        print(f"XGBoost prediction failed for: {', '.join(failed_symbols)}")
        raise SystemExit(1)
    os.replace(PREDICTION_FILE, final_prediction_file)
    print(f"Published {len(results)} XGBoost predictions to {final_prediction_file}")
