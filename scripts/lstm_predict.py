import argparse
import atexit
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import os
import shutil
import tempfile
import tensorflow as tf
from datetime import timedelta
from sentiment.xgboost_features import HISTORICAL, market_sentiment_for_dates

# LSTM window size (number of days to look back)
WINDOW_SIZE = 60

ACTIVE_SYMBOLS = [
    "NEPSE",
    "NABIL", "NICA", "SBI", "EBL", "KBL", "ADBL",
    "CHCL", "UPPER", "NHPC", "API", "SHPC",
    "GUFL", "GFCL",
    "NLIC", "SICL", "HEI",
    "OHL", "SHL",
]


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
    return np.array([
        open_price,
        max(high_price, open_price, close_price),
        min(low_price, open_price, close_price),
        close_price,
    ])


def prepare_data(df, window_size=60):
    """Build chronological return and as-of market sentiment sequences."""
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'], unit='s', utc=True).dt.tz_localize(None)
    df = df.sort_values('date').reset_index(drop=True)
    if df['date'].duplicated().any():
        raise ValueError('Duplicate market-data dates')
    history = pd.read_csv(HISTORICAL)
    history = history[history['symbol'] == 'NEPSE']
    if history.empty:
        raise ValueError('Historical market sentiment is unavailable')
    first_day = pd.to_datetime(history['date']).min()
    market = market_sentiment_for_dates(df['date'])
    returns = df[['open', 'high', 'low', 'close']].div(df['close'].shift(1), axis=0).sub(1)
    returns = returns.replace([np.inf, -np.inf], np.nan)
    indices = [i for i in range(window_size + 1, len(df))
               if df['date'].iloc[i] >= first_day
               and not returns.iloc[i-window_size:i+1].isna().any().any()
               and df['close'].iloc[i-1] > 0]
    if len(indices) < 60:
        raise ValueError('Not enough matching examples for chronological training and testing')
    split = int(len(indices) * 0.8)
    training_rows = np.unique(np.concatenate([np.arange(i-window_size, i+1) for i in indices[:split]]))
    scaler = MinMaxScaler().fit(returns.iloc[training_rows])
    scaled = scaler.transform(returns.fillna(0))
    features = np.column_stack((scaled, market.to_numpy(dtype=float)))
    X = np.asarray([features[i-window_size:i] for i in indices])
    y = np.asarray([scaled[i] for i in indices])
    if returns.iloc[-window_size:].isna().any().any() or df['close'].iloc[-1] <= 0:
        raise ValueError('Latest forecast window contains invalid prices')
    return df, market, X, y, scaler, features, split, np.asarray(indices)

def build_lstm_model(input_shape):
    """
    Build LSTM model with 4 outputs (open, high, low, close)
    """
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(4)  # Output: open, high, low, close
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

def train_and_predict(symbol, epochs=50, batch_size=32, pred_file='predictions/lstm_predictions.csv'):
    """
    Train LSTM and predict tomorrow's prices
    """
    print(f"\n{'='*60}")
    print(f"Predicting for {symbol}")
    print(f"{'='*60}")
    
    # Load data
    csv_path = f"data/{symbol}.csv"
    if not os.path.exists(csv_path):
        print(f"Data file not found: {csv_path}")
        return None
    
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} days of data")
    
    # Prepare return targets. Each target represents tomorrow's movement
    # relative to the latest completed close, not an absolute price level.
    df, market, X, y, scaler, features, train_size, indices = prepare_data(df, WINDOW_SIZE)
    print(f"Prepared {len(X)} training sequences")
    
    # Split into train and test
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Build and train model
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    model = build_lstm_model((X.shape[1], X.shape[2]))
    print(f"\nTraining LSTM model...")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        verbose=1
    )
    
    # Evaluate
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss: {test_loss:.6f}")
    test_returns = scaler.inverse_transform(y_test)
    test_pred_returns = scaler.inverse_transform(model.predict(X_test, verbose=0))
    test_indices = indices[train_size:]
    test_bases = df['close'].iloc[test_indices - 1].to_numpy(dtype=float)
    actual_close = df['close'].iloc[test_indices].to_numpy(dtype=float)
    predicted_close = test_bases * (1 + test_pred_returns[:, 3])
    close_mae_rupees = np.mean(np.abs(
        test_bases * (1 + test_pred_returns[:, 3])
        - test_bases * (1 + test_returns[:, 3])
    ))
    print(f"Test return MAE: {test_mae:.6f}")
    print(f"Test close MAE: Rs. {close_mae_rupees:.2f}")
    
    # Predict tomorrow
    # X[-1] ends one day before the most recent row because it was built for
    # evaluation. The latest 60 rows are the correct input for a future day.
    last_sequence = features[-WINDOW_SIZE:].reshape(1, WINDOW_SIZE, features.shape[1])
    predicted_returns = scaler.inverse_transform(model.predict(last_sequence, verbose=0))[0]
    # Get today's actual values
    today = df.iloc[-1]
    prediction = today['close'] * (1.0 + predicted_returns)
    prediction = repair_ohlc(*prediction)
    
    # Display predictions
    print(f"\n{'='*60}")
    print(f"TOMORROW'S PREDICTION for {symbol}")
    print(f"{'='*60}")
    print(f"Today's Close:      Rs. {today['close']:.2f}")
    print(f"\nPredicted Tomorrow:")
    print(f"  Open:             Rs. {prediction[0]:.2f}")
    print(f"  High:             Rs. {prediction[1]:.2f}")
    print(f"  Low:              Rs. {prediction[2]:.2f}")
    print(f"  Close:            Rs. {prediction[3]:.2f}")
    
    # Calculate expected change
    change = prediction[3] - today['close']
    change_pct = (change / today['close']) * 100
    print(f"\nExpected Change:    Rs. {change:+.2f} ({change_pct:+.2f}%)")
    
    if change > 0:
        print(f"Trend: BULLISH")
    elif change < 0:
        print(f"Trend: BEARISH")
    else:
        print(f"Trend: NEUTRAL")
    
    print(f"{'='*60}\n")
    
    # Save prediction
    forecast_date = next_trading_day(today['date'])
    metadata = {
        'forecast_variant': 'market_sentiment_input_v1',
        'market_sentiment': float(market['market_sentiment'].iloc[-1]),
        'sentiment_available': int(market['sentiment_available'].iloc[-1]),
        'sentiment_input_date': today['date'].strftime('%Y-%m-%d'),
        'evaluation_directional_accuracy_pct': float(np.mean(np.sign(predicted_close-test_bases) == np.sign(actual_close-test_bases)) * 100),
        'evaluation_close_mae': float(close_mae_rupees),
        'evaluation_within_one_pct': float(np.mean(np.abs(predicted_close-actual_close) / actual_close <= 0.01) * 100),
        'evaluation_test_samples': len(test_indices),
        'evaluation_input_start': df['date'].iloc[test_indices[0] - 1].strftime('%Y-%m-%d'),
        'evaluation_input_end': df['date'].iloc[test_indices[-1] - 1].strftime('%Y-%m-%d'),
        'evaluation_rows': json.dumps([
            {'input_date': df['date'].iloc[index - 1].strftime('%Y-%m-%d'),
             'base': float(base), 'actual': float(actual), 'predicted': float(pred)}
            for index, base, actual, pred in zip(test_indices, test_bases, actual_close, predicted_close)
        ], separators=(',', ':'), allow_nan=False),
    }
    save_prediction(symbol, prediction, today['close'], forecast_date, metadata, pred_file)
    
    return {
        'symbol': symbol,
        'predicted_open': prediction[0],
        'predicted_high': prediction[1],
        'predicted_low': prediction[2],
        'predicted_close': prediction[3],
        'today_close': today['close'],
        'change': change,
        'change_pct': change_pct
    }

def save_prediction(symbol, prediction, today_close, forecast_date, metadata=None, pred_file='predictions/lstm_predictions.csv'):
    """
    Save predictions to CSV
    """
    os.makedirs("predictions", exist_ok=True)
    
    new_row = {
        "date": forecast_date.strftime("%Y-%m-%d"),
        "symbol": symbol,
        "today_close": today_close,
        "predicted_open": prediction[0],
        "predicted_high": prediction[1],
        "predicted_low": prediction[2],
        "predicted_close": prediction[3],
        "change": prediction[3] - today_close,
        "change_pct": ((prediction[3] - today_close) / today_close) * 100
    }
    new_row.update(metadata or {})
    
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

def main():
    parser = argparse.ArgumentParser(description="Generate LSTM forecasts for active ArthaVed symbols.")
    parser.add_argument(
        "--symbols",
        nargs="+",
        metavar="SYMBOL",
        choices=ACTIVE_SYMBOLS,
        help="One or more active symbols to refresh. Defaults to all active symbols.",
    )
    args = parser.parse_args()
    symbols = args.symbols or ACTIVE_SYMBOLS
    
    print(f"\n{'='*60}")
    print(f"LSTM Predictions for {len(symbols)} stocks")
    print(f"{'='*60}\n")
    
    os.makedirs('predictions', exist_ok=True)
    destination = 'predictions/lstm_predictions.csv'
    handle, staged = tempfile.mkstemp(prefix='lstm_', suffix='.csv', dir='predictions')
    os.close(handle)
    atexit.register(lambda: os.path.exists(staged) and os.unlink(staged))
    if os.path.exists(destination):
        shutil.copyfile(destination, staged)
    else:
        os.unlink(staged)
    results = []
    failed_symbols = []
    for i, symbol in enumerate(symbols, 1):
        print(f"\n[{i}/{len(symbols)}] Processing {symbol}...")
        try:
            result = train_and_predict(symbol, epochs=50, batch_size=32, pred_file=staged)
            if result:
                results.append(result)
            else:
                failed_symbols.append(symbol)
        except Exception as e:
            print(f"Error predicting {symbol}: {e}")
            failed_symbols.append(symbol)
    
    # Summary
    if results:
        print(f"\n{'='*60}")
        print(f"PREDICTION SUMMARY")
        print(f"{'='*60}")
        for r in results:
            print(f"{r['symbol']:8} | Close: Rs. {r['predicted_close']:8.2f} | Change: {r['change']:+7.2f} ({r['change_pct']:+6.2f}%)")
        print(f"{'='*60}\n")

    if failed_symbols:
        print(f"LSTM prediction failed for: {', '.join(failed_symbols)}")
        if os.path.exists(staged):
            os.unlink(staged)
        return 1

    os.replace(staged, destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

