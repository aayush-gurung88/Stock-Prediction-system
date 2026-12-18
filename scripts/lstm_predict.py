import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import os
from datetime import timedelta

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
    """Prepare sequences of OHLC returns, not absolute Rupee price levels."""
    df['date'] = pd.to_datetime(df['date'], unit='s')
    df = df.sort_values('date').reset_index(drop=True)

    previous_close = df['close'].shift(1)
    return_frame = pd.DataFrame({
        column: (df[column] / previous_close) - 1.0
        for column in ('open', 'high', 'low', 'close')
    }).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    base_closes = df['close'].iloc[1:].to_numpy(dtype=float)
    train_row_count = int(len(return_frame) * 0.8)
    if train_row_count <= window_size or train_row_count >= len(return_frame):
        raise ValueError("Not enough rows to create separate training and test sequences")

    # Scaling is applied to returns only and fitted on the training period.
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(return_frame.iloc[:train_row_count])
    scaled_data = scaler.transform(return_frame)

    X, y = [], []
    for i in range(window_size, len(scaled_data)):
        X.append(scaled_data[i-window_size:i])
        y.append(scaled_data[i])
    X = np.array(X)
    y = np.array(y)
    train_size = train_row_count - window_size
    return X, y, scaler, scaled_data, train_size, base_closes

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

def train_and_predict(symbol, epochs=50, batch_size=32):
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
    X, y, scaler, scaled_data, train_size, base_closes = prepare_data(df, WINDOW_SIZE)
    print(f"Prepared {len(X)} training sequences")
    
    # Split into train and test
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Build and train model
    model = build_lstm_model((X.shape[1], X.shape[2]))
    print(f"\nTraining LSTM model...")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    
    # Evaluate
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)
    print(f"\nTest Loss: {test_loss:.6f}")
    test_returns = scaler.inverse_transform(y_test)
    test_pred_returns = scaler.inverse_transform(model.predict(X_test, verbose=0))
    test_bases = base_closes[WINDOW_SIZE + train_size:WINDOW_SIZE + len(X)]
    close_mae_rupees = np.mean(np.abs(
        test_bases * (1 + test_pred_returns[:, 3])
        - test_bases * (1 + test_returns[:, 3])
    ))
    print(f"Test return MAE: {test_mae:.6f}")
    print(f"Test close MAE: Rs. {close_mae_rupees:.2f}")
    
    # Predict tomorrow
    # X[-1] ends one day before the most recent row because it was built for
    # evaluation. The latest 60 rows are the correct input for a future day.
    last_sequence = scaled_data[-WINDOW_SIZE:].reshape(1, WINDOW_SIZE, 4)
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
    save_prediction(symbol, prediction, today['close'], forecast_date)
    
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

def save_prediction(symbol, prediction, today_close, forecast_date):
    """
    Save predictions to CSV
    """
    os.makedirs("predictions", exist_ok=True)
    pred_file = "predictions/lstm_predictions.csv"
    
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
    
    results = []
    failed_symbols = []
    for i, symbol in enumerate(symbols, 1):
        print(f"\n[{i}/{len(symbols)}] Processing {symbol}...")
        try:
            # A larger batch retains the 30-epoch configuration while making
            # full-universe CPU retraining practical.
            result = train_and_predict(symbol, epochs=30, batch_size=256)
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
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

