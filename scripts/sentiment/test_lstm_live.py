import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import lstm_predict


class LiveLstmSentimentTests(unittest.TestCase):
    def test_windows_align_sentiment_and_fit_scaler_on_training_only(self):
        dates = pd.date_range('2026-01-01', periods=160, freq='D')
        close = np.arange(160, dtype=float) + 100
        prices = pd.DataFrame({
            'date': dates.as_unit('s').astype('int64'),
            'open': close, 'high': close, 'low': close, 'close': close,
        })
        sentiment = pd.DataFrame({
            'market_sentiment': np.linspace(-0.5, 0.5, len(dates)),
            'sentiment_available': np.ones(len(dates)),
        })
        history = pd.DataFrame({'symbol': ['NEPSE'], 'date': ['2026-01-01']})
        with patch.object(lstm_predict.pd, 'read_csv', return_value=history), patch.object(
                lstm_predict, 'market_sentiment_for_dates', return_value=sentiment):
            frame, market, X, y, scaler, features, split, indices = lstm_predict.prepare_data(prices)
        self.assertEqual(X.shape[1:], (60, 6))
        self.assertEqual(y.shape[1], 4)
        self.assertEqual(X[0, -1, 4], market.iloc[indices[0] - 1]['market_sentiment'])
        self.assertEqual(features[-1, 4], market.iloc[-1]['market_sentiment'])
        self.assertEqual(frame['date'].iloc[indices[split] - 1], frame['date'].iloc[indices[split - 1]])
        expected_max = (close[1] / close[0]) - 1
        self.assertAlmostEqual(scaler.data_max_[3], expected_max)


if __name__ == '__main__':
    unittest.main()
