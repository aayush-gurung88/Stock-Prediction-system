import csv
import tempfile
import unittest
from pathlib import Path

from xgboost_features import market_sentiment_for_dates


class SentimentFeatureTests(unittest.TestCase):
    def test_historical_missing_and_recent_news_cutoff(self):
        with tempfile.TemporaryDirectory() as directory:
            history = Path(directory) / "history.csv"
            live = Path(directory) / "live.csv"
            with history.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["date", "symbol", "window_end_exclusive", "sentiment_score", "news_available"])
                writer.writerow(["2026-12-16", "NEPSE", "2026-12-16", "0.4", "1"])
                writer.writerow(["2026-12-17", "NEPSE", "2026-12-17", "", "0"])
            with live.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["published_at", "collected_at", "matched_symbols", "score"])
                writer.writerow(["2026-12-17T12:00:00+05:45", "2026-12-17T13:00:00+05:45", '["NEPSE"]', "0.6"])
                writer.writerow(["2026-12-17T12:00:00+05:45", "2026-12-18T01:00:00+05:45", '["NEPSE"]', "-1"])
                writer.writerow(["2026-12-18T01:00:00+05:45", "2026-12-18T02:00:00+05:45", '["NEPSE"]', "-1"])
            actual = market_sentiment_for_dates(["2026-12-16", "2026-12-17", "2026-12-18"], history, live)
            self.assertEqual(actual["sentiment_available"].tolist(), [1, 0, 1])
            self.assertEqual(actual["market_sentiment"].tolist(), [0.4, 0.0, 0.6])


if __name__ == "__main__":
    unittest.main()
