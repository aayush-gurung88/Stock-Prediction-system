import csv
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from forecast_adjustment import adjustment_scores, make_adjusted


class AdjustmentTests(unittest.TestCase):
    def test_prevents_future_and_late_collected_news(self):
        as_of = datetime(2026, 12, 16, 15, 15, tzinfo=timezone.utc)
        rows = [
            ("2026-12-16T12:00:00+00:00", "2026-12-16T12:01:00+00:00", "0.5"),
            ("2026-12-17T12:00:00+00:00", "2026-12-16T12:01:00+00:00", "1"),
            ("2026-12-16T12:00:00+00:00", "2026-12-17T12:01:00+00:00", "1"),
            ("2026-12-14T12:00:00+00:00", "2026-12-14T12:01:00+00:00", "-1"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "news.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["published_at", "collected_at", "score", "matched_symbols"])
                for published, collected, score in rows:
                    writer.writerow([published, collected, score, '["NEPSE"]'])
            self.assertEqual(adjustment_scores(path, as_of, 24), {"NEPSE": [0.5]})

    def test_adjustment_and_missing_news(self):
        base = {"today_close": 100, "predicted_open": 100, "predicted_low": 95,
                "predicted_high": 105, "predicted_close": 101}
        as_of = datetime(2026, 12, 16, tzinfo=timezone.utc)
        adjusted = make_adjusted(base, "NABIL", {"NEPSE": [1.0]}, as_of)
        self.assertAlmostEqual(adjusted["predicted_close"], 101.505)
        self.assertEqual(adjusted["sentiment_scope"], "market")
        self.assertLessEqual(adjusted["predicted_low"], adjusted["predicted_open"])
        self.assertLessEqual(adjusted["predicted_close"], adjusted["predicted_high"])
        missing = make_adjusted(base, "NABIL", {}, as_of)
        self.assertEqual(missing["predicted_close"], base["predicted_close"])
        self.assertEqual(missing["sentiment_scope"], "unavailable")


if __name__ == "__main__":
    unittest.main()
