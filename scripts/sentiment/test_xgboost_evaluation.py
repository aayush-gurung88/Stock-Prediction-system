import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xgboost_predict import evaluate_close_predictions


class XGBoostEvaluationTests(unittest.TestCase):
    def test_price_errors_and_direction(self):
        result = evaluate_close_predictions([100, 200, 100], [0.1, -0.1, 0.0], [0.09, 0.02, 0.0])
        self.assertAlmostEqual(result["close_mae"], 25 / 3)
        self.assertAlmostEqual(result["directional_accuracy_pct"], 200 / 3)
        self.assertAlmostEqual(result["within_one_pct"], 200 / 3)
        self.assertEqual(result["test_samples"], 3)

    def test_invalid_data_is_rejected(self):
        for base, actual, pred in [([], [], []), ([0], [0.1], [0.1]), ([1], [float("nan")], [0]), ([1], [-1], [0])]:
            with self.assertRaises(ValueError):
                evaluate_close_predictions(base, actual, pred)


if __name__ == "__main__":
    unittest.main()
