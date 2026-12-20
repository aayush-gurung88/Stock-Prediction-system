import unittest

from sentiment.ensemble_evaluation import evaluate_ensemble


class EnsembleEvaluationTests(unittest.TestCase):
    def test_metrics_use_combined_predictions_on_matching_dates(self):
        lstm = [{'input_date': '2026-01-01', 'base': 100, 'actual': 110, 'predicted': 120},
                {'input_date': '2026-01-02', 'base': 110, 'actual': 100, 'predicted': 90}]
        xgb = [{'input_date': '2026-01-01', 'base': 100, 'actual': 110, 'predicted': 100},
               {'input_date': '2026-01-02', 'base': 110, 'actual': 100, 'predicted': 110}]
        result = evaluate_ensemble(lstm, xgb)
        self.assertEqual(result['close_mae'], 0)
        self.assertEqual(result['directional_accuracy_pct'], 100)
        self.assertEqual(result['test_samples'], 2)
        self.assertEqual(evaluate_ensemble(lstm, []), None)

    def test_rejects_mismatched_actual_prices(self):
        row = {'input_date': '2026-01-01', 'base': 100, 'actual': 110, 'predicted': 108}
        with self.assertRaises(ValueError):
            evaluate_ensemble([row], [{**row, 'actual': 120}])


if __name__ == '__main__':
    unittest.main()
