"""Evaluate the average of two forecasts on matching held-out dates."""

import math


def evaluate_ensemble(lstm_rows, xgboost_rows):
    def by_date(rows):
        result = {}
        for row in rows:
            date = row['input_date']
            values = [float(row[key]) for key in ('base', 'actual', 'predicted')]
            if date in result or not all(math.isfinite(value) for value in values) or min(values[:2]) <= 0:
                raise ValueError('Invalid or duplicate evaluation row')
            result[date] = values
        return result

    lstm = by_date(lstm_rows)
    xgboost = by_date(xgboost_rows)
    dates = sorted(lstm.keys() & xgboost.keys())
    if not dates:
        return None
    errors, correct, within = [], 0, 0
    for date in dates:
        base, actual, first = lstm[date]
        other_base, other_actual, second = xgboost[date]
        if not math.isclose(base, other_base, rel_tol=1e-6) or not math.isclose(actual, other_actual, rel_tol=1e-6):
            raise ValueError(f'Model evaluation prices do not match on {date}')
        predicted = (first + second) / 2
        error = abs(predicted - actual)
        errors.append(error)
        correct += (predicted > base) - (predicted < base) == (actual > base) - (actual < base)
        within += error / actual <= 0.01
    count = len(dates)
    return {'directional_accuracy_pct': correct / count * 100,
            'close_mae': sum(errors) / count, 'within_one_pct': within / count * 100,
            'test_samples': count, 'input_start': dates[0], 'input_end': dates[-1]}
