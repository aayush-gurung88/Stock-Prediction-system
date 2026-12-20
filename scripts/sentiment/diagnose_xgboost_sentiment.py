"""Explore XGBoost feature use without modifying live forecasts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from xgboost import XGBRegressor

from experiment_xgboost import DAILY, SCRIPT_DIR, metrics, prepare

OUT = SCRIPT_DIR / "data" / "research_xgboost_feature_diagnostics.json"
SEEDS = (7, 19, 42)


def main():
    daily = DAILY.with_name("research_daily_sentiment_2026_routine_neutral.csv")
    data, base_columns = prepare(daily)
    split = int(len(data) * 0.8)
    training, holdout = data.iloc[:split], data.iloc[split:]
    inner_split = int(len(training) * 0.8)
    partitions = {
        "validation": (training.iloc[:inner_split], training.iloc[inner_split:]),
        "holdout": (training, holdout),
    }
    reduced = [c for c in base_columns if "_lag" not in c or c.rsplit("lag", 1)[-1] in {"1", "5", "20"}]
    configs = [("full", base_columns, 0.8), ("full_all_columns", base_columns, 1.0),
               ("reduced", reduced, 0.8)]
    output = {"target": "NEPSE next-day close", "seeds": list(SEEDS),
              "note": "Exploratory repeated-seed comparison, not independent confirmation. Validation and holdout were both inspected. Sentiment estimates and historical dates have known limitations.",
              "partitions": {}}
    for part_name, (train, test) in partitions.items():
        if train["target_date"].max() > test["date"].min():
            raise ValueError("Chronological split overlaps future target dates")
        summary = {"train": len(train), "test": len(test),
                   "test_target_start": test["target_date"].min().date().isoformat(),
                   "test_target_end": test["target_date"].max().date().isoformat(),
                   "settings": {}}
        for name, columns, colsample in configs:
            runs = []
            for seed in SEEDS:
                result = {"seed": seed}
                for mode, inputs in (("price", columns), ("price_and_sentiment", columns + ["sentiment_score", "news_available"])):
                    model = XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1,
                                         subsample=0.8, colsample_bytree=colsample,
                                         random_state=seed, n_jobs=2)
                    model.fit(train[inputs], train["target_return"])
                    forecast = test["base_close"].to_numpy() * (1 + model.predict(test[inputs]))
                    result[mode] = metrics(test["actual_close"], forecast)["mae_points"]
                    if mode == "price_and_sentiment":
                        counts = model.get_booster().get_score(importance_type="weight")
                        result["sentiment_splits"] = int(counts.get("sentiment_score", 0))
                        result["availability_splits"] = int(counts.get("news_available", 0))
                runs.append(result)
            summary["settings"][name] = {
                "price_feature_count": len(columns), "column_sampling": colsample, "runs": runs,
                "mean_price_mae": round(float(np.mean([x["price"] for x in runs])), 4),
                "mean_sentiment_mae": round(float(np.mean([x["price_and_sentiment"] for x in runs])), 4),
            }
        output["partitions"][part_name] = summary
    OUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
