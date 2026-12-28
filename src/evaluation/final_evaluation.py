"""Score archived or refitted ensemble predictions against the same historical orders."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from src.shared.run_eta_experiment import ensure, write_json
from src.shared.run_eta_pilot import PURCHASE, date_bootstrap, score
from src.shared.parquet_io import read_parquet


def metrics(actual, prediction):
    signed = prediction - actual
    large = int((np.abs(signed) > 7).sum())
    early = int((signed < -7).sum())
    return {**score(actual, prediction), "over_7d_n": large, "early_over_7d_n": early,
            "over_7d_pct": 100 * large / len(actual), "early_over_7d_pct": 100 * early / len(actual)}


def evaluate_predictions(predictions, test_reference, baseline_lock):
    validation, test = predictions["validation"], predictions["test"]
    for frame in (validation, test):
        ensure(frame.order_id.is_unique and not frame.isna().any().any(), "Invalid prediction rows")
    ensure(not test.order_id.isin(validation.order_id).any(), "Overlapping cohorts")
    baseline = json.loads(baseline_lock.read_text(encoding="utf-8"))["selected_pooled_models"]["pooled_selected_features"]
    validation_scores = {"global_tree": {"n": baseline["validation_n"], "mae": baseline["validation_mae"]}}
    for column in validation.filter(regex="_days$").columns.drop("actual_days"):
        validation_scores[column.removesuffix("_days")] = metrics(validation.actual_days, validation[column])
    reference = read_parquet(test_reference).set_index("order_id")
    ensure(reference.index.is_unique and len(reference) == len(test), "Invalid baseline archive")
    reference = reference.loc[test.order_id]
    ensure(np.array_equal(reference.actual_days, test.actual_days), "Baseline and ensemble labels differ")

    actual = test.actual_days.to_numpy()
    forecasts = {name: reference[f"{name}_days"].to_numpy() for name in ("global_tree", "olist_original")}
    forecasts.update({column.removesuffix("_days"): test[column].to_numpy()
                      for column in test.filter(regex="_days$").columns.drop("actual_days")})
    profiles = {}
    for name in ("light_long", "light_short", "bulky"):
        mask = reference.profile.eq(name).to_numpy()
        profiles[name] = {method: metrics(actual[mask], forecasts[method][mask])
                          for method in ("global_tree", "lightgbm", "ensemble_80_8_12")}
    single, blend = forecasts["lightgbm"], forecasts["ensemble_80_8_12"]
    before, after = np.abs(single - actual), np.abs(blend - actual)
    paired = {
        "mae_gain_days": float((before - after).mean()),
        "date_bootstrap_95": date_bootstrap(test[PURCHASE], actual, single, blend),
        "improved": int((after < before).sum()),
        "worsened": int((after > before).sum()),
        "same_absolute_error": int((after == before).sum()),
        "large_errors_removed": int(((before > 7) & (after <= 7)).sum()),
        "large_errors_introduced": int(((before <= 7) & (after > 7)).sum()),
    }
    return {"validation": validation_scores,
            "test": {name: metrics(actual, forecast) for name, forecast in forecasts.items()},
            "logistics_profiles": profiles, "paired_vs_lightgbm": paired,
            "scope": "historical backtest on delivered orders, previously examined in exploratory runs"}


def verify_archive():
    reference = Path(__file__).resolve().parents[2] / "results/06_script_archive"
    records = reference / "prediction"
    tables = {
        "validation": read_parquet(records / "ensemble_validation_predictions.parquet"),
        "test": read_parquet(records / "ensemble_backtest_predictions.parquet"),
    }
    result = evaluate_predictions(tables, records / "backtest_baseline_reference.parquet",
                                  reference / "clustering/selected_segment_tree_configurations.json")
    saved = json.loads((records / "ensemble_evaluation_metrics.json").read_text(encoding="utf-8"))
    ensure(result == saved, "Recomputed metrics differ from the saved results")
    print("Verified validation, backtest, logistics profiles and paired order counts")


if __name__ == "__main__":
    verify_archive()
