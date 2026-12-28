"""Retrain and independently score the fixed three-model delivery-date ensemble."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.shared.run_eta_experiment import ensure, prepare_inputs, rounded, train_lightgbm, write_json
from src.shared.run_eta_pilot import DELIVERED, PURCHASE, read_orders, target

from .weight_search import blend


def check_split(frame, audit, name):
    expected = audit["splits"][name]
    fingerprint = hashlib.sha256("\n".join(sorted(frame.order_id)).encode()).hexdigest()
    ensure(len(frame) == expected["n"] and frame.order_id.is_unique
           and fingerprint == expected["ids_sha256"], f"Unexpected {name} cohort")


def evaluate(source, raw_data, output):
    if output.exists():
        raise FileExistsError(f"Choose a new results directory. Already exists: {output}")
    reference = Path(__file__).resolve().parents[2] / "results/experiments"
    audit = json.loads((reference / "preprocessing/split_audit.json").read_text(encoding="utf-8"))
    settings = json.loads(Path(__file__).with_name("model_config.json").read_text(encoding="utf-8"))
    lightgbm_config, forest_config, mlp_config = (settings[name] for name in ("lightgbm", "random_forest", "mlp"))
    weights = settings["weights_percent"]

    train, validation, enrich, design_for, metadata = prepare_inputs(source, raw_data)
    check_split(train, audit, "train")
    check_split(validation, audit, "validation")
    numeric, categorical = metadata["full_numeric"], metadata["categorical"]
    features = numeric + categorical
    ordered_train = train.sort_values([PURCHASE, "order_id"])
    lightgbm_design = design_for(numeric)
    print("Retraining LightGBM", flush=True)
    lightgbm = train_lightgbm(lightgbm_design(ordered_train), target(ordered_train), lightgbm_config)

    numeric_design = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    forest = make_pipeline(
        ColumnTransformer([
            ("numeric", numeric_design, numeric),
            ("category", make_pipeline(SimpleImputer(strategy="constant", fill_value="__missing__"),
                                       OneHotEncoder(handle_unknown="ignore")), categorical),
        ], sparse_threshold=0),
        RandomForestRegressor(**forest_config),
    )
    mlp = make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ], sparse_threshold=0),
        MLPRegressor(**mlp_config),
    )
    log_days = np.log1p(target(train))
    print("Retraining random forest", flush=True)
    forest.fit(train[features], log_days)
    print("Retraining MLP", flush=True)
    mlp.fit(train[features], log_days)

    test = read_orders(source, "test", metadata["required"])
    check_split(test, audit, "test")
    ensure(pd.concat([train.order_id, validation.order_id, test.order_id]).is_unique, "Overlapping order cohorts")
    ensure(validation[DELIVERED].max() < test[PURCHASE].min(), "Unmatured validation outcomes")
    test = enrich(test)
    from src.evaluation.final_evaluation import evaluate_predictions

    predictions = {}
    for split, orders in (("validation", validation), ("test", test)):
        predictions[split] = orders[["order_id", PURCHASE]].copy()
        predictions[split]["actual_days"] = target(orders)
        raw = {
            "lightgbm": lightgbm.predict(lightgbm_design(orders)),
            "random_forest": np.expm1(forest.predict(orders[features])),
            "mlp": np.expm1(mlp.predict(orders[features])),
        }
        for name, values in raw.items():
            predictions[split][f"{name}_days"] = rounded(values)
        predictions[split]["ensemble_80_8_12_days"] = blend(raw, weights)

    published = reference / "prediction"
    result = evaluate_predictions(predictions, published / "test_reference.parquet",
                                  reference / "clustering/selection_lock.json")
    output.mkdir(parents=True, exist_ok=False)
    for split, frame in predictions.items():
        frame.to_parquet(output / f"{split}_predictions.parquet", index=False)
    write_json(output / "results.json", result)
    print("Validation MAE:", result["validation"]["ensemble_80_8_12"]["mae"])
    print("Historical backtest MAE:", result["test"]["ensemble_80_8_12"]["mae"])
