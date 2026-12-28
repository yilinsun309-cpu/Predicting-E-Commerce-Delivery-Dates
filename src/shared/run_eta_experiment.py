"""Prepare common model inputs and the shared LightGBM configuration."""

import hashlib
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.shared.run_eta_distance import DISTANCE_COLUMNS, SELLER_HISTORY_COLUMNS, distance_features, seller_history_features, seller_timeline
from src.shared.run_eta_pilot import DELIVERED, ESTIMATED, PURCHASE, SEED, read_orders


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def rounded(values):
    return np.maximum(0, np.rint(values).astype(int))


def train_lightgbm(design, outcomes, params, objective="regression_l1", **options):
    return LGBMRegressor(
        objective=objective, learning_rate=0.045, n_jobs=4, random_state=SEED,
        deterministic=True, force_col_wise=True, verbosity=-1, reg_lambda=1.0, **params, **options
    ).fit(design, outcomes)


def prepare_inputs(source, raw):
    spec = json.loads((source / "data/metadata/feature_sets.json").read_text(encoding="utf-8"))
    numeric, categorical = spec["numeric"], spec["categorical"]
    required = ["order_id", "primary_seller_id", PURCHASE, DELIVERED, ESTIMATED, *numeric, *categorical]
    train, validation = [read_orders(source, split, required) for split in ("train", "validation")]
    cutoff = validation[PURCHASE].min()
    ensure(train[DELIVERED].max() < cutoff, "Train contains labels unavailable at validation start")
    ensure(pd.concat([train.order_id, validation.order_id]).is_unique, "Duplicate development order")
    train_ids = frozenset(train.order_id)
    fingerprint = hashlib.sha256("\n".join(sorted(train_ids)).encode()).hexdigest()
    distance = distance_features(raw)
    timeline = seller_timeline(raw, allowed_order_ids=train_ids)
    ensure(timeline.cutoff.max() < cutoff, "Seller history contains non-training delivery events")

    # Freeze validation and test merchant profiles at the same training cutoff.
    # Training profiles are constructed from events before each order's timestamp.
    def enrich(frame):
        anchors = frame.assign(**{PURCHASE: frame[PURCHASE].clip(upper=cutoff)})
        return frame.join(distance, on="order_id", validate="one_to_one").join(
            seller_history_features(timeline, anchors), on="order_id", validate="one_to_one"
        )

    train, validation = map(enrich, (train, validation))
    full_numeric = [*numeric, *DISTANCE_COLUMNS, *SELLER_HISTORY_COLUMNS]
    ensure(all(column not in full_numeric + categorical for column in required[:5]), "Outcome, identifier or original ETA entered the model")
    categories = {column: pd.CategoricalDtype(categories=sorted(train[column].dropna().unique()))
                  for column in categorical}

    def design_for(columns):
        def design(frame):
            result = frame[columns].astype(float).copy()
            for column, dtype in categories.items():
                result[column] = frame[column].astype(dtype)
            return result
        return design

    metadata = {"numeric": numeric, "full_numeric": full_numeric, "categorical": categorical,
                "required": required, "cutoff": cutoff, "fingerprint": fingerprint}
    return train, validation, enrich, design_for, metadata
