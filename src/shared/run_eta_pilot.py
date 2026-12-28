"""Shared order data loading, date conversion, and evaluation helpers."""

import numpy as np
import pandas as pd


PURCHASE = "order_purchase_timestamp"


DELIVERED = "order_delivered_customer_date"


ESTIMATED = "order_estimated_delivery_date"


PROFILE = ["item_count", "product_weight_g", "product_volume_cm3"]


REGION = ["seller_state", "customer_state"]


SEED = 42


def read_orders(source, split, columns):
    path = source / "data" / "processed" / f"{split}.parquet"
    try:
        return pd.read_parquet(path, columns=columns)
    except OSError as error:
        if "histogram size mismatch" not in str(error):
            raise
        import duckdb

        print(f"Reading {split} through DuckDB after PyArrow metadata error", flush=True)
        with duckdb.connect() as database:
            return database.read_parquet(str(path)).project(", ".join(columns)).df()


def days_between(finish, start):
    return (finish.dt.normalize() - start.dt.normalize()).dt.days.to_numpy(dtype=int)


def target(data):
    return days_between(data[DELIVERED], data[PURCHASE])


def delivery_median(model, design):
    distribution = model.predict_proba(design)
    return model.classes_[(np.cumsum(distribution, axis=1) >= 0.5).argmax(axis=1)]


def mae(actual, prediction):
    return float(np.mean(np.abs(prediction - actual)))


def score(actual, prediction):
    error = prediction - actual
    return {
        "n": len(error),
        "mae": float(np.abs(error).mean()),
        "bias": float(error.mean()),
        "too_early_pct": float(100 * np.mean(error < 0)),
        "exact_pct": float(100 * np.mean(error == 0)),
        "within_1d_pct": float(100 * np.mean(np.abs(error) <= 1)),
    }


def route_predict(data, route_stats, constant):
    routes = pd.MultiIndex.from_frame(data[REGION])
    return route_stats.reindex(routes).fillna(constant).to_numpy(dtype=int)


def apply_shift(prediction, offsets):
    return np.maximum(0, prediction + np.rint(offsets).astype(int))


def date_bootstrap(purchases, actual, baseline, challenger):
    delta = np.abs(baseline - actual) - np.abs(challenger - actual)
    daily = pd.Series(delta).groupby(purchases.dt.normalize().to_numpy()).agg(["sum", "size"])
    sampled = np.random.default_rng(SEED).integers(len(daily), size=(3000, len(daily)))
    gains = daily["sum"].to_numpy()[sampled].sum(axis=1) / daily["size"].to_numpy()[sampled].sum(axis=1)
    return [float(quantile) for quantile in np.quantile(gains, [0.025, 0.975])]
