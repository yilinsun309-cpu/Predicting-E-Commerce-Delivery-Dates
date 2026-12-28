"""Build the shared order splits from the original Olist CSVs."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.shared.run_eta_experiment import ensure, write_json
from src.shared.run_eta_pilot import DELIVERED, ESTIMATED, PURCHASE


NUMERIC = [
    "item_count", "seller_count", "category_count", "item_value", "freight_total",
    "freight_to_item_ratio", "payment_value", "payment_count", "payment_installments_max",
    "product_weight_g", "product_volume_cm3", "product_photos_mean",
    "product_description_length_mean", "product_measurement_missing", "cross_state_any",
    "purchase_month", "purchase_weekday", "purchase_hour",
]
CATEGORICAL = ["primary_category", "customer_state", "seller_state", "payment_type"]
SPLITS = ("train", "validation", "test")
PURCHASE_START = "2017-01-01"
PURCHASE_END = "2018-09-01"


def primary_by_value(items, field):
    values = items.groupby(["order_id", field], dropna=False).price.sum().reset_index()
    values[field] = values[field].fillna("__missing__").astype(str)
    return values.sort_values(["order_id", "price", field], ascending=[True, False, True]).drop_duplicates("order_id")[
        ["order_id", field]
    ]


def eligible_orders(orders):
    parsed = orders.copy()
    for column in (PURCHASE, DELIVERED, ESTIMATED):
        parsed[column] = pd.to_datetime(parsed[column], errors="coerce")
    purchase = parsed[PURCHASE]
    delivery = parsed[DELIVERED]
    estimate = parsed[ESTIMATED]
    in_period = purchase.ge(PURCHASE_START) & purchase.lt(PURCHASE_END)
    valid = parsed.order_status.eq("delivered") & delivery.ge(purchase) & estimate.dt.normalize().ge(purchase.dt.normalize())
    eligible = parsed.loc[in_period & valid].sort_values([PURCHASE, "order_id"]).copy()
    ensure(not eligible.empty, "No eligible Olist orders")
    val_start = eligible.iloc[int(len(eligible) * 0.70)][PURCHASE]
    test_start = eligible.iloc[int(len(eligible) * 0.85)][PURCHASE]
    eligible["split"] = np.select(
        [eligible[PURCHASE].lt(val_start), eligible[PURCHASE].lt(test_start)], SPLITS[:2], default="test"
    )
    immature = (eligible.split.eq("train") & eligible[DELIVERED].ge(val_start)) | (
        eligible.split.eq("validation") & eligible[DELIVERED].ge(test_start)
    )
    return eligible.loc[~immature].copy(), {
        "raw_orders": len(orders), "eligible_before_maturity": len(eligible),
        "immature_labels_excluded": int(immature.sum()),
        "validation_start": str(val_start), "test_start": str(test_start),
    }


def build_item_features(items, products, translation, sellers, customers, orders):
    items = items.merge(products, on="product_id", how="left", validate="many_to_one")
    items = items.merge(translation, on="product_category_name", how="left", validate="many_to_one")
    items["category"] = items.product_category_name_english.fillna(items.product_category_name).fillna("__missing__")
    items = items.merge(sellers[["seller_id", "seller_state"]], on="seller_id", how="left", validate="many_to_one")
    items = items.merge(orders[["order_id", "customer_id"]], on="order_id", validate="many_to_one")
    items = items.merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left", validate="many_to_one")
    items["volume_cm3"] = items.product_length_cm * items.product_height_cm * items.product_width_cm
    known_state = items.customer_state.notna() & items.seller_state.notna()
    items["state_mismatch"] = known_state & items.seller_state.ne(items.customer_state)
    items["state_unknown"] = ~known_state

    def sum_observed(values):
        return values.sum(min_count=1)

    features = items.groupby("order_id").agg(
        item_count=("order_item_id", "size"), seller_count=("seller_id", "nunique"),
        category_count=("category", "nunique"), item_value=("price", "sum"), freight_total=("freight_value", "sum"),
        product_weight_g=("product_weight_g", sum_observed), product_volume_cm3=("volume_cm3", sum_observed),
        product_photos_mean=("product_photos_qty", "mean"),
        product_description_length_mean=("product_description_lenght", "mean"),
        product_measurement_missing=("product_weight_g", lambda values: values.isna().mean()),
        cross_state_any=("state_mismatch", "max"), has_unknown_seller_state=("state_unknown", "max"),
    )
    features["cross_state_any"] = features.cross_state_any.astype(float)
    ambiguous = features.has_unknown_seller_state & ~features.cross_state_any.astype(bool)
    features.loc[ambiguous, "cross_state_any"] = np.nan
    main_seller = primary_by_value(items, "seller_id").rename(columns={"seller_id": "primary_seller_id"})
    main_seller = main_seller.merge(sellers[["seller_id", "seller_state"]], left_on="primary_seller_id",
                                    right_on="seller_id", how="left").drop(columns="seller_id")
    main_category = primary_by_value(items, "category").rename(columns={"category": "primary_category"})
    return features.reset_index().merge(main_seller, on="order_id", validate="one_to_one").merge(
        main_category, on="order_id", validate="one_to_one"
    )


def build_payment_features(payments):
    features = payments.groupby("order_id").agg(
        payment_value=("payment_value", "sum"), payment_count=("payment_sequential", "size"),
        payment_installments_max=("payment_installments", "max"),
    )
    primary = payments.groupby(["order_id", "payment_type"]).payment_value.sum().reset_index()
    primary = primary.sort_values(["order_id", "payment_value", "payment_type"], ascending=[True, False, True])
    primary = primary.drop_duplicates("order_id")
    return features.reset_index().merge(primary[["order_id", "payment_type"]], on="order_id", validate="one_to_one")


def prepare(raw: Path, source: Path, audit_dir: Path):
    def load(name):
        return pd.read_csv(raw / f"olist_{name}_dataset.csv")

    orders, items, products = (load(name) for name in ("orders", "order_items", "products"))
    sellers, customers, payments = (load(name) for name in ("sellers", "customers", "order_payments"))
    translation = pd.read_csv(raw / "product_category_name_translation.csv")
    ensure(orders.order_id.is_unique, "Orders must have one row per ID")
    ensure(not items.duplicated(["order_id", "order_item_id"]).any(), "Duplicate item within an order")
    master, audit = eligible_orders(orders)
    item_features = build_item_features(items, products, translation, sellers, customers, orders)
    pay_features = build_payment_features(payments)
    checks = ((item_features.item_value.sum(), items.price.sum()), (item_features.freight_total.sum(), items.freight_value.sum()),
              (pay_features.payment_value.sum(), payments.payment_value.sum()))
    ensure(all(abs(aggregated - raw_total) < 1e-5 for aggregated, raw_total in checks), "Amount changed during aggregation")
    master = master.merge(item_features, on="order_id", how="left", validate="one_to_one")
    master = master.merge(customers[["customer_id", "customer_state"]], on="customer_id", how="left", validate="many_to_one")
    master = master.merge(pay_features, on="order_id", how="left", validate="one_to_one")

    master["purchase_month"] = master[PURCHASE].dt.month
    master["purchase_weekday"] = master[PURCHASE].dt.dayofweek
    master["purchase_hour"] = master[PURCHASE].dt.hour
    master["freight_to_item_ratio"] = master.freight_total / master.item_value.replace(0, np.nan)
    for column in ("product_weight_g", "product_volume_cm3"):
        master.loc[master[column].le(0), column] = np.nan
    for column in CATEGORICAL:
        master[column] = master[column].astype("string")

    numeric = [name for name in NUMERIC if master.loc[master.split.eq("train"), name].nunique() > 1]
    needed = ["order_id", "primary_seller_id", PURCHASE, DELIVERED, ESTIMATED, *numeric, *CATEGORICAL]
    metadata = source / "data" / "metadata"
    processed = source / "data" / "processed"
    for directory in (metadata, processed, audit_dir):
        directory.mkdir(parents=True, exist_ok=True)
    audit["splits"] = {}
    for split in SPLITS:
        subset = master.loc[master.split.eq(split), needed].sort_values([PURCHASE, "order_id"])
        subset.to_parquet(processed / f"{split}.parquet", index=False)
        audit["splits"][split] = {
            "n": len(subset), "ids_sha256": hashlib.sha256("\n".join(sorted(subset.order_id)).encode()).hexdigest(),
        }
    write_json(metadata / "feature_sets.json", {
        "version": "olist-a-v3.0", "numeric": numeric, "categorical": CATEGORICAL, "predictors": numeric + CATEGORICAL,
    })
    write_json(audit_dir / "split_audit.json", audit)
    print({split: row["n"] for split, row in audit["splits"].items()}, flush=True)
