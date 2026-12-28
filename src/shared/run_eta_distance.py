"""Build postcode distances and time-aware seller history for order features."""

import numpy as np
import pandas as pd

from src.shared.run_eta_pilot import DELIVERED, PURCHASE, days_between


DISTANCE_COLUMNS = ["seller_distance_min_km", "seller_distance_mean_km", "seller_distance_max_km"]


SELLER_HISTORY_COLUMNS = ["seller_recent_delivered_count", "seller_recent_delivery_mean", "seller_recent_handoff_mean"]


HISTORY_TOTALS = ["count", "delivery_sum", "handoff_sum"]


def distance_features(raw):
    def load(name, columns):
        return pd.read_csv(raw / f"olist_{name}_dataset.csv", usecols=columns)

    geo = load("geolocation", ["geolocation_zip_code_prefix", "geolocation_state", "geolocation_lat", "geolocation_lng"])
    geo = geo.loc[geo.geolocation_lat.between(-35, 6) & geo.geolocation_lng.between(-75, -30)]
    geo = geo.groupby(["geolocation_zip_code_prefix", "geolocation_state"])[
        ["geolocation_lat", "geolocation_lng"]
    ].median()

    def attach(frame, prefix):
        return frame.join(geo, on=[f"{prefix}_zip_code_prefix", f"{prefix}_state"], validate="many_to_one").rename(
            columns={"geolocation_lat": f"{prefix}_lat", "geolocation_lng": f"{prefix}_lng"}
        )[[f"{prefix}_id", f"{prefix}_lat", f"{prefix}_lng"]]

    sellers = attach(load("sellers", ["seller_id", "seller_zip_code_prefix", "seller_state"]), "seller")
    customers = attach(load("customers", ["customer_id", "customer_zip_code_prefix", "customer_state"]), "customer")
    orders = load("orders", ["order_id", "customer_id"])
    items = load("order_items", ["order_id", "seller_id"]).drop_duplicates()
    points = items.merge(sellers, on="seller_id", how="left", validate="many_to_one").merge(
        orders, on="order_id", validate="many_to_one"
    ).merge(customers, on="customer_id", how="left", validate="many_to_one")
    start_lat, end_lat, start_lng, end_lng = (
        np.radians(points[column]) for column in ["seller_lat", "customer_lat", "seller_lng", "customer_lng"]
    )
    chord = np.sin((end_lat - start_lat) / 2) ** 2 + np.cos(start_lat) * np.cos(end_lat) * np.sin((end_lng - start_lng) / 2) ** 2
    points["distance"] = 6371.0088 * 2 * np.arcsin(np.sqrt(chord.clip(0, 1)))
    dist = points.groupby("order_id").distance.agg(["min", "mean", "max"])
    dist.columns = DISTANCE_COLUMNS
    return dist


def seller_timeline(raw, allowed_order_ids=None):
    items = pd.read_csv(raw / "olist_order_items_dataset.csv", usecols=["order_id", "seller_id"]).drop_duplicates()
    single_seller = items.loc[~items.order_id.duplicated(keep=False)]
    handoff = "order_delivered_carrier_date"
    realized = pd.read_csv(
        raw / "olist_orders_dataset.csv", usecols=["order_id", PURCHASE, DELIVERED, handoff],
        parse_dates=[PURCHASE, DELIVERED, handoff],
    ).merge(single_seller, on="order_id", validate="one_to_one")
    if allowed_order_ids is not None:
        realized = realized.loc[realized.order_id.isin(allowed_order_ids)]
    realized = realized.loc[realized[handoff].ge(realized[PURCHASE]) & realized[DELIVERED].ge(realized[handoff])].copy()
    realized["delivery_sum"] = days_between(realized[DELIVERED], realized[PURCHASE])
    realized["handoff_sum"] = days_between(realized[handoff], realized[PURCHASE])
    realized["count"] = 1
    timeline = realized.groupby([DELIVERED, "seller_id"], as_index=False)[HISTORY_TOTALS].sum().sort_values(DELIVERED)
    timeline[HISTORY_TOTALS] = timeline.groupby("seller_id")[HISTORY_TOTALS].cumsum()
    return timeline.rename(columns={DELIVERED: "cutoff"})


def seller_history_features(timeline, orders):
    anchors = orders[["order_id", "primary_seller_id", PURCHASE]].dropna().rename(
        columns={"primary_seller_id": "seller_id", PURCHASE: "cutoff"}
    ).astype({"cutoff": "datetime64[ns]"}).sort_values("cutoff")
    timeline = timeline.astype(
        {"cutoff": anchors["cutoff"].dtype, "seller_id": anchors["seller_id"].dtype}
    )

    def history_at(frame):
        matched = pd.merge_asof(frame, timeline, on="cutoff", by="seller_id", allow_exact_matches=False)
        return matched.set_index("order_id")[HISTORY_TOTALS].fillna(0)

    recent = history_at(anchors) - history_at(anchors.assign(cutoff=anchors.cutoff - pd.Timedelta(days=60)))
    assert (recent >= 0).all().all()
    mature = recent["count"].where(recent["count"].ge(5))
    return pd.DataFrame({
        SELLER_HISTORY_COLUMNS[0]: recent["count"],
        SELLER_HISTORY_COLUMNS[1]: recent["delivery_sum"] / mature,
        SELLER_HISTORY_COLUMNS[2]: recent["handoff_sum"] / mature,
    })
