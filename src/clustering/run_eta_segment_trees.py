"""Test whether checkout-time order clusters support better specialized ETA trees."""


import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from src.classification.run_eta_classification_profiles import LAST_EXACT_DAY, cleaned_categories, fit_profiles
from src.shared.run_eta_distance import DISTANCE_COLUMNS, SELLER_HISTORY_COLUMNS
from src.shared.run_eta_experiment import ensure, prepare_inputs, write_json
from src.shared.run_eta_experts import promise_days
from src.shared.run_eta_pilot import DELIVERED, PURCHASE, SEED, date_bootstrap, delivery_median, mae, read_orders, score, target


DEPTH_AND_LEAF = [(8, 40), (12, 40), (12, 100), (16, 40), (16, 100), (20, 25)]
DIMENSIONS = {"product_weight_g", "product_volume_cm3", "product_measurement_missing"}
ROUTE = {*DISTANCE_COLUMNS, "cross_state_any", "customer_state", "seller_state"}
SALE = {"payment_value", "payment_count", "payment_installments_max", "payment_type",
        "product_photos_mean", "product_description_length_mean"}


def build_designs(train, validation, numeric, categorical, assign_cluster):
    exclusions = {
        "all": set(),
        "without_fine_geography": ROUTE,
        "without_product_dimensions": DIMENSIONS,
        "lean_logistics": SALE,
        "without_recent_seller_history": set(SELLER_HISTORY_COLUMNS),
        "all_plus_cluster": set(),
    }
    designs = {}
    for bundle, omitted in exclusions.items():
        numbers = [name for name in numeric if name not in omitted]
        categories = [name for name in categorical if name not in omitted]
        if bundle == "all_plus_cluster":
            categories.append("order_cluster")
        encoder = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), numbers),
            ("category", make_pipeline(SimpleImputer(strategy="constant", fill_value="__missing__"),
                                       OneHotEncoder(handle_unknown="ignore", min_frequency=50)), categories),
        ])

        def prepare(frame, bundle=bundle, categories=categories):
            if bundle == "all_plus_cluster":
                frame = frame.assign(order_cluster=np.char.add("group_", assign_cluster(frame).astype(str)))
            return cleaned_categories(frame, categories)

        x_train = encoder.fit_transform(prepare(train))
        x_valid = encoder.transform(prepare(validation))

        def rollout(frame, encoder=encoder, prepare=prepare):
            return encoder.transform(prepare(frame))

        designs[bundle] = (x_train, x_valid, rollout)
    return designs, {name: sorted(columns) for name, columns in exclusions.items()}


def tune_tree(designs, bundles, y_train, y_valid, training_indices, validation_indices):
    best = None
    grid = []
    for bundle in bundles:
        x_train, x_valid, _ = designs[bundle]
        x_train, x_valid = x_train[training_indices], x_valid[validation_indices]
        for depth, floor in DEPTH_AND_LEAF:
            tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=floor, random_state=SEED)
            tree.fit(x_train, np.minimum(y_train[training_indices], LAST_EXACT_DAY + 1))
            metrics = {
                "features": bundle, "max_depth": depth, "min_samples_leaf": floor,
                "validation_mae": mae(y_valid[validation_indices], delivery_median(tree, x_valid)),
                "train_n": len(training_indices), "validation_n": len(validation_indices),
            }
            grid.append(metrics)
            if best is None or metrics["validation_mae"] < best[0]["validation_mae"]:
                best = (metrics, tree)
    return best, grid


def tune_local(designs, bundles, y_train, y_valid, train_groups, valid_groups):
    picked, grid = {}, {}
    for label in (0, 1, 2):
        train_index = np.flatnonzero(train_groups == label)
        valid_index = np.flatnonzero(valid_groups == label)
        ensure(len(train_index) >= 1000 and len(valid_index) >= 250, "Local checkout group has too few orders")
        selected, trials = tune_tree(designs, bundles, y_train, y_valid, train_index, valid_index)
        picked[label], grid[label] = selected, trials
    return picked, grid


def evaluate(source, raw, output):
    train, validation, enrich, _, metadata = prepare_inputs(source, raw)
    profile_info, cluster_groups = fit_profiles(train)["physical_kmeans"]
    distance = "seller_distance_max_km"
    cutoffs = train[distance].quantile([1 / 3, 2 / 3]).to_numpy()
    fill = train[distance].median()

    def distance_groups(frame):
        return np.searchsorted(cutoffs, frame[distance].fillna(fill).to_numpy())

    designs, omitted = build_designs(train, validation, metadata["full_numeric"], metadata["categorical"], cluster_groups)
    actual_train, actual_valid = map(target, (train, validation))
    all_train, all_valid = np.arange(len(train)), np.arange(len(validation))
    pooled, pooled_grid = tune_tree(designs, ("all",), actual_train, actual_valid, all_train, all_valid)
    pooled_flag, flag_grid = tune_tree(designs, ("all_plus_cluster",), actual_train, actual_valid, all_train, all_valid)
    pooled_selected_features, pooled_feature_grid = tune_tree(
        designs, tuple(name for name in designs if name != "all_plus_cluster"), actual_train, actual_valid, all_train, all_valid
    )

    cluster_train, cluster_valid = map(cluster_groups, (train, validation))
    distance_train, distance_valid = map(distance_groups, (train, validation))
    available = tuple(name for name in designs if name != "all_plus_cluster")
    cluster_trees, cluster_grid = tune_local(designs, ("all",), actual_train, actual_valid, cluster_train, cluster_valid)
    cluster_features, cluster_feature_grid = tune_local(designs, available, actual_train, actual_valid, cluster_train, cluster_valid)
    distance_trees, distance_grid = tune_local(designs, available, actual_train, actual_valid, distance_train, distance_valid)

    pooled_models = {
        "pooled": pooled, "pooled_plus_cluster": pooled_flag, "pooled_selected_features": pooled_selected_features,
    }
    segmented_models = {
        "cluster_local_same_feature_set": (cluster_trees, cluster_groups),
        "cluster_local_select_features": (cluster_features, cluster_groups),
        "distance_local_select_features": (distance_trees, distance_groups),
    }
    validation_mae = {name: model[0]["validation_mae"] for name, model in pooled_models.items()}
    for name, (picked, _) in segmented_models.items():
        validation_mae[name] = sum(
            info["validation_mae"] * info["validation_n"] for info, _ in picked.values()
        ) / len(validation)
    main = min(validation_mae, key=validation_mae.get)
    lock = {
        "train_n": len(train), "validation_n": len(validation), "history_frozen_at": str(metadata["cutoff"]),
        "training_order_ids_sha256": metadata["fingerprint"],
        "feature_bundles_excluded": omitted, "cluster_training": profile_info, "distance_cutoffs_km": cutoffs.tolist(),
        "validation_mae": validation_mae, "selected_before_test": main,
        "selected_pooled_models": {name: model[0] for name, model in pooled_models.items()},
        "selected_local_models": {name: {str(label): model[0] for label, model in picked.items()}
                                  for name, (picked, _) in segmented_models.items()},
        "pooled_grid": pooled_grid, "pooled_plus_cluster_grid": flag_grid, "pooled_feature_grid": pooled_feature_grid,
        "cluster_same_features_grid": cluster_grid, "cluster_feature_selection_grid": cluster_feature_grid,
        "distance_feature_selection_grid": distance_grid,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "selection_lock.json", lock)
    print("Locked validation:", main, validation_mae, flush=True)

    test = read_orders(source, "test", metadata["required"])
    ensure(validation[DELIVERED].max() < test[PURCHASE].min(), "Unmatured validation outcomes enter test")
    ensure(pd.concat([train.order_id, validation.order_id, test.order_id]).is_unique, "Orders overlap across splits")
    test = enrich(test)
    actual, original = target(test), promise_days(test)
    test_designs = {name: rollout(test) for name, (_, _, rollout) in designs.items()}
    late = actual > original
    predictions = {"olist_original": original}
    for name, (info, model) in pooled_models.items():
        predictions[name] = delivery_median(model, test_designs[info["features"]])
    for name, (picked, assign) in segmented_models.items():
        memberships = assign(test)
        predicted = np.empty(len(test), dtype=int)
        for label, (info, model) in picked.items():
            mask = memberships == label
            predicted[mask] = delivery_median(model, test_designs[info["features"]][mask])
        predictions[name] = predicted

    profiles = []
    test_groups = cluster_groups(test)
    for label in range(3):
        mask = test_groups == label
        profiles.append({
            "id": label, "n": int(mask.sum()),
            "median_features": {column: float(test.loc[mask, column].median()) for column in profile_info["columns"]},
            "mae": {name: mae(actual[mask], prediction[mask]) for name, prediction in predictions.items()},
        })
    methods = {
        name: {**score(actual, prediction), "mae_original_late_group": mae(actual[late], prediction[late])}
        for name, prediction in predictions.items()
    }
    report = {
        "test_n": len(test), "test_late_n": int(late.sum()),
        "test_start": str(test[PURCHASE].min()), "test_end": str(test[PURCHASE].max()),
        "methods": methods, "physical_profiles": profiles,
        "paired_mae_gain_95pct_vs_pooled": {
            name: date_bootstrap(test[PURCHASE], actual, predictions["pooled"], predictions[name])
            for name in predictions if name not in ("olist_original", "pooled")
        },
    }
    write_json(output / "results.json", report)
    print("Test:", {name: round(metrics["mae"], 4) for name, metrics in methods.items()}, flush=True)
