"""Compare hard, soft, and fallback routing for the locked Olist ETA trees."""

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.classification.run_eta_classification_profiles import LAST_EXACT_DAY, PHYSICAL
from src.shared.run_eta_experiment import ensure, prepare_inputs, write_json
from src.shared.run_eta_pilot import DELIVERED, PURCHASE, SEED, date_bootstrap, mae, read_orders, score, target
from src.clustering.run_eta_segment_trees import build_designs


def median_day(probabilities):
    return (np.cumsum(probabilities, axis=1) >= 0.5).argmax(axis=1)


def predict_distribution(tree, design):
    probability = np.zeros((design.shape[0], LAST_EXACT_DAY + 2))
    probability[:, tree.classes_] = tree.predict_proba(design)
    return probability


def relative_margin(distance):
    nearest = np.sort(distance, axis=1)[:, :2]
    return (nearest[:, 1] - nearest[:, 0]) / np.maximum(nearest[:, 1], 1e-12)


def weighted_median(distance, expert_prob, temperature):
    squared = distance ** 2
    weights = np.exp(-(squared - squared.min(axis=1, keepdims=True)) / temperature)
    weights /= weights.sum(axis=1, keepdims=True)
    return median_day(np.einsum("ij,ijk->ik", weights, expert_prob))


def evaluate(source, raw, previous, output):
    previous_lock = json.loads((previous / "selection_lock.json").read_text(encoding="utf-8"))
    previous_results = json.loads((previous / "results.json").read_text(encoding="utf-8"))
    train, validation, enrich, _, metadata = prepare_inputs(source, raw)
    ensure(previous_lock["training_order_ids_sha256"] == metadata["fingerprint"], "Training cohort changed")

    def profile(frame):
        return np.log1p(frame[PHYSICAL].astype(float).clip(lower=0))

    encoder = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    z_train = encoder.fit_transform(profile(train))
    clusterer = KMeans(n_clusters=3, n_init=15, random_state=SEED).fit(z_train)
    ensure(np.bincount(clusterer.labels_, minlength=3).tolist() == previous_lock["cluster_training"]["train_sizes"],
           "Cluster reproduction failed")

    def distance(frame):
        return clusterer.transform(encoder.transform(profile(frame)))

    designs, _ = build_designs(train, validation, metadata["full_numeric"], metadata["categorical"],
                               lambda frame: distance(frame).argmin(axis=1))
    actual_train, actual_valid = map(target, (train, validation))
    training_labels = np.minimum(actual_train, LAST_EXACT_DAY + 1)

    def train_tree(config, mask):
        name = config["features"]
        features = designs[name][0][mask]
        model = DecisionTreeClassifier(random_state=SEED, max_depth=config["max_depth"],
                                       min_samples_leaf=config["min_samples_leaf"]).fit(features, training_labels[mask])
        return name, model

    pooled = train_tree(previous_lock["selected_pooled_models"]["pooled_selected_features"], slice(None))
    expert_config = previous_lock["selected_local_models"]["cluster_local_select_features"]
    experts = [train_tree(expert_config[str(group)], clusterer.labels_ == group) for group in range(3)]

    def evaluations(frame, validation_pass=False):
        keys = {pooled[0], *(name for name, _ in experts)}
        matrices = {name: designs[name][1] if validation_pass else designs[name][2](frame) for name in keys}
        dist = distance(frame)
        nearest = dist.argmin(axis=1)
        gap = relative_margin(dist)
        global_date = median_day(predict_distribution(pooled[1], matrices[pooled[0]]))
        probabilities = np.stack([predict_distribution(model, matrices[name]) for name, model in experts], axis=1)
        local_date = median_day(probabilities[np.arange(len(frame)), nearest])
        return global_date, local_date, probabilities, dist, nearest, gap

    global_valid, local_valid, probabilities, dist, nearest, gap = evaluations(validation, validation_pass=True)
    soft_grid = {temperature: mae(actual_valid, weighted_median(dist, probabilities, temperature))
                 for temperature in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)}
    temperature = min(soft_grid, key=soft_grid.get)
    fallback_grid = {threshold: mae(actual_valid, np.where(gap < threshold, global_valid, local_valid))
                     for threshold in (0.10, 0.20, 0.35, 0.50, 0.65, 0.80)}
    fallback_threshold = min(fallback_grid, key=fallback_grid.get)
    gated_grid = []
    for groups in ((0,), (1,), (2,), (0, 1), (0, 2), (1, 2)):
        for threshold in (0.0, 0.20, 0.40, 0.60):
            use_local = np.isin(nearest, groups) & (gap >= threshold)
            gate = {"eligible_groups": groups, "minimum_margin": threshold, "validation_local_n": int(use_local.sum()),
                    "validation_mae": mae(actual_valid, np.where(use_local, local_valid, global_valid))}
            gated_grid.append(gate)
    gate = min(gated_grid, key=lambda row: row["validation_mae"])
    validation_mae = {
        "global": mae(actual_valid, global_valid),
        "hard_routing": mae(actual_valid, local_valid),
        "soft_routing": soft_grid[temperature],
        "uncertain_to_global": fallback_grid[fallback_threshold],
        "selected_groups_only": gate["validation_mae"],
    }
    lock = {
        "chosen_before_test": min(validation_mae, key=validation_mae.get), "validation_mae": validation_mae,
        "soft_temperature": temperature, "soft_grid": soft_grid, "fallback_margin": fallback_threshold,
        "fallback_grid": fallback_grid, "selective_gate": gate, "selective_gate_grid": gated_grid,
        "training_hash": metadata["fingerprint"], "frozen_seller_history_at": str(metadata["cutoff"]),
        "train_n": len(train), "validation_n": len(validation),
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "selection_lock.json", lock)

    test = read_orders(source, "test", metadata["required"])
    ensure(validation[DELIVERED].max() < test[PURCHASE].min(), "Validation label was not yet known at test start")
    ensure(pd.concat([train.order_id, validation.order_id, test.order_id]).is_unique, "Orders overlap across splits")
    test = enrich(test)
    actual = target(test)
    global_date, local_date, probabilities, dist, nearest, gap = evaluations(test)
    ensure(mae(actual, global_date) == previous_results["methods"]["pooled_selected_features"]["mae"],
           "Global tree did not reproduce")
    ensure(mae(actual, local_date) == previous_results["methods"]["cluster_local_select_features"]["mae"],
           "Hard routing did not reproduce")
    use_local = np.isin(nearest, gate["eligible_groups"]) & (gap >= gate["minimum_margin"])
    predictions = {
        "global": global_date,
        "hard_routing": local_date,
        "soft_routing": weighted_median(dist, probabilities, temperature),
        "uncertain_to_global": np.where(gap < fallback_threshold, global_date, local_date),
        "selected_groups_only": np.where(use_local, local_date, global_date),
    }

    def slice_scores(mask):
        return {name: score(actual[mask], prediction[mask]) for name, prediction in predictions.items()}

    report = {
        "test_n": len(test),
        "methods": slice_scores(np.ones(len(test), dtype=bool)),
        "boundary_definition": "Nearest center is less than 10% closer than the second-nearest center",
        "boundary_slice": slice_scores(gap < 0.10),
        "clear_membership_slice": slice_scores(gap >= 0.10),
        "fallback_to_global_n": int((gap < fallback_threshold).sum()),
        "selected_groups_locally_routed_n": int(use_local.sum()),
        "paired_mae_gain_95pct_vs_global": {
            name: date_bootstrap(test[PURCHASE], actual, global_date, prediction)
            for name, prediction in predictions.items() if name != "global"
        },
    }
    write_json(output / "results.json", report)
    print("Validation:", validation_mae, flush=True)
    print("Selected routing parameters:", temperature, fallback_threshold, gate, flush=True)
    print("Test:", {name: values["mae"] for name, values in report["methods"].items()}, flush=True)
    print("Boundary:", {name: (values["n"], values["mae"]) for name, values in report["boundary_slice"].items()}, flush=True)
