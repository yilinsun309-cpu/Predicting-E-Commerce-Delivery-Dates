"""Compare ETA classifiers and test whether order profiles improve the same forecast."""

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.shared.run_eta_distance import SELLER_HISTORY_COLUMNS
from src.shared.run_eta_experiment import ensure, prepare_inputs, rounded, train_lightgbm, write_json
from src.shared.run_eta_experts import promise_days
from src.shared.run_eta_pilot import DELIVERED, PURCHASE, REGION, SEED, apply_shift, date_bootstrap, delivery_median, mae, read_orders, route_predict, score, target


LAST_EXACT_DAY = 60
CALIBRATION_SPLIT = pd.Timestamp("2018-05-15")
PHYSICAL = ["product_weight_g", "product_volume_cm3", "seller_distance_max_km"]
SELLER_SPEED = SELLER_HISTORY_COLUMNS[1:]


def cleaned_categories(frame, columns):
    return frame.assign(**{
        column: frame[column].astype(object).where(frame[column].notna(), np.nan) for column in columns
    })


def naive_bayes_design(train, numeric, categorical, bins):
    cutoffs = {
        column: np.unique(train[column].dropna().quantile(np.arange(1, bins) / bins).to_numpy())
        for column in numeric
    }
    types = {
        column: pd.CategoricalDtype(sorted(train[column].dropna().unique())) for column in categorical
    }
    # Zero is reserved for missing or unseen categories, including at evaluation.
    capacity = np.array([len(cutoffs[column]) + 2 for column in numeric]
                        + [len(types[column].categories) + 1 for column in categorical])

    def transform(frame):
        encoded = []
        for column in numeric:
            values = frame[column].to_numpy(dtype=float)
            encoded.append(np.where(np.isnan(values), 0, np.searchsorted(cutoffs[column], values) + 1))
        for column in categorical:
            encoded.append(frame[column].astype(types[column]).cat.codes.to_numpy() + 1)
        return np.column_stack(encoded)

    return transform, capacity


def fit_classifiers(train, validation, metadata):
    numeric, categorical = metadata["full_numeric"], metadata["categorical"]
    y_train = np.minimum(target(train), LAST_EXACT_DAY + 1)
    y_val = target(validation)
    encoder = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="__missing__"),
                                      OneHotEncoder(handle_unknown="ignore", min_frequency=50)), categorical),
    ])
    x_train = encoder.fit_transform(cleaned_categories(train, categorical))
    x_val = encoder.transform(cleaned_categories(validation, categorical))
    selected = {}
    grid = []

    def consider(name, model, params, x_dev, x_check, rollout):
        model.fit(x_dev, y_train)
        validation_mae = mae(y_val, delivery_median(model, x_check))
        info = {"family": name, "validation_mae": validation_mae, **params}
        grid.append(info)
        if name not in selected or validation_mae < selected[name][0]["validation_mae"]:
            def predict(frame):
                return delivery_median(model, rollout(frame))
            selected[name] = (info, predict)

    def rollout_tree(frame):
        return encoder.transform(cleaned_categories(frame, categorical))

    for depth, floor in [(8, 40), (12, 40), (12, 100), (16, 40), (16, 100), (20, 25)]:
        params = {"max_depth": depth, "min_samples_leaf": floor}
        model = DecisionTreeClassifier(random_state=SEED, **params)
        consider("decision_tree", model, params, x_train, x_val, rollout_tree)
    for name, family in [("random_forest", RandomForestClassifier)]:
        for depth, floor, features in [(16, 8, 0.6), (24, 8, 0.6), (24, 20, 0.8)]:
            params = {"n_estimators": 90, "max_depth": depth, "min_samples_leaf": floor, "max_features": features}
            model = family(random_state=SEED, n_jobs=4, **params)
            consider(name, model, params, x_train, x_val, rollout_tree)
        print("Selected", selected[name][0], flush=True)
    for bins in (5, 10):
        transform, capacity = naive_bayes_design(train, numeric, categorical, bins)
        x_discrete_train, x_discrete_val = map(transform, (train, validation))
        for alpha in (0.1, 0.5, 1.0):
            model = CategoricalNB(alpha=alpha, min_categories=capacity)
            consider("categorical_nb", model, {"quantile_bins": bins, "alpha": alpha},
                     x_discrete_train, x_discrete_val, transform)
    return selected, grid


def fit_profiles(train):
    configurations = {
        "physical_kmeans": (PHYSICAL, KMeans(n_clusters=3, n_init=15, random_state=SEED)),
        "physical_gmm": (PHYSICAL, GaussianMixture(n_components=3, covariance_type="diag", reg_covar=0.01,
                                                   n_init=5, random_state=SEED)),
        "fulfillment_kmeans": (PHYSICAL + SELLER_SPEED, KMeans(n_clusters=3, n_init=15, random_state=SEED)),
    }
    candidates = {}
    for name, (columns, clusterer) in configurations.items():
        def profile(frame, columns=columns):
            return np.log1p(frame[columns].astype(float).clip(lower=0))

        encoder = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        data = encoder.fit_transform(profile(train))
        clusterer.fit(data)
        labels = clusterer.predict(data)
        info = {
            "columns": columns, "train_sizes": np.bincount(labels, minlength=3).tolist(),
            "train_silhouette_sample": float(silhouette_score(data, labels, sample_size=2500, random_state=SEED)),
        }

        def assign(frame, encoder=encoder, clusterer=clusterer, profile=profile):
            return clusterer.predict(encoder.transform(profile(frame)))

        candidates[name] = (info, assign)
    return candidates


def calibration_candidates(train, early, later, model, profiles):
    early_prediction, later_prediction = map(model, (early, later))
    early_residual = target(early) - early_prediction
    later_actual = target(later)
    constant = float(np.median(early_residual))
    candidates = {"original_prediction": lambda frame, pred: pred,
                  "uniform_correction": lambda frame, pred: apply_shift(pred, constant)}
    info = {"original_prediction": {"validation_mae": mae(later_actual, later_prediction)},
            "uniform_correction": {"validation_mae": mae(later_actual, apply_shift(later_prediction, constant)),
                                   "correction": float(np.rint(constant))}}
    risk_data = {"original_prediction": (float(np.mean(np.abs(early_residual) >= 3)), None)}
    # Distance-only profiles serve as an interpretable alternative error diagnostic.
    limits = train["seller_distance_max_km"].quantile([1 / 3, 2 / 3]).to_numpy()

    def distance_groups(frame):
        distance = frame["seller_distance_max_km"].to_numpy()
        return np.where(np.isnan(distance), 3, np.searchsorted(limits, distance))

    def risk_rates(assign, k):
        labels = assign(early)
        high_error = np.abs(early_residual) >= 3
        common = high_error.mean()
        return np.array([(high_error[labels == label].sum() + 50 * common) / ((labels == label).sum() + 50)
                         for label in range(k)])

    risk_data["distance_bands"] = (risk_rates(distance_groups, 4), distance_groups)
    for name, (_, assign) in profiles.items():
        labels = assign(early)
        risk_data[name] = (risk_rates(assign, 3), assign)
        for shrinkage in (0, 200):
            corrections = np.array([
                constant + (float(np.median(early_residual[labels == label])) - constant)
                * np.sum(labels == label) / (np.sum(labels == label) + shrinkage)
                if np.any(labels == label) else constant
                for label in range(3)
            ])

            def forecast(frame, pred, corrections=corrections, assign=assign):
                return apply_shift(pred, corrections[assign(frame)])

            key = f"{name}_shrink{shrinkage}"
            candidates[key] = forecast
            info[key] = {"validation_mae": mae(later_actual, forecast(later, later_prediction)),
                         "corrections": np.rint(corrections).astype(int).tolist()}
    chosen = min(info, key=lambda k: info[k]["validation_mae"])

    def risk_scores(frame, key):
        risk, assign = risk_data[key]
        return np.full(len(frame), risk) if assign is None else risk[assign(frame)]

    later_high_error = np.abs(later_actual - later_prediction) >= 3
    risk_ap = {key: float(average_precision_score(later_high_error, risk_scores(later, key))) for key in risk_data}
    best_risk_profile = max(profiles, key=risk_ap.get)
    return info, candidates, chosen, risk_ap, risk_scores, best_risk_profile, risk_data


def evaluate(source, raw, output):
    train, validation, enrich, design_for, meta = prepare_inputs(source, raw)
    earlier = validation[PURCHASE].lt(CALIBRATION_SPLIT)
    calibration = validation.loc[earlier & validation[DELIVERED].lt(CALIBRATION_SPLIT)]
    later = validation.loc[~earlier]
    ensure(calibration[DELIVERED].max() < later[PURCHASE].min(), "Calibration labels cross into later validation")
    classifiers, grid = fit_classifiers(train, validation, meta)
    family = min(classifiers, key=lambda name: classifiers[name][0]["validation_mae"])

    design = design_for(meta["full_numeric"])
    params = {"num_leaves": 15, "min_child_samples": 40, "n_estimators": 250}
    advanced = train_lightgbm(design(train), target(train), params)
    def lightgbm(frame):
        return rounded(advanced.predict(design(frame)))

    profiles = fit_profiles(train)
    cal_info, cal_predict, cal_pick, risk_ap, risk_scores, risk_pick, risk_data = calibration_candidates(
        train, calibration, later, lightgbm, profiles
    )
    best_cluster_correction = min((key for key in cal_info if key.endswith(("shrink0", "shrink200"))),
                                  key=lambda key: cal_info[key]["validation_mae"])
    constant = int(np.quantile(target(train), 0.5, method="lower"))
    routes = train.assign(actual=target(train)).groupby(REGION).actual.agg(["count", "median"])
    routes = routes.loc[routes["count"].ge(100), "median"].round()
    lock = {
        "train_n": len(train), "validation_n": len(validation),
        "calibration_n": len(calibration), "later_validation_n": len(later),
        "unused_early_outcomes_n": int(earlier.sum() - len(calibration)),
        "history_frozen_at": str(meta["cutoff"]), "training_order_ids_sha256": meta["fingerprint"],
        "last_exact_class_day": LAST_EXACT_DAY,
        "classification_grid": grid, "classification_family_choices": {key: value[0] for key, value in classifiers.items()},
        "classification_selected": family,
        "profiles": {key: value[0] for key, value in profiles.items()},
        "lightgbm_parameters": params, "cluster_calibration_candidates": cal_info, "cluster_calibration_selected": cal_pick,
        "best_cluster_adjustment": best_cluster_correction, "risk_profile_validation_ap": risk_ap,
        "selected_error_profile": risk_pick, "severe_error_cutoff_days": 3,
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "selection_lock.json", lock)
    print("Locked", family, cal_pick, best_cluster_correction, risk_pick, risk_ap, flush=True)

    test = read_orders(source, "test", meta["required"])
    ensure(validation[DELIVERED].max() < test[PURCHASE].min(), "Validation labels cross into test")
    ensure(pd.concat([train.order_id, validation.order_id, test.order_id]).is_unique, "Orders overlap across splits")
    test = enrich(test)
    actual, original = target(test), promise_days(test)
    base = lightgbm(test)
    predictions = {
        "olist_original": original,
        "historical_median": np.full(len(test), constant),
        "route_median": route_predict(test, routes, constant),
        **{key: predict(test) for key, (_, predict) in classifiers.items()},
        "lightgbm": base,
        "lightgbm_uniform_correction": cal_predict["uniform_correction"](test, base),
        "lightgbm_cluster_correction": cal_predict[best_cluster_correction](test, base),
    }
    late = actual > original
    high_error = np.abs(actual - base) >= 3
    def metrics(prediction):
        return {**score(actual, prediction),
                "within_2d_pct": float(100 * np.mean(np.abs(actual - prediction) <= 2)),
                "mae_in_olist_late_orders": mae(actual[late], prediction[late])}

    profile_results = {}
    for name, (profile_info, assign) in profiles.items():
        membership = assign(test)
        calibrated_risk, _ = risk_data[name]
        profile_results[name] = [{
            "group": label, "n": int((membership == label).sum()),
            "train_n": profile_info["train_sizes"][label],
            "validation_early_risk": float(calibrated_risk[label]),
            "test_high_error_rate": float(high_error[membership == label].mean()),
            "test_mae": mae(actual[membership == label], base[membership == label]),
            "median_inputs": {column: float(test.loc[membership == label, column].median())
                              for column in profile_info["columns"]},
        } for label in range(3)]

    report = {
        "test_n": len(test), "late_n": int(late.sum()), "test_error_3plus_n": int(high_error.sum()),
        "methods": {name: metrics(prediction) for name, prediction in predictions.items()},
        "test_error_ranking_ap": {key: float(average_precision_score(high_error, risk_scores(test, key))) for key in risk_data},
        "test_error_profiles": profile_results,
        "paired_mae_gain_95pct": {
            "classifier_vs_tree": date_bootstrap(test[PURCHASE], actual, predictions["decision_tree"], predictions[family]),
            "cluster_vs_unadjusted": date_bootstrap(test[PURCHASE], actual, base, predictions["lightgbm_cluster_correction"]),
            "cluster_vs_uniform": date_bootstrap(test[PURCHASE], actual, predictions["lightgbm_uniform_correction"],
                                                predictions["lightgbm_cluster_correction"]),
        },
    }
    write_json(output / "results.json", report)
    for name, row in report["methods"].items():
        print(name, row, flush=True)
    print("Error ranking AP:", report["test_error_ranking_ap"], flush=True)
    print("MAE gain bands:", report["paired_mae_gain_95pct"], flush=True)
