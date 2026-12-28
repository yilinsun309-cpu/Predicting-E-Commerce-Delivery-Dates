"""Repeat validation-only weight selection from saved candidate predictions."""
from itertools import combinations
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from src.shared.run_eta_experiment import ensure, rounded, write_json
from src.shared.run_eta_pilot import score
from src.shared.parquet_io import read_parquet


def blend(raw, weights):
    return rounded(sum(percent / 100 * raw[name] for name, percent in weights.items()))


def candidates(models):
    for first, second in combinations(models, 2):
        for weight in range(1, 100):
            yield {first: weight, second: 100 - weight}
    for first, second, third in combinations(models, 3):
        for first_weight in range(1, 99):
            for second_weight in range(1, 100 - first_weight):
                yield {first: first_weight, second: second_weight, third: 100 - first_weight - second_weight}


def search(reference):
    lock = json.loads((reference / "selection_lock.json").read_text())
    archive = Path(__file__).resolve().parents[2] / "data/validation_archive"
    frame = read_parquet(archive / "validation_candidates.parquet")
    published = read_parquet(reference / "validation_predictions.parquet")
    ensure(frame.order_id.is_unique and frame.order_id.equals(published.order_id)
           and frame.actual_days.equals(published.actual_days), "Validation archive differs from the published cohort")
    models = lock["single_models"]
    actual = frame.actual_days.to_numpy()
    raw = {name: frame[f"{name}_raw_days"].to_numpy() for name in models}
    best, counts = {}, {2: 0, 3: 0}
    for weights in candidates(models):
        size = len(weights)
        counts[size] += 1
        result = {"weights": weights, **score(actual, blend(raw, weights))}
        rank = (result["mae"], result["too_early_pct"])
        if size not in best or rank < (best[size]["mae"], best[size]["too_early_pct"]):
            best[size] = result
    for size, label, count_key in ((2, "best_two", "pair_count"), (3, "best_three", "triple_count")):
        ensure(counts[size] == lock[count_key] and best[size]["weights"] == lock[label]["weights"]
               and np.isclose(best[size]["mae"], lock[label]["mae"], rtol=0, atol=1e-12),
               f"{size}-model selection differs from the published record")
    return {"candidate_counts": counts, "best_two": best[2], "best_three": best[3]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reference = Path(__file__).resolve().parents[2] / "results/experiments/prediction"
    result = search(reference)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))
