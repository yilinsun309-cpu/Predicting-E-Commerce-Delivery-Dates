"""Shared metrics for the direction of prediction errors."""

import numpy as np

from src.shared.run_eta_pilot import ESTIMATED, PURCHASE, days_between, mae


SIGN_BUCKETS = {
    "early_3_or_more": lambda error: error <= -3,
    "early_2": lambda error: error == -2,
    "early_1": lambda error: error == -1,
    "exact": lambda error: error == 0,
    "late_1": lambda error: error == 1,
    "late_2": lambda error: error == 2,
    "late_3_or_more": lambda error: error >= 3,
}


def promise_days(data):
    return days_between(data[ESTIMATED], data[PURCHASE])


def direction_counts(error):
    return {label: int(mask(error).sum()) for label, mask in SIGN_BUCKETS.items()}


def model_score(actual, predicted, late):
    errors = predicted - actual
    return {
        "n": len(errors),
        "mae": mae(actual, predicted),
        "actual_late_mae": mae(actual[late], predicted[late]),
        "actual_not_late_mae": mae(actual[~late], predicted[~late]),
        "signed_counts": direction_counts(errors),
    }
