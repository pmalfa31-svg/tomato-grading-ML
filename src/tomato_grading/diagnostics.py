"""Further analyses: training size, errors, robustness to sensor changes and model cost."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from joblib import delayed
from sklearn.model_selection import StratifiedKFold, train_test_split

from tomato_grading.data import GRADES, as_grades, subtract_dark_level, summarise
from tomato_grading.evaluation import FOLDS, bootstrap_mean, fit_rule, run_parallel
from tomato_grading.models import MODEL_BY_KEY, Model

CURVE_MODELS = ("rule", "ordinal_ratios", "lda_ratios", "rf_ratios", "network")
CURVE_SIZES = (30, 45, 60, 75, 90, 105)
CURVE_REPEATS = 10
Results = dict[str, Any]


def _curve_repeat(x: np.ndarray, y: np.ndarray, model: Model, seed: int) -> np.ndarray:
    """Return whether each fruit is graded correctly, for every size of the training set."""
    correct = np.zeros((len(CURVE_SIZES), len(y)))
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    for train, test in folds.split(x, y):
        for row, size in enumerate(CURVE_SIZES):
            subset = train
            if size < len(train):
                subset, _ = train_test_split(
                    train, train_size=size, stratify=y[train], random_state=seed
                )
            fitted = model.build().fit(x[subset], y[subset])
            correct[row, test] = fitted.predict(x[test]) == y[test]
    return correct


def learning_curve(standard: pd.DataFrame) -> Results:
    """Accuracy on held-out fruits when only part of the training folds is used."""
    y = as_grades(standard)
    results: Results = {"sizes": list(CURVE_SIZES), "repeats": CURVE_REPEATS, "models": {}}
    for key in CURVE_MODELS:
        model = MODEL_BY_KEY[key]
        x = standard[list(model.features)].to_numpy(dtype=float)
        runs = run_parallel(
            [delayed(_curve_repeat)(x, y, model, seed) for seed in range(CURVE_REPEATS)]
        )
        by_fruit = np.mean(runs, axis=0)
        middle = CURVE_SIZES.index(60)
        gain = by_fruit[-1] - by_fruit[middle]
        results["models"][key] = {
            "accuracy": by_fruit.mean(axis=1).tolist(),
            "ci": [bootstrap_mean(row) for row in by_fruit],
            "gain_from_60": float(gain.mean()),
            "gain_from_60_ci": bootstrap_mean(gain),
        }
    return results


def error_table(standard: pd.DataFrame, predicted: dict[str, np.ndarray]) -> pd.DataFrame:
    """Return, for every fruit, how often each model grades it wrongly in cross-validation."""
    y = as_grades(standard)
    table = standard[["file", "date", "grade", "n_readings", "redness", "ir2_mean"]].copy()
    thresholds = fit_rule(standard).thresholds_
    distance = standard["redness"].to_numpy()[:, None] - thresholds[None, :]
    table["distance_to_threshold"] = np.abs(distance).min(axis=1)
    for key in CURVE_MODELS:
        predictions = predicted[key]
        table[f"error_{key}"] = (predictions != y).mean(axis=0)
        if key == "rule":
            table["mean_prediction_rule"] = predictions.mean(axis=0)
    return table


def summarise_errors(table: pd.DataFrame) -> Results:
    """Count the errors of the rule by grade boundary, and those shared by all models."""
    rate = table["error_rule"]
    wrong = rate > 0.5
    all_models = table[[f"error_{key}" for key in CURVE_MODELS]] > 0.5
    boundary = np.minimum(table["grade"].astype(float), table["mean_prediction_rule"])
    counts = {}
    for low in range(len(GRADES) - 1):
        near = wrong & (np.floor(boundary) == low)
        up = near & (table["mean_prediction_rule"] > table["grade"].astype(float))
        counts[f"{low}-{low + 1}"] = {"graded_too_red": int(up.sum()),
                                      "graded_too_green": int((near & ~up).sum())}
    return {
        "always_correct": int((rate == 0).sum()),
        "unstable": int(((rate > 0) & (rate < 1)).sum()),
        "always_wrong": int((rate == 1).sum()),
        "usually_wrong": int(wrong.sum()),
        "usually_wrong_by_boundary": counts,
        "usually_wrong_by_all_models": int(all_models.all(axis=1).sum()),
        "usually_wrong_by_any_model": int(all_models.any(axis=1).sum()),
        "median_readings": {
            "wrong": float(table.loc[wrong, "n_readings"].median()),
            "correct": float(table.loc[~wrong, "n_readings"].median()),
        },
    }


def _disturb(readings: pd.DataFrame, kind: str, dark_level: int) -> pd.DataFrame:
    """Return the readings as a changed sensor would report them (simulation)."""
    r = readings.copy()
    visible, infrared = ["red", "green", "blue"], ["ir1", "ir2", "ir3"]
    if kind == "dark_level_plus_50":
        r[visible] = r[visible] + 50
    elif kind == "light_minus_40_percent":
        r[visible] = (dark_level + 0.6 * (r[visible] - dark_level).clip(lower=0)).round()
        r[infrared] = (0.6 * r[infrared]).round().clip(lower=1)
    elif kind == "red_minus_10_percent":
        r["red"] = (dark_level + 0.9 * (r["red"] - dark_level).clip(lower=0)).round()
    elif kind == "half_of_the_readings":
        order = pd.Series(np.random.default_rng(0).random(len(r)), index=r.index)
        rank = order.groupby(r["fruit"]).rank(method="first")
        size = r.groupby("fruit")["fruit"].transform("size")
        r = r[rank <= np.ceil(size / 2)]
    elif kind != "none":
        raise ValueError(f"unknown disturbance {kind!r}")
    return r


DISTURBANCES = ("none", "dark_level_plus_50", "light_minus_40_percent", "red_minus_10_percent",
                "half_of_the_readings")


def _robustness_repeat(
    tables: list[np.ndarray], y: np.ndarray, model: Model, seed: int
) -> np.ndarray:
    correct = np.zeros((len(tables), len(y)))
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    for train, test in folds.split(tables[0], y):
        fitted = model.build().fit(tables[0][train], y[train])
        for row, x in enumerate(tables):
            correct[row, test] = fitted.predict(x[test]) == y[test]
    return correct


def robustness(standard_readings: pd.DataFrame, dark_level: int) -> Results:
    """Train on the recorded fruits and test on held-out fruits with a simulated change."""
    disturbed = [_disturb(standard_readings, kind, dark_level) for kind in DISTURBANCES]
    recorded = [summarise(r) for r in disturbed]
    corrected = [summarise(subtract_dark_level(r, dark_level)) for r in disturbed]
    y = as_grades(recorded[0])
    results: Results = {}
    cases = [("rule_dark_subtracted", "rule", corrected)]
    cases += [(key, key, recorded) for key in CURVE_MODELS]
    for name, key, tables in cases:
        model = MODEL_BY_KEY[key]
        x = [t[list(model.features)].to_numpy(dtype=float) for t in tables]
        runs = run_parallel(
            [delayed(_robustness_repeat)(x, y, model, seed) for seed in range(CURVE_REPEATS)]
        )
        accuracy = np.mean(runs, axis=(0, 2))
        results[name] = dict(zip(DISTURBANCES, accuracy.tolist(), strict=True))
    return results


def model_cost(standard: pd.DataFrame) -> Results:
    """Count stored numbers, and multiplications plus comparisons to grade one fruit.

    The computation of the features is not included; it is longer for the band ratios.
    """
    y = as_grades(standard)
    results: Results = {}
    for key in CURVE_MODELS:
        model = MODEL_BY_KEY[key]
        x = standard[list(model.features)].to_numpy(dtype=float)
        fitted = model.build().fit(x, y)
        d, grades = len(model.features), len(GRADES)
        if key == "rule":
            stored, operations = grades - 1, grades - 1
        elif key == "ordinal_ratios":
            stored, operations = 2 * d + d + grades - 1, 2 * d + grades - 1
        elif key == "lda_ratios":
            stored, operations = 2 * d + (d + 1) * grades, d + d * grades + grades - 1
        elif key == "network":
            network = fitted[-1]
            weights = sum(w.size for w in network.coefs_)
            stored = 2 * d + weights + sum(b.size for b in network.intercepts_)
            hidden = network.coefs_[0].shape[1]
            operations = d + weights + hidden + grades - 1
        else:
            trees = [e.tree_ for e in fitted.estimators_]
            splits = sum(int((t.children_left >= 0).sum()) for t in trees)
            leaves = sum(int((t.children_left < 0).sum()) for t in trees)
            stored = 2 * splits + leaves  # feature and limit of a split, grade of a leaf
            visited = fitted.decision_path(x)[0].sum() / len(x)
            operations = round(float(visited)) - len(trees) + grades - 1
        results[key] = {"stored_numbers": int(stored), "operations": int(operations)}
    return results
