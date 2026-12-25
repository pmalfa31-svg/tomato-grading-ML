"""Validation protocols. The unit of analysis is the fruit unless stated otherwise."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import (
    PredefinedSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
)

from tomato_grading.data import (
    DAY_1,
    DAY_2,
    GRADES,
    as_grades,
    estimate_dark_level,
    load_readings,
    subtract_dark_level,
    summarise,
)
from tomato_grading.models import MODEL_BY_KEY, MODELS, Model, ThresholdRule

FOLDS = 5
REPEATS = 20
BOOTSTRAP_SAMPLES = 10_000
Results = dict[str, Any]


def cross_validate(table: pd.DataFrame, model: Model, repeats: int = REPEATS) -> np.ndarray:
    """Return out-of-fold predictions, one row per repeat of stratified 5-fold CV."""
    x, y = table[list(model.features)].to_numpy(dtype=float), as_grades(table)
    return np.array(
        [
            cross_val_predict(
                model.build(), x, y, cv=StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
            )
            for seed in range(repeats)
        ]
    )


def blocked_folds(table: pd.DataFrame) -> np.ndarray:
    """Split every file into five consecutive blocks, so that neighbours stay together."""
    position = table.groupby("file").cumcount()
    size = table.groupby("file")["file"].transform("size")
    return (position * FOLDS // size).to_numpy(dtype=int)


def bootstrap_mean(values: np.ndarray, seed: int = 0) -> list[float]:
    """Return the 95 % percentile interval of a mean, resampling fruits."""
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(BOOTSTRAP_SAMPLES, len(values)))
    low, high = np.percentile(values[index].mean(axis=1), [2.5, 97.5])
    return [float(low), float(high)]


def clopper_pearson(successes: int, trials: int) -> list[float]:
    """Return the exact 95 % confidence interval of a proportion."""
    low = beta.ppf(0.025, successes, trials - successes + 1) if successes else 0.0
    high = beta.ppf(0.975, successes + 1, trials - successes) if successes < trials else 1.0
    return [float(low), float(high)]


def _score(y: np.ndarray, predictions: np.ndarray) -> Results:
    correct = (predictions == y).mean(axis=0)
    return {
        "accuracy": float(correct.mean()),
        "accuracy_ci": bootstrap_mean(correct),
        "balanced_accuracy": float(np.mean([balanced_accuracy_score(y, p) for p in predictions])),
        "within_one_grade": float((np.abs(predictions - y) <= 1).mean()),
        "quadratic_kappa": float(
            np.mean([cohen_kappa_score(y, p, weights="quadratic") for p in predictions])
        ),
    }


def compare_models(table: pd.DataFrame) -> Results:
    """Evaluate all models on the same folds and compare each one with the rule."""
    y = as_grades(table)
    x_folds = PredefinedSplit(blocked_folds(table))
    results: Results = {}
    reference: np.ndarray | None = None
    for model in MODELS:
        predictions = cross_validate(table, model)
        entry = _score(y, predictions)
        x = table[list(model.features)].to_numpy(dtype=float)
        blocked = cross_val_predict(model.build(), x, y, cv=x_folds)
        entry["blocked_accuracy"] = float((blocked == y).mean())
        correct = (predictions == y).mean(axis=0)
        if reference is None:
            reference = correct
        else:
            difference = correct - reference
            entry["difference_from_rule"] = float(difference.mean())
            entry["difference_from_rule_ci"] = bootstrap_mean(difference)
        if model.key == "rule":
            matrices = [
                confusion_matrix(y, p, labels=range(len(GRADES)), normalize="true")
                for p in predictions
            ]
            entry["confusion"] = np.mean(matrices, axis=0).tolist()
            entry["cut_accuracy"] = [
                float(((predictions >= cut) == (y >= cut)).mean()) for cut in range(1, len(GRADES))
            ]
        results[model.key] = entry
    return results


def compare_units(readings: pd.DataFrame) -> Results:
    """Measure the effect of treating every lane transit as an independent fruit.

    This reproduces the protocol of version 1 of the project: blank readings are kept and
    transits of one fruit may fall in both the training and the test folds.
    """
    model = MODEL_BY_KEY["rf_ratios"]
    accepted = readings[(readings["invalid"] == 0) & (readings["fruit_type"] == "standard")]
    transits = summarise(accepted, unit="transit")
    x, y = transits[list(model.features)].to_numpy(dtype=float), as_grades(transits)
    accuracy: dict[str, list[float]] = {"random": [], "grouped": []}
    for seed in range(REPEATS):
        random = StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(x, y)
        grouped = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(
            x, y, groups=transits["fruit"]
        )
        for name, folds in (("random", random), ("grouped", grouped)):
            p = cross_val_predict(model.build(), x, y, cv=list(folds))
            accuracy[name].append(float((p == y).mean()))
    return {
        "n_transits": len(transits),
        "n_fruits": int(transits["fruit"].nunique()),
        "random_folds_accuracy": float(np.mean(accuracy["random"])),
        "fruit_grouped_accuracy": float(np.mean(accuracy["grouped"])),
    }


def transfer_between_days(standard: pd.DataFrame, dark_level: int) -> Results:
    """Train on day 1 and test on day 2, with and without subtraction of the dark level."""
    versions = {
        "as_recorded": summarise(standard),
        "dark_subtracted": summarise(subtract_dark_level(standard, dark_level)),
    }
    results: Results = {"models": {}, "mean_redness_of_red_fruits": {}}
    for name, table in versions.items():
        red = table[table["grade"] == len(GRADES) - 1]
        results["mean_redness_of_red_fruits"][name] = {
            str(date): float(mean) for date, mean in red.groupby("date")["redness"].mean().items()
        }
    for model in MODELS[:4]:
        entry = {}
        for name, table in versions.items():
            train, test = table[table["date"] == DAY_1], table[table["date"] == DAY_2]
            columns = list(model.features)
            fitted = model.build().fit(train[columns].to_numpy(dtype=float), as_grades(train))
            y = as_grades(test)
            p = fitted.predict(test[columns].to_numpy(dtype=float))
            hits = int((p == y).sum())
            entry[name] = {
                "n_train": len(train),
                "n_test": len(y),
                "correct": hits,
                "ci": clopper_pearson(hits, len(y)),
                "within_one_grade": int((np.abs(p - y) <= 1).sum()),
                "true": y.tolist(),
                "predicted": [int(v) for v in p],
            }
        results["models"][model.key] = entry
    sweep = {}
    for level in range(0, 121, 10):
        table = summarise(subtract_dark_level(standard, level))
        test = table[table["date"] == DAY_2]
        p = fit_rule(table[table["date"] == DAY_1]).predict(test[["redness"]].to_numpy())
        sweep[str(level)] = int((p == as_grades(test)).sum())
    results["rule_correct_by_dark_level"] = sweep
    return results


def fit_rule(table: pd.DataFrame) -> ThresholdRule:
    """Fit the threshold rule on a table of fruits."""
    return ThresholdRule().fit(table[["redness"]].to_numpy(dtype=float), as_grades(table))


def describe(readings: pd.DataFrame, fruits: pd.DataFrame) -> Results:
    """Count readings, transits and fruits at every step."""
    accepted = readings[readings["invalid"] == 0]
    per_transit = accepted.groupby("transit")["blank"].agg(["all", "any"])
    counts = fruits.groupby(["date", "fruit_type", "grade"], dropna=False).size()
    ends = readings.groupby("fruit").agg(file=("file", "first"), start=("encoder", "first"))
    gaps = ends.groupby("file")["start"].diff().dropna() % (1 << 16)
    return {
        "readings": len(readings),
        "rejected_by_sensor": int((readings["invalid"] != 0).sum()),
        "accepted_but_blank": int(accepted["blank"].sum()),
        "usable_readings": int(readings["usable"].sum()),
        "lane_transits": int(readings["transit"].nunique()),
        "transits_with_accepted_reading": len(per_transit),
        "transits_accepted_but_all_blank": int(per_transit["all"].sum()),
        "fruits": len(fruits),
        "standard_fruits": int((fruits["fruit_type"] == "standard").sum()),
        "fruits_seen_by_several_lanes": int((fruits["n_lanes"] > 1).sum()),
        "smallest_distance_between_fruit_starts": int(gaps.min()),
        "fruits_by_group": [
            {
                "date": str(date),
                "fruit_type": str(kind),
                "grade": None if pd.isna(grade) else int(grade),
                "n": int(n),
            }
            for (date, kind, grade), n in counts.items()
        ],
    }


def run_study(root: Path) -> tuple[Results, pd.DataFrame, pd.DataFrame]:
    """Run the complete analysis and return the results, the readings and the fruit table."""
    readings = load_readings(root)
    usable = readings[readings["usable"]]
    fruits = summarise(usable)
    standard_readings = usable[usable["fruit_type"] == "standard"]
    standard = summarise(standard_readings)
    dark_level = estimate_dark_level(usable[usable["date"] == DAY_1])
    corrected = summarise(subtract_dark_level(standard_readings, dark_level))
    rules = {}
    for name, table in (("as_recorded", standard), ("dark_subtracted", corrected)):
        rule = fit_rule(table[table["date"] == DAY_1])
        rules[name] = {"grade_means": rule.means_.tolist(), "thresholds": rule.thresholds_.tolist()}
    results = {
        "dataset": describe(readings, fruits),
        "protocol": {"folds": FOLDS, "repeats": REPEATS, "bootstrap": BOOTSTRAP_SAMPLES},
        "models": compare_models(standard),
        "rule_with_dark_subtraction": _score(
            as_grades(corrected), cross_validate(corrected, MODEL_BY_KEY["rule"])
        ),
        "unit_of_analysis": compare_units(readings),
        "dark_level": dark_level,
        "day_transfer": transfer_between_days(standard_readings, dark_level),
        "rules_fitted_on_day_1": rules,
    }
    return results, readings, fruits
