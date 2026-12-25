"""The complete analysis, from the raw logs to the results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tomato_grading.data import (
    DAY_1,
    as_grades,
    estimate_dark_level,
    load_readings,
    subtract_dark_level,
    summarise,
)
from tomato_grading.diagnostics import (
    error_table,
    learning_curve,
    model_cost,
    robustness,
    summarise_errors,
)
from tomato_grading.evaluation import (
    BOOTSTRAP_SAMPLES,
    FOLDS,
    REPEATS,
    Results,
    compare_models,
    compare_units,
    cross_validate,
    describe,
    fit_rule,
    score,
    transfer_between_days,
)
from tomato_grading.models import MODEL_BY_KEY, MODELS


def run_study(root: Path) -> tuple[Results, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run the complete analysis and return the results, the readings, the fruits and
    the errors of every graded fruit."""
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
    predicted = {model.key: cross_validate(standard, model) for model in MODELS}
    errors = error_table(standard, predicted)
    results = {
        "dataset": describe(readings, fruits),
        "protocol": {"folds": FOLDS, "repeats": REPEATS, "bootstrap": BOOTSTRAP_SAMPLES},
        "models": compare_models(standard, predicted),
        "rule_with_dark_subtraction": score(
            as_grades(corrected), cross_validate(corrected, MODEL_BY_KEY["rule"])
        ),
        "unit_of_analysis": compare_units(readings),
        "dark_level": dark_level,
        "day_transfer": transfer_between_days(standard_readings, dark_level),
        "rules_fitted_on_day_1": rules,
        "learning_curve": learning_curve(standard),
        "errors": summarise_errors(errors),
        "robustness": robustness(standard_readings, dark_level),
        "model_cost": model_cost(standard),
    }
    return results, readings, fruits, errors
