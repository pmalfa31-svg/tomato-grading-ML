from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from tomato_grading.data import DAY_1, estimate_dark_level, subtract_dark_level, summarise
from tomato_grading.evaluation import (
    blocked_folds,
    bootstrap_mean,
    clopper_pearson,
    cross_validate,
    describe,
    fit_rule,
)
from tomato_grading.models import MODEL_BY_KEY, ThresholdRule


@pytest.fixture(scope="module")
def standard(readings: pd.DataFrame) -> pd.DataFrame:
    return summarise(readings[readings["usable"] & (readings["fruit_type"] == "standard")])


def test_rule_puts_thresholds_between_grade_means() -> None:
    rule = ThresholdRule().fit([[0.0], [0.2], [1.0], [1.2], [3.1]], [0, 0, 1, 1, 2])
    np.testing.assert_allclose(rule.thresholds_, [0.6, 2.1])
    assert rule.predict([[0.59], [0.61], [5.0]]).tolist() == [0, 1, 2]


def test_rule_rejects_unordered_grades() -> None:
    with pytest.raises(ValueError, match="increase"):
        ThresholdRule().fit([[1.0], [0.0]], [0, 1])


def test_exact_interval() -> None:
    low, high = clopper_pearson(10, 10)
    assert low == pytest.approx(0.025 ** (1 / 10))
    assert high == 1.0
    assert clopper_pearson(0, 10)[0] == 0.0


def test_bootstrap_interval_contains_the_mean() -> None:
    values = np.repeat([0.0, 1.0], [20, 80])
    low, high = bootstrap_mean(values)
    assert 0.70 < low < 0.8 < high < 0.90


def test_blocks_are_consecutive(standard: pd.DataFrame) -> None:
    folds = blocked_folds(standard)
    assert set(folds) == set(range(5))
    for _, block in pd.Series(folds).groupby(standard["file"].to_numpy()):
        assert block.is_monotonic_increasing


def test_stored_results_match_the_data(
    readings: pd.DataFrame, standard: pd.DataFrame, results: dict[str, Any]
) -> None:
    fruits = summarise(readings[readings["usable"]])
    assert describe(readings, fruits) == results["dataset"]
    predictions = cross_validate(standard, MODEL_BY_KEY["rule"])
    accuracy = (predictions == standard["grade"].to_numpy(dtype=int)).mean()
    assert accuracy == pytest.approx(results["models"]["rule"]["accuracy"])


def test_stored_thresholds_match_the_data(readings: pd.DataFrame, results: dict[str, Any]) -> None:
    day1 = readings[readings["usable"] & (readings["date"] == DAY_1)]
    level = estimate_dark_level(day1)
    assert level == results["dark_level"]
    rule = fit_rule(summarise(subtract_dark_level(day1, level)))
    stored = results["rules_fitted_on_day_1"]["dark_subtracted"]["thresholds"]
    np.testing.assert_allclose(rule.thresholds_, stored)
