from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from tomato_grading.data import as_grades, subtract_dark_level, summarise
from tomato_grading.diagnostics import _disturb, model_cost
from tomato_grading.models import MODEL_BY_KEY, OrdinalRegression


@pytest.fixture(scope="module")
def standard_readings(readings: pd.DataFrame) -> pd.DataFrame:
    return readings[readings["usable"] & (readings["fruit_type"] == "standard")]


def test_ordinal_regression_gradient() -> None:
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(40, 3)), np.arange(40) % 5
    model, p = OrdinalRegression(), rng.normal(size=7) * 0.3
    error = check_grad(lambda q: model._loss(q, x, y)[0], lambda q: model._loss(q, x, y)[1], p)
    assert error < 1e-4


def test_ordinal_regression_orders_the_grades() -> None:
    x = np.linspace(-3, 3, 100)[:, None]
    y = np.repeat(range(5), 20)
    model = OrdinalRegression(penalty=0.01).fit(x, y)
    assert np.all(np.diff(model.cuts_) > 0)
    assert (model.predict(x) == y).mean() > 0.95


def test_weaker_light_does_not_change_the_corrected_index(standard_readings: pd.DataFrame) -> None:
    weaker = _disturb(standard_readings, "light_minus_40_percent", 102)
    before = summarise(subtract_dark_level(standard_readings, 102))["redness"]
    after = summarise(subtract_dark_level(weaker, 102))["redness"]
    np.testing.assert_allclose(before, after, atol=0.01)


def test_half_of_the_readings_keeps_every_fruit(standard_readings: pd.DataFrame) -> None:
    half = _disturb(standard_readings, "half_of_the_readings", 102)
    assert half["fruit"].nunique() == standard_readings["fruit"].nunique()
    assert len(half) < 0.6 * len(standard_readings)


def test_stored_errors_and_cost(
    root: Any, standard_readings: pd.DataFrame, results: dict[str, Any]
) -> None:
    errors = pd.read_csv(root / "results" / "errors.csv")
    assert (errors["error_rule"] > 0.5).sum() == results["errors"]["usually_wrong"]
    accuracy = 1 - errors["error_rule"].mean()
    assert accuracy == pytest.approx(results["models"]["rule"]["accuracy"], abs=1e-6)
    standard = summarise(standard_readings)
    network = MODEL_BY_KEY["network"]
    fitted = network.build().fit(standard[list(network.features)], as_grades(standard))
    size = sum(w.size for w in (*fitted[-1].coefs_, *fitted[-1].intercepts_)) + 24
    assert results["model_cost"]["network"]["stored_numbers"] == size
    assert model_cost(standard)["rule"] == results["model_cost"]["rule"]
