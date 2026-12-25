from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tomato_grading.data import DAY_1, subtract_dark_level, summarise
from tomato_grading.embedded import (
    VALVE_DISTANCE,
    Sorter,
    belt_steps,
    compile_library,
    find_compiler,
    recorded_fruits,
    replay,
    write_parameters,
    write_recorded_fruits,
)

pytestmark = pytest.mark.skipif(find_compiler() is None, reason="no C compiler")


@pytest.fixture(scope="module")
def library(root: Path, tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    return compile_library(root / "embedded", tmp_path_factory.mktemp("build"))


def synthetic(encoders: list[int], red: int, green: int, invalid: int = 0) -> pd.DataFrame:
    n = len(encoders)
    return pd.DataFrame(
        {"file": ["x"] * n, "encoder": encoders, "ir1": 900, "ir2": 900, "green": green,
         "red": red, "blue": 150, "ir3": 900, "invalid": invalid}
    )


def test_c_code_agrees_with_python_on_every_fruit(
    library: ctypes.CDLL, readings: pd.DataFrame, results: dict[str, Any]
) -> None:
    corrected = subtract_dark_level(readings[readings["usable"]], results["dark_level"])
    expected = summarise(corrected)
    thresholds = results["rules_fitted_on_day_1"]["dark_subtracted"]["thresholds"]
    actual = replay(library, readings)
    assert len(actual) == len(expected) == 153
    np.testing.assert_allclose(actual["redness"], expected["redness"], atol=1e-6)
    np.testing.assert_array_equal(actual["n_readings"], expected["n_readings"])
    np.testing.assert_array_equal(
        actual["grade"], np.searchsorted(thresholds, expected["redness"], side="right")
    )


def test_c_code_joins_a_fruit_across_encoder_overflow(library: ctypes.CDLL) -> None:
    result = replay(library, synthetic([65530, 65533, 0, 3, 700], red=2000, green=200))
    assert result["n_readings"].tolist() == [4, 1]
    assert result["grade"].tolist() == [4, 4]


def test_c_code_ignores_rejected_fruit(library: ctypes.CDLL) -> None:
    assert replay(library, synthetic([10, 13], red=2000, green=200, invalid=4)).empty


def test_c_code_reports_undefined_index(library: ctypes.CDLL) -> None:
    assert replay(library, synthetic([10, 13], red=90, green=90))["grade"].tolist() == [-1]


def test_sorter_opens_the_valve_for_ejected_fruits_only(
    library: ctypes.CDLL, readings: pd.DataFrame
) -> None:
    fruits = recorded_fruits(readings)
    sorter = Sorter(library, {3, 4})
    start, pitch = 60_000, 400
    decisions, opened = [], []
    for encoder, reading in belt_steps(fruits, start, pitch):
        if (decision := sorter.update(encoder, reading)) is not None:
            decisions.append(decision)
        if sorter.valve_open and (not opened or opened[-1] != encoder):
            opened.append(encoder)
    assert [d.grade for d in decisions] == replay(library, readings)["grade"].tolist()
    expected = [
        (start + i * pitch + VALVE_DISTANCE + step) % 65536
        for i, (fruit, decision) in enumerate(zip(fruits, decisions, strict=True))
        if decision.grade not in (3, 4)
        for step in range(fruit.length + 1)
    ]
    assert opened == expected
    assert sorter.counters["missed"] == 0


def test_sorter_counts_a_fruit_that_reaches_the_valve_too_early(library: ctypes.CDLL) -> None:
    sorter = Sorter(library, set(), distance=5)
    sorter.update(100, (900, 900, 200, 2000, 150, 900, 0))
    for encoder in range(101, 130):
        sorter.update(encoder)
        assert not sorter.valve_open
    assert sorter.counters == {"kept": 0, "ejected": 0, "missed": 1}


def test_ungraded_fruit_is_ejected(library: ctypes.CDLL) -> None:
    sorter = Sorter(library, {0, 1, 2, 3, 4})
    sorter.update(100, (1, 1, 1, 1, 1, 1, 0))
    decisions = [d for e in range(101, 130) if (d := sorter.update(e)) is not None]
    assert [(d.grade, d.eject) for d in decisions] == [(-1, True)]


def test_generated_files_are_up_to_date(
    root: Path, tmp_path: Path, readings: pd.DataFrame, library: ctypes.CDLL,
    results: dict[str, Any],
) -> None:
    (tmp_path / "embedded").mkdir()
    (tmp_path / "plc").mkdir()
    source = Path("plc") / "TomatoSorter.st"
    header = Path("embedded") / "tomato_grader_params.h"
    stored = (root / source).read_text(encoding="utf-8")
    (tmp_path / source).write_text(stored, encoding="utf-8")
    thresholds = results["rules_fitted_on_day_1"]["dark_subtracted"]["thresholds"]
    write_parameters(tmp_path, thresholds, results["dark_level"], DAY_1)
    assert (tmp_path / source).read_text(encoding="utf-8") == stored
    assert (tmp_path / header).read_text(encoding="utf-8") == (root / header).read_text(
        encoding="utf-8"
    )
    grades = replay(library, readings)["grade"].tolist()
    write_recorded_fruits(tmp_path / "fruits.h", recorded_fruits(readings), grades)
    firmware = root / "firmware" / "esp32" / "main" / "recorded_fruits.h"
    assert (tmp_path / "fruits.h").read_text(encoding="utf-8") == firmware.read_text(
        encoding="utf-8"
    )
