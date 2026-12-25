from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tomato_grading.data import (
    _segment_fruits,
    _signed_difference,
    redness_index,
    subtract_dark_level,
    summarise,
)


def log(encoders: list[int], file: str = "a") -> pd.DataFrame:
    return pd.DataFrame({"file": file, "encoder": encoders})


def test_signed_difference_wraps_around() -> None:
    assert _signed_difference(5, 65530) == 11
    assert _signed_difference(65530, 5) == -11
    assert _signed_difference(700, 100) == 600


def test_lanes_at_the_same_position_are_one_fruit() -> None:
    assert _segment_fruits(log([1000, 1003, 1006, 997, 1000, 1003])) == [0] * 6


def test_distant_readings_are_different_fruits() -> None:
    assert _segment_fruits(log([1000, 1003, 1700, 1703, 1697])) == [0, 0, 1, 1, 1]


def test_fruit_across_encoder_overflow() -> None:
    assert _segment_fruits(log([65530, 65533, 0, 3, 65531, 900])) == [0, 0, 0, 0, 0, 1]


def test_new_file_starts_new_fruit() -> None:
    both = pd.concat([log([10, 13]), log([10, 13], "b")], ignore_index=True)
    assert _segment_fruits(both) == [0, 0, 1, 1]


def test_fruit_count_does_not_depend_on_the_gap(
    readings: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    for gap in (30, 300, 550):
        monkeypatch.setattr("tomato_grading.data.FRUIT_GAP", gap)
        assert _segment_fruits(readings) == readings["fruit"].tolist()


def test_every_transit_belongs_to_one_fruit(readings: pd.DataFrame) -> None:
    assert (readings.groupby("transit")["fruit"].nunique() == 1).all()
    assert (readings.groupby("transit").size() == readings.groupby("transit")["n_slices"].first()
            ).all()


def test_blank_readings_are_not_usable(readings: pd.DataFrame) -> None:
    usable = readings[readings["usable"]]
    assert usable[["ir1", "ir2", "green", "red", "blue", "ir3"]].min().min() > 1
    assert (usable["invalid"] == 0).all()


def test_redness_is_independent_of_gain() -> None:
    assert redness_index(3000, 1000) == pytest.approx(0.5)
    assert redness_index(6000, 2000) == pytest.approx(0.5)


def test_dark_level_is_removed_exactly(readings: pd.DataFrame) -> None:
    red = readings[readings["usable"] & (readings["grade"] == 4).fillna(False)]
    shifted = red.copy()
    shifted[["red", "green", "blue"]] += 50
    expected = summarise(red)["redness"]
    corrected = summarise(subtract_dark_level(shifted, 50))["redness"]
    np.testing.assert_allclose(corrected, expected)
    assert (summarise(shifted)["redness"] < expected).all()
