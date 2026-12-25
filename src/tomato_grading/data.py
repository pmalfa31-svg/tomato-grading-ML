"""Loading, validation and segmentation of the raw sensor logs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

GRADES: tuple[str, ...] = ("Green", "Yellow-green", "Orange-yellow", "Red-orange", "Red")
BANDS: tuple[str, ...] = ("ir1", "ir2", "green", "red", "blue", "ir3")
DAY_1 = "2026-07-09"
DAY_2 = "2026-07-10"

ENCODER_MODULUS = 1 << 16
FRUIT_GAP = 100
"""Encoder counts without readings that separate two fruits.

Readings of one fruit overlap or lie a few counts apart, whereas consecutive fruits are
more than 600 counts apart, so the result does not depend on the exact value.
"""


def find_repo_root(start: Path | None = None) -> Path:
    """Return the closest directory that contains the data manifest."""
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "data" / "manifest.csv").is_file():
            return candidate
    raise FileNotFoundError(f"data/manifest.csv not found in {here} or its parents")


def load_readings(root: Path) -> pd.DataFrame:
    """Load every log listed in the manifest and check it against ``data/columns.csv``."""
    columns = pd.read_csv(root / "data" / "columns.csv")
    manifest = pd.read_csv(root / "data" / "manifest.csv", dtype={"grade": "Int64"})
    logs = []
    for entry in manifest.itertuples():
        log = pd.read_csv(root / "data" / str(entry.path), sep=";", header=None)
        if log.shape[1] != len(columns):
            raise ValueError(f"{entry.path}: expected {len(columns)} columns, got {log.shape[1]}")
        log.columns = pd.Index(columns["name"])
        for column in columns.itertuples():
            values = log[column.name]
            if not pd.api.types.is_integer_dtype(values):
                raise ValueError(f"{entry.path}: column {column.name} is not integer")
            if not values.between(column.min, column.max).all():
                raise ValueError(f"{entry.path}: column {column.name} is out of range")
        log.insert(0, "file", str(entry.path))
        log.insert(1, "date", str(entry.date))
        log.insert(2, "fruit_type", str(entry.fruit_type))
        log.insert(3, "grade", entry.grade)
        logs.append(log)
    readings = pd.concat(logs, ignore_index=True)
    new_transit = (readings["slice"] == 1) | (readings["file"] != readings["file"].shift())
    readings["transit"] = new_transit.cumsum() - 1
    readings["fruit"] = _segment_fruits(readings)
    readings["blank"] = (readings[list(BANDS)] <= 1).all(axis=1)
    readings["usable"] = (readings["invalid"] == 0) & ~readings["blank"]
    return readings


def _signed_difference(a: int, b: int) -> int:
    """Return ``a - b`` on the 16-bit encoder circle, in [-32768, 32767]."""
    half = ENCODER_MODULUS // 2
    return (a - b + half) % ENCODER_MODULUS - half


def _segment_fruits(readings: pd.DataFrame) -> list[int]:
    """Assign readings from all lanes to fruits by their position along the belt."""
    fruit, low, high = -1, 0, 0
    previous_file = None
    labels = []
    for file, encoder in zip(readings["file"], readings["encoder"], strict=True):
        after = _signed_difference(encoder, high)
        before = _signed_difference(low, encoder)
        if file != previous_file or after > FRUIT_GAP or before > FRUIT_GAP:
            fruit += 1
            low = high = encoder
        else:
            high = encoder if after > 0 else high
            low = encoder if before > 0 else low
        previous_file = file
        labels.append(fruit)
    return labels


def redness_index(red: float, green: float) -> float:
    """Return (sum R - sum G) / (sum R + sum G)."""
    return (red - green) / (red + green)


def summarise(readings: pd.DataFrame, unit: str = "fruit") -> pd.DataFrame:
    """Compute one row of features per ``unit`` (``fruit`` or ``transit``).

    The caller chooses the readings; pass only ``usable`` ones for the main analysis.
    """
    r = readings
    visible = (r["red"] + r["green"] + r["blue"]).astype(float)
    ratios = pd.DataFrame(
        {
            "red_share": r["red"] / visible,
            "green_share": r["green"] / visible,
            "red_green": (r["red"] - r["green"]) / (r["red"] + r["green"]),
            "ir1_red": (r["ir1"] - r["red"]) / (r["ir1"] + r["red"]),
            "ir1_ir2": r["ir1"] / r["ir2"],
            "ir3_ir2": r["ir3"] / r["ir2"],
        }
    )
    key = r[unit]
    grouped = r.groupby(key)
    table = grouped[["file", "date", "fruit_type", "grade", "fruit"]].first()
    table["n_readings"] = grouped.size()
    table["n_lanes"] = grouped["lane"].nunique()
    table["max_transit_length"] = grouped["transit_length"].max()
    red, green = grouped["red"].sum(), grouped["green"].sum()
    table["redness"] = redness_index(red, green)
    for name in ratios:
        table[f"{name}_mean"] = ratios[name].groupby(key).mean()
        table[f"{name}_sd"] = ratios[name].groupby(key).std().fillna(0.0)
    for band in BANDS:
        table[f"{band}_mean"] = grouped[band].mean()
    return table.reset_index(drop=True)


def estimate_dark_level(readings: pd.DataFrame) -> int:
    """Return the lowest blue reading among the given usable readings.

    Ripe tomatoes reflect almost no blue light, so the darkest blue readings approach the
    signal that the sensor reports without light. Grades are not used.
    """
    return int(readings["blue"].min())


def subtract_dark_level(readings: pd.DataFrame, level: float) -> pd.DataFrame:
    """Return a copy with ``level`` counts removed from the red, green and blue channels."""
    corrected = readings.copy()
    visible = ["red", "green", "blue"]
    corrected[visible] = (corrected[visible] - level).clip(lower=1)
    return corrected


def as_grades(table: pd.DataFrame) -> np.ndarray:
    """Return the grade column as plain integers."""
    return table["grade"].to_numpy(dtype=int)
