"""Export of the threshold rule to C and Structured Text, and access to the compiled C code."""

from __future__ import annotations

import ctypes
import importlib.util
import re
import shutil
import subprocess
import sys
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from tomato_grading.data import BANDS, FRUIT_GAP, GRADES, _signed_difference

C_SOURCES = ("tomato_grader.c", "tomato_sorter.c")
C_FLAGS = ("-std=c99", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Werror")
END_GAP = 12
"""Encoder counts without readings after which a fruit has left the sensor.

Readings of a fruit are 3 counts apart when they are ordered in time.
"""
MAX_READINGS = 30_000
VALVE_DISTANCE = 200
"""Example distance between sensor and valve; it depends on the machine."""


def write_parameters(root: Path, thresholds: Sequence[float], dark_level: int, day: str) -> None:
    """Write the fitted parameters into the C header and into the Structured Text source."""
    values = [f"{float(np.float32(t)):.9g}" for t in thresholds]
    header = f"""/* Written by `tomato-grading run`; do not edit.
 * Fitted on the fruits of {day}. */
#ifndef TOMATO_GRADER_PARAMS_H
#define TOMATO_GRADER_PARAMS_H

#define TG_FRUIT_GAP {FRUIT_GAP}
#define TG_END_GAP {END_GAP}
#define TG_MAX_READINGS {MAX_READINGS}u
#define TG_DARK_LEVEL {dark_level}
#define TG_THRESHOLD_COUNT {len(values)}

static const float TG_THRESHOLDS[TG_THRESHOLD_COUNT] = {{{", ".join(f"{v}f" for v in values)}}};

#endif
"""
    path = root / "embedded" / "tomato_grader_params.h"
    path.write_text(header, encoding="utf-8")

    lines = [
        f"EndGap : DINT := {END_GAP};",
        f"MaxReadings : DINT := {MAX_READINGS};",
        f"DarkLevel : DINT := {dark_level};",
        *[f"Threshold{i} : REAL := {v};" for i, v in enumerate(values, start=1)],
    ]
    source = root / "plc" / "TomatoSorter.st"
    text, found = re.subn(
        r"(\(\* parameters: .*?\*\)\n).*?( *\(\* end of parameters \*\))",
        lambda m: m[1] + "".join(f"    {line}\n" for line in lines) + m[2],
        source.read_text(encoding="utf-8"),
        flags=re.DOTALL,
    )
    if found != 1:
        raise ValueError("parameter block not found in TomatoSorter.st")
    source.write_text(text, encoding="utf-8")


class _Reading(ctypes.Structure):
    _fields_ = [
        ("encoder", ctypes.c_uint16),
        *[(band, ctypes.c_uint16) for band in BANDS],
        ("invalid", ctypes.c_uint8),
    ]


class _Fruit(ctypes.Structure):
    _fields_ = [
        ("sum_red", ctypes.c_uint32),
        ("sum_green", ctypes.c_uint32),
        ("count", ctypes.c_uint16),
        ("low", ctypes.c_uint16),
        ("high", ctypes.c_uint16),
        ("active", ctypes.c_uint8),
    ]


class _Result(ctypes.Structure):
    _fields_ = [
        ("grade", ctypes.c_int8),
        ("redness", ctypes.c_float),
        ("count", ctypes.c_uint16),
    ]


class _Recipe(ctypes.Structure):
    _fields_ = [("keep_mask", ctypes.c_uint8), ("valve_distance", ctypes.c_uint16)]


class _Decision(ctypes.Structure):
    _fields_ = [
        ("grade", ctypes.c_int8),
        ("redness", ctypes.c_float),
        ("count", ctypes.c_uint16),
        ("eject", ctypes.c_uint8),
        ("valve_from", ctypes.c_uint16),
        ("valve_to", ctypes.c_uint16),
    ]


class _Sorter(ctypes.Structure):
    _fields_ = [
        ("recipe", _Recipe),
        ("fruit", _Fruit),
        ("queue_from", ctypes.c_uint16 * 8),
        ("queue_to", ctypes.c_uint16 * 8),
        ("queued", ctypes.c_uint8),
        ("valve_open", ctypes.c_uint8),
        ("kept", ctypes.c_uint32),
        ("ejected", ctypes.c_uint32),
        ("missed", ctypes.c_uint32),
    ]


def find_compiler() -> list[str] | None:
    """Return the command of a C compiler: one on the PATH, or the ``ziglang`` package."""
    for name in ("cc", "gcc", "clang"):
        if path := shutil.which(name):
            return [path]
    if importlib.util.find_spec("ziglang"):
        return [sys.executable, "-m", "ziglang", "cc"]
    return None


def compile_library(source_dir: Path, build_dir: Path) -> ctypes.CDLL:
    """Compile the C code with strict warnings and load it."""
    compiler = find_compiler()
    if compiler is None:
        raise RuntimeError("no C compiler found; install one or run: pip install ziglang")
    windows = sys.platform == "win32"
    library = build_dir / ("tomato_sorter.dll" if windows else "libtomato_sorter.so")
    flags = [*C_FLAGS, "-shared", *([] if windows else ["-fPIC"])]
    sources = [str(source_dir / name) for name in C_SOURCES]
    subprocess.run(
        [*compiler, *flags, *sources, "-o", str(library)],
        check=True, capture_output=True, text=True,
    )
    return ctypes.CDLL(str(library.resolve()))


def _to_reading(row: Sequence[int]) -> _Reading:
    return _Reading(*(int(value) for value in row))


def replay(library: ctypes.CDLL, readings: pd.DataFrame) -> pd.DataFrame:
    """Stream readings in the order of the logs through the grader, one result per fruit."""
    results = []
    out = _Result()
    for _, log in readings.groupby("file", sort=False):
        fruit = _Fruit()
        for row in log[["encoder", *BANDS, "invalid"]].itertuples(index=False):
            reading = _to_reading(row)
            if library.tg_push(ctypes.byref(fruit), ctypes.byref(reading), ctypes.byref(out)):
                results.append((out.grade, out.redness, out.count))
        if library.tg_finish(ctypes.byref(fruit), ctypes.byref(out)):
            results.append((out.grade, out.redness, out.count))
    return pd.DataFrame(results, columns=["grade", "redness", "n_readings"])


@dataclass(frozen=True)
class RecordedFruit:
    """Readings of one fruit in the order in which a running belt would deliver them."""

    file: str
    fruit_type: str
    assigned_grade: int | None
    length: int
    readings: tuple[tuple[int, ...], ...]
    """Position from the start of the fruit, six bands, validity flag."""


def recorded_fruits(readings: pd.DataFrame) -> list[RecordedFruit]:
    """Return every recorded fruit with its readings sorted by position."""
    fruits = []
    for _, rows in readings.groupby("fruit"):
        first = int(rows["encoder"].iloc[0])
        offsets = [_signed_difference(int(e), first) for e in rows["encoder"]]
        start = min(offsets)
        table = rows[[*BANDS, "invalid"]].to_numpy(dtype=int).tolist()
        ordered = sorted(
            ((offset - start, *values) for offset, values in zip(offsets, table, strict=True)),
            key=lambda reading: reading[0],
        )
        grade = rows["grade"].iloc[0]
        fruits.append(
            RecordedFruit(
                file=str(rows["file"].iloc[0]),
                fruit_type=str(rows["fruit_type"].iloc[0]),
                assigned_grade=None if pd.isna(grade) else int(grade),
                length=ordered[-1][0],
                readings=tuple(ordered),
            )
        )
    return fruits


@dataclass(frozen=True)
class Decision:
    """Outcome for one fruit."""

    grade: int
    redness: float
    n_readings: int
    eject: bool
    valve_from: int
    valve_to: int


class Sorter:
    """The compiled sorting logic, driven one encoder step at a time."""

    def __init__(
        self, library: ctypes.CDLL, keep: Collection[int], distance: int = VALVE_DISTANCE
    ) -> None:
        library.tg_sorter_init.argtypes = [ctypes.POINTER(_Sorter), _Recipe]
        library.tg_sorter_init.restype = None
        library.tg_sorter_update.argtypes = [
            ctypes.POINTER(_Sorter), ctypes.c_uint16, ctypes.POINTER(_Reading),
            ctypes.POINTER(_Decision),
        ]
        self._library = library
        self._state = _Sorter()
        library.tg_sorter_init(ctypes.byref(self._state), _Recipe(self._mask(keep), distance))

    @staticmethod
    def _mask(keep: Collection[int]) -> int:
        if not set(keep) <= set(range(len(GRADES))):
            raise ValueError("grades must be between 0 and 4")
        return sum(1 << grade for grade in set(keep))

    def set_accepted_grades(self, keep: Collection[int]) -> None:
        """Change the grades that stay on the belt; fruits already decided are not affected."""
        self._state.recipe.keep_mask = self._mask(keep)

    def reset_counters(self) -> None:
        """Set the counters to zero without affecting fruits on their way to the valve."""
        self._state.kept = self._state.ejected = self._state.missed = 0

    def update(self, encoder: int, reading: Sequence[int] | None = None) -> Decision | None:
        """Advance to ``encoder``, optionally with one reading (six bands and flag)."""
        out = _Decision()
        data = None if reading is None else ctypes.byref(_to_reading((encoder, *reading)))
        if not self._library.tg_sorter_update(
            ctypes.byref(self._state), encoder, data, ctypes.byref(out)
        ):
            return None
        return Decision(
            out.grade, out.redness, out.count, bool(out.eject), out.valve_from, out.valve_to
        )

    @property
    def valve_open(self) -> bool:
        """Whether the valve is open at the current encoder step."""
        return bool(self._state.valve_open)

    @property
    def counters(self) -> dict[str, int]:
        """Number of fruits kept, ejected and missed."""
        return {name: int(getattr(self._state, name)) for name in ("kept", "ejected", "missed")}


def belt_steps(
    fruits: Sequence[RecordedFruit], start: int = 0, pitch: int = 400
) -> Iterator[tuple[int, tuple[int, ...] | None]]:
    """Yield (encoder, reading or None) for fruits that pass at a fixed distance."""
    for index, fruit in enumerate(fruits):
        by_position: dict[int, list[tuple[int, ...]]] = {}
        for position, *values in fruit.readings:
            by_position.setdefault(position, []).append(tuple(values))
        for step in range(pitch):
            encoder = (start + index * pitch + step) % 65536
            taken = by_position.get(step)
            if taken is None:
                yield encoder, None
            else:
                yield from ((encoder, values) for values in taken)


def write_recorded_fruits(path: Path, fruits: Sequence[RecordedFruit], grades: Sequence[int]
                          ) -> None:
    """Write all fruits, with the grade expected from the Python analysis, as a C header."""
    rows, table, first = [], [], 0
    for fruit, grade in zip(fruits, grades, strict=True):
        rows += [f"    {{{', '.join(map(str, reading))}}}," for reading in fruit.readings]
        table.append(f"    {{{first}, {len(fruit.readings)}, {grade}}},")
        first += len(fruit.readings)
    newline = "\n"
    path.write_text(
        f"""/* Written by `tomato-grading run`; do not edit. Readings of all recorded fruits. */
#ifndef RECORDED_FRUITS_H
#define RECORDED_FRUITS_H

#include <stdint.h>

typedef struct {{
    uint8_t position; /* encoder counts from the start of the fruit */
    uint16_t ir1, ir2, green, red, blue, ir3;
    uint8_t invalid;
}} recorded_reading;

typedef struct {{
    uint16_t first;
    uint8_t count;
    int8_t grade; /* result of the Python analysis */
}} recorded_fruit;

#define RECORDED_FRUITS {len(table)}

static const recorded_reading READINGS[{first}] = {{
{newline.join(rows)}
}};

static const recorded_fruit FRUITS[RECORDED_FRUITS] = {{
{newline.join(table)}
}};

#endif
""",
        encoding="utf-8",
    )
