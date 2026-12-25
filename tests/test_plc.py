"""The Structured Text block must behave like the C code at every encoder step.

The block is compiled with matiec (https://github.com/beremiz/matiec), an IEC 61131-3 compiler.
Set MATIEC_DIR to its folder to run these tests.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tomato_grading.embedded import (
    VALVE_DISTANCE,
    Sorter,
    belt_steps,
    compile_library,
    find_compiler,
    recorded_fruits,
)

Step = tuple[int, tuple[int, ...] | None]


@pytest.fixture(scope="module")
def library(root: Path, tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    if find_compiler() is None:
        pytest.skip("no C compiler")
    return compile_library(root / "embedded", tmp_path_factory.mktemp("c"))


@pytest.fixture(scope="module")
def plc(root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    if "MATIEC_DIR" not in os.environ:
        pytest.skip("MATIEC_DIR is not set")
    matiec = Path(os.environ["MATIEC_DIR"])
    build = tmp_path_factory.mktemp("st")
    subprocess.run(
        [matiec / "iec2c", "-I", matiec / "lib", "-T", build, root / "plc" / "TomatoSorter.st"],
        check=True, capture_output=True,
    )
    program = build / "harness"
    subprocess.run(
        ["cc", "-w", "-I", matiec / "lib" / "C", "-I", build,
         root / "tests" / "plc" / "harness.c", "-o", program, "-lm"],
        check=True, capture_output=True,
    )
    return program


def run_plc(program: Path, steps: Sequence[Step], keep: set[int]) -> list[list[float]]:
    lines = [
        f"{encoder} {int(reading is not None)} {' '.join(map(str, reading or (0,) * 7))}"
        for encoder, reading in steps
    ]
    flags = [str(int(g in keep)) for g in range(5)]
    done = subprocess.run(
        [program, str(VALVE_DISTANCE), *flags],
        input="\n".join(lines), capture_output=True, text=True, check=True,
    )
    return [[float(v) for v in line.split()] for line in done.stdout.splitlines()]


def assert_same_behaviour(
    library: ctypes.CDLL, program: Path, steps: Sequence[Step], keep: set[int]
) -> int:
    sorter = Sorter(library, keep)
    output = run_plc(program, steps, keep)
    assert len(output) == len(steps)
    decisions = 0
    for (encoder, reading), row in zip(steps, output, strict=True):
        valve, decided, grade, redness, eject, *counters = row
        decision = sorter.update(encoder, reading)
        assert bool(valve) == sorter.valve_open
        assert bool(decided) == (decision is not None)
        assert counters == list(sorter.counters.values())
        if decision is not None:
            decisions += 1
            assert (grade, bool(eject)) == (decision.grade, decision.eject)
            assert redness == pytest.approx(decision.redness, abs=1e-6)
    return decisions


@pytest.mark.parametrize("keep", [{3, 4}, {0}, {1, 2, 3}, set()])
def test_recorded_fruits(
    library: ctypes.CDLL, plc: Path, readings: pd.DataFrame, keep: set[int]
) -> None:
    steps = list(belt_steps(recorded_fruits(readings), start=60_000))
    assert assert_same_behaviour(library, plc, steps, keep) == 153


def test_random_readings_and_close_fruits(library: ctypes.CDLL, plc: Path) -> None:
    rng = np.random.default_rng(0)
    steps: list[Step] = []
    encoder = 65_000
    for _ in range(400):
        for _ in range(rng.integers(1, 15)):
            bands = rng.choice([1, 90, 150, 3000, 16383], size=6)
            reading = (*(int(b) for b in bands), int(rng.choice([0, 0, 0, 4])))
            steps.append((encoder % 65536, reading))
            encoder += int(rng.integers(0, 4))
        for _ in range(rng.integers(1, 40)):
            encoder += 1
            steps.append((encoder % 65536, None))
    assert assert_same_behaviour(library, plc, steps, {3, 4}) > 100
