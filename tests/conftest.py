from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tomato_grading.data import load_readings

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def readings() -> pd.DataFrame:
    return load_readings(ROOT)


@pytest.fixture(scope="session")
def results() -> dict[str, Any]:
    return json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
