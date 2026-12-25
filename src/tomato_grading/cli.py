"""Command line: ``tomato-grading run`` reproduces every number and figure."""

from __future__ import annotations

import argparse
import contextlib
import json
import tempfile
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from tomato_grading.data import (
    DAY_1,
    find_repo_root,
    load_readings,
    subtract_dark_level,
    summarise,
)
from tomato_grading.embedded import (
    compile_library,
    recorded_fruits,
    replay,
    write_parameters,
    write_recorded_fruits,
)
from tomato_grading.figures import draw_all
from tomato_grading.hmi.server import create_server
from tomato_grading.hmi.session import Session
from tomato_grading.report import update_readme, write_paper_numbers
from tomato_grading.study import run_study


def run(root: Path) -> None:
    """Run the study and update the results, the figures, the README and the C parameters."""
    with threadpool_limits(1):  # the matrices are too small to gain from several threads
        results, readings, fruits, errors = run_study(root)
    (root / "results").mkdir(exist_ok=True)
    text = json.dumps(results, indent=2, ensure_ascii=False)
    (root / "results" / "results.json").write_text(text + "\n", encoding="utf-8")
    errors.to_csv(
        root / "results" / "errors.csv", index=False, float_format="%.6g", lineterminator="\n"
    )
    (root / "data" / "processed").mkdir(exist_ok=True)
    fruits.to_csv(
        root / "data" / "processed" / "fruits.csv", index=False, float_format="%.6g",
        lineterminator="\n",
    )
    thresholds = results["rules_fitted_on_day_1"]["dark_subtracted"]["thresholds"]
    write_parameters(root, thresholds, results["dark_level"], DAY_1)
    corrected = summarise(subtract_dark_level(readings[readings["usable"]], results["dark_level"]))
    grades = np.searchsorted(thresholds, corrected["redness"], side="right").tolist()
    header = root / "firmware" / "esp32" / "main" / "recorded_fruits.h"
    write_recorded_fruits(header, recorded_fruits(readings), grades)
    draw_all(root, results, readings, fruits, errors)
    update_readme(root / "README.md", results)
    write_paper_numbers(root / "paper", results)
    rule = results["models"]["rule"]
    print(f"Fruits: {results['dataset']['fruits']}")
    print(f"Accuracy of the threshold rule: {rule['accuracy']:.3f}")
    print("Updated: results, figures, tables, and the generated parts of the C and PLC code")


def grade(root: Path) -> None:
    """Stream the recorded logs through the C grader and print one line per fruit."""
    readings = load_readings(root)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as build:
        library = compile_library(root / "embedded", Path(build))
        for file, log in readings[readings["fruit_type"] == "standard"].groupby("file"):
            print(file)
            print(replay(library, log).to_string(float_format="%.3f"))


def hmi(root: Path, port: int) -> None:
    """Serve the operator interface until it is interrupted."""
    results = json.loads((root / "results" / "results.json").read_text(encoding="utf-8"))
    thresholds = results["rules_fitted_on_day_1"]["dark_subtracted"]["thresholds"]
    fruits = recorded_fruits(load_readings(root))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as build:
        library = compile_library(root / "embedded", Path(build))
        server = create_server(Session(library, fruits, thresholds), port)
        print(f"Operator interface: http://127.0.0.1:{port} (stop with Ctrl+C)", flush=True)
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    """Entry point of the ``tomato-grading`` command."""
    parser = argparse.ArgumentParser(prog="tomato-grading", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="reproduce all results, figures and tables")
    commands.add_parser("grade", help="grade the recorded fruits with the C code")
    interface = commands.add_parser("hmi", help="open the operator interface")
    interface.add_argument("--port", type=int, default=8000)
    arguments = parser.parse_args(argv)
    root = find_repo_root()
    if arguments.command == "run":
        run(root)
    elif arguments.command == "grade":
        grade(root)
    else:
        hmi(root, arguments.port)
