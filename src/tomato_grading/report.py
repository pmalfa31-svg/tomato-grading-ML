"""Tables of the README, generated from the results file."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from tomato_grading.data import DAY_1, GRADES
from tomato_grading.models import MODEL_BY_KEY


def _percent(value: float) -> str:
    return f"{100 * value:.1f}"


def _interval(bounds: list[float], digits: int = 1) -> str:
    low, high = (f"{100 * b:.{digits}f}".replace("-", "−") for b in bounds)
    return f"{low} to {high}"


def dataset_table(results: dict[str, Any]) -> str:
    """Return the number of fruits per grade and day."""
    groups = results["dataset"]["fruits_by_group"]
    lines = ["| Type | Day 1 (9 July) | Day 2 (10 July) |", "| :--- | ---: | ---: |"]

    def count(first_day: bool, **match: Any) -> str:
        found = [
            g["n"]
            for g in groups
            if (g["date"] == DAY_1) is first_day and all(g[k] == v for k, v in match.items())
        ]
        return str(sum(found)) if found else "–"

    rows = [(f"Grade {i}: {g.lower()}", {"grade": i}) for i, g in enumerate(GRADES)]
    lines += [f"| {name} | {count(True, **m)} | {count(False, **m)} |" for name, m in rows]
    cherry = sum(g["n"] for g in groups if g["fruit_type"] != "standard")
    lines.append(f"| Cherry tomatoes (three cultivars, not graded) | – | {cherry} |")
    return "\n".join(lines)


def models_table(results: dict[str, Any]) -> str:
    """Return the cross-validated comparison of the models."""
    lines = [
        "| Model | Accuracy, % (95% CI) | Balanced accuracy, % | Within one grade, % "
        "| Weighted κ | Accuracy, blocked folds, % |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for key, entry in results["models"].items():
        lines.append(
            f"| {MODEL_BY_KEY[key].label} "
            f"| {_percent(entry['accuracy'])} ({_interval(entry['accuracy_ci'])}) "
            f"| {_percent(entry['balanced_accuracy'])} "
            f"| {_percent(entry['within_one_grade'])} "
            f"| {entry['quadratic_kappa']:.2f} "
            f"| {_percent(entry['blocked_accuracy'])} |"
        )
    return "\n".join(lines)


def transfer_table(results: dict[str, Any]) -> str:
    """Return the number of day-2 fruits graded correctly by models trained on day 1."""
    lines = [
        "| Model trained on day 1 | Correct on day 2, as recorded "
        "| Correct on day 2, dark level subtracted |",
        "| :--- | ---: | ---: |",
    ]
    for key, entry in results["day_transfer"]["models"].items():
        cells = [
            f"{e['correct']} of {e['n_test']}"
            for e in (entry["as_recorded"], entry["dark_subtracted"])
        ]
        lines.append(f"| {MODEL_BY_KEY[key].label} | {cells[0]} | {cells[1]} |")
    return "\n".join(lines)


def cost_table(results: dict[str, Any]) -> str:
    """Return the size of every model and the work needed to grade one fruit."""
    lines = ["| Model | Stored numbers | Operations per fruit |", "| :--- | ---: | ---: |"]
    for key, entry in results["model_cost"].items():
        lines.append(
            f"| {MODEL_BY_KEY[key].label} | {entry['stored_numbers']:,} "
            f"| {entry['operations']:,} |"
        )
    return "\n".join(lines)


def _robust_label(key: str) -> str:
    if key == "rule_dark_subtracted":
        return "Redness index, dark level subtracted"
    return MODEL_BY_KEY[key].label


def robustness_table(results: dict[str, Any]) -> str:
    """Return the accuracy of every model with simulated changes of the sensor."""
    lines = [
        "| Model | As recorded | Dark level +50 | Light −40% | Red channel −10% "
        "| Half of the readings |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, entry in results["robustness"].items():
        cells = " | ".join(_percent(v) for v in entry.values())
        lines.append(f"| {_robust_label(key)} | {cells} |")
    return "\n".join(lines)


TABLES = {
    "dataset": dataset_table,
    "models": models_table,
    "transfer": transfer_table,
    "cost": cost_table,
    "robustness": robustness_table,
}


def fill_tables(text: str, results: dict[str, Any]) -> str:
    """Replace the content between the table markers of a Markdown text."""
    for name, build in TABLES.items():
        pattern = re.compile(rf"(<!-- table:{name} -->\n).*?(<!-- /table -->)", re.DOTALL)
        if not pattern.search(text):
            raise ValueError(f"marker for table {name!r} not found")
        table = build(results)
        text = pattern.sub(lambda m, t=table: f"{m[1]}{t}\n{m[2]}", text)  # type: ignore[misc]
    return text


def update_readme(path: Path, results: dict[str, Any]) -> None:
    """Rewrite the tables of the README in place."""
    path.write_text(fill_tables(path.read_text(encoding="utf-8"), results), encoding="utf-8")


def paper_numbers(results: dict[str, Any]) -> str:
    """Return the LaTeX tables of the paper, so that they always match the results."""

    def table(name: str, columns: str, header: str, rows: list[str]) -> str:
        text = " \\\\\n".join(rows).replace("%", r"\%").replace("−", "$-$")
        return (
            f"\\newcommand{{\\{name}}}{{%\n\\begin{{tabular}}{{{columns}}}\n\\toprule\n"
            f"{header} \\\\\n\\midrule\n{text} \\\\\n\\bottomrule\n\\end{{tabular}}}}\n"
        )

    models = [
        f"{MODEL_BY_KEY[k].label} & {_percent(e['accuracy'])} & {_interval(e['accuracy_ci'])} & "
        f"{_percent(e['balanced_accuracy'])} & {_percent(e['within_one_grade'])} & "
        f"{e['quadratic_kappa']:.2f}"
        for k, e in results["models"].items()
    ]
    transfer = [
        f"{MODEL_BY_KEY[k].label} & {e['as_recorded']['correct']} & "
        f"{e['dark_subtracted']['correct']}"
        for k, e in results["day_transfer"]["models"].items()
    ]
    cost = [
        f"{MODEL_BY_KEY[k].label} & {e['stored_numbers']:,} & {e['operations']:,}"
        for k, e in results["model_cost"].items()
    ]
    robust = [
        f"{_robust_label(k)} & " + " & ".join(_percent(v) for v in e.values())
        for k, e in results["robustness"].items()
    ]
    return "% Written by `tomato-grading run`; do not edit.\n" + "".join(
        [
            table("modelstable", "lccccc", r"Model & Accuracy & 95\% CI & Balanced & "
                  r"Within one & $\kappa_w$", models),
            table("transfertable", "lcc", "Model & As recorded & Dark level subtracted", transfer),
            table("costtable", "lrr", "Model & Stored numbers & Operations", cost),
            table("robustnesstable", "lccccc", r"Model & Recorded & Dark $+50$ & "
                  r"Light $-40$\% & Red $-10$\% & Half", robust),
        ]
    )


def write_paper_numbers(folder: Path, results: dict[str, Any]) -> None:
    """Write the generated part of the paper."""
    folder.mkdir(exist_ok=True)
    (folder / "tables.tex").write_text(paper_numbers(results), encoding="utf-8")
