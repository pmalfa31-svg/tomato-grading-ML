"""Figures of the report. All of them are drawn from the data and from the results file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image

from tomato_grading.data import DAY_1, DAY_2, GRADES, subtract_dark_level, summarise
from tomato_grading.models import CONTROLS, MODEL_BY_KEY

INK = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
WIDTH = 7.2

STYLE: Any = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.7,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.dpi": 220,
}

# Centre of the fruit in each reference photograph, as a fraction of width and height.
PHOTOS = (
    ("01_green.jpg", 0.46, 0.47),
    ("02_yellow_green.jpg", 0.49, 0.525),
    ("03_orange_yellow.jpg", 0.445, 0.615),
    ("04_red_orange.jpg", 0.47, 0.575),
    ("05_full_red.jpg", 0.507, 0.475),
)


def _dots(ax: Axes, x: Any, y: Any, color: str, label: str | None = None) -> None:
    ax.scatter(x, y, s=26, color=color, alpha=0.75, edgecolor="white", linewidth=0.6, label=label)


def _jitter(n: int, seed: int, width: float = 0.13) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-width, width, n)


def reference_photos(photo_dir: Path) -> Figure:
    """One reference photograph per ripeness grade."""
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 1.75), layout="constrained")
    for grade, (ax, (name, cx, cy)) in enumerate(zip(axes, PHOTOS, strict=True)):
        with Image.open(photo_dir / name) as photo:
            w, h = photo.size
            half = int(0.255 * w)
            x, y = int(cx * w), int(cy * h)
            ax.imshow(photo.crop((x - half, y - half, x + half, y + half)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_xlabel(f"{grade}  {GRADES[grade]}")
    return fig


def lanes_and_fruits(readings: pd.DataFrame) -> Figure:
    """Readings of three consecutive fruits, by lane and position on the belt."""
    log = readings[readings["file"].str.endswith("04_pomodoro_rosso_arancio.csv")]
    first = int(log["fruit"].iloc[0])
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1), sharey=True, layout="constrained")
    points = None
    for i, ax in enumerate(axes):
        fruit = log[log["fruit"] == first + i]
        position = fruit["encoder"] - fruit["encoder"].min()
        ok = fruit["usable"]
        points = ax.scatter(
            position[ok], fruit["lane"][ok], c=fruit["ir2"][ok], cmap="Blues", vmin=0, vmax=4500,
            s=62, edgecolor=MUTED, linewidth=0.4, label="Usable (colour = brightness)",
        )
        ax.scatter(
            position[~ok], fruit["lane"][~ok], marker="x", s=22, color=MUTED, linewidth=0.9,
            label="Rejected or blank",
        )
        ax.set_title(f"Fruit {i + 1}")
        ax.set_yticks([15, 16, 17])
        ax.set_ylim(14.4, 17.6)
        ax.set_xlim(-3, 40)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
    axes[0].set_ylabel("Lane")
    fig.supxlabel("Position along the belt from the first reading (encoder counts)", fontsize=11)
    assert points is not None
    fig.colorbar(points, ax=axes, label="IR2 (ADC counts)", shrink=0.95, aspect=14)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncols=2, fontsize=10)
    return fig


def redness_by_grade(standard: pd.DataFrame, thresholds: list[float]) -> Figure:
    """Distribution of the redness index, with the thresholds of the rule."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1), layout="constrained")
    for date, color, name, shift in (
        (DAY_1, BLUE, "9 July (day 1)", 0.12),
        (DAY_2, ORANGE, "10 July (day 2)", -0.22),
    ):
        day = standard[standard["date"] == date]
        y = day["grade"].to_numpy(dtype=float) + shift + _jitter(len(day), 1, 0.09)
        _dots(ax, day["redness"], y, color, f"{name}, n = {len(day)}")
    for t in thresholds:
        ax.axvline(t, color=MUTED, linewidth=1.1, linestyle=(0, (5, 3)), zorder=0)
        ax.text(t, 4.62, f"{t:.2f}", ha="center", va="bottom", color=MUTED, fontsize=10)
    ax.set_yticks(range(5), [f"{i}  {g}" for i, g in enumerate(GRADES)])
    ax.set_ylim(-0.5, 4.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Redness index of the fruit")
    ax.legend(loc="lower right", frameon=True, framealpha=1, edgecolor="none")
    return fig


def confusion(matrix: list[list[float]]) -> Figure:
    """Row-normalised confusion matrix of the threshold rule."""
    values = np.array(matrix) * 100
    fig, ax = plt.subplots(figsize=(5.2, 3.7), layout="constrained")
    ax.imshow(values, cmap="Blues", vmin=0, vmax=110, aspect="auto")
    for i, j in np.ndindex(*values.shape):
        if values[i, j] >= 0.5:
            ax.text(j, i, f"{values[i, j]:.0f}", ha="center", va="center",
                    color="white" if values[i, j] > 60 else INK, fontsize=12)
    ax.set_xticks(range(5), [g.replace("-", "-\n") for g in GRADES])
    ax.set_yticks(range(5), GRADES)
    ax.set_xticks(np.arange(0.5, 4), minor=True)
    ax.set_yticks(np.arange(0.5, 4), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Predicted grade")
    ax.set_ylabel("Assigned grade")
    return fig


def model_comparison(models: dict[str, Any]) -> Figure:
    """Accuracy of every model with its confidence interval."""
    keys = list(models)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.3), layout="constrained")
    for row, key in enumerate(keys):
        entry = models[key]
        control = key in CONTROLS
        color = MUTED if control else BLUE
        low, high = (100 * v for v in entry["accuracy_ci"])
        value = 100 * entry["accuracy"]
        ax.plot([low, high], [row, row], color=color, linewidth=2, solid_capstyle="round")
        ax.scatter(value, row, s=52, color=color, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(high + 1.2, row, f"{value:.0f}%", va="center", fontsize=10.5)
    ax.set_yticks(range(len(keys)), [MODEL_BY_KEY[k].label for k in keys])
    ax.invert_yaxis()
    ax.set_xlim(20, 100)
    ax.set_xticks(range(20, 101, 20), [f"{v}%" for v in range(20, 101, 20)])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_xlabel("Cross-validated accuracy with 95% interval")
    return fig


def day_shift(readings: pd.DataFrame, dark_level: int, rules: dict[str, Any]) -> Figure:
    """Red tomatoes on both days: dark level of the sensor and its effect on the index."""
    red = readings[readings["usable"] & (readings["grade"] == 4).fillna(False)]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(WIDTH, 3.3), width_ratios=(1, 1.15), layout="constrained"
    )
    days = ((DAY_1, BLUE, "Day 1"), (DAY_2, ORANGE, "Day 2"))
    for date, color, name in days:
        day = red[red["date"] == date]
        _dots(left, day["ir2"], day["blue"], color, name)
    left.axhline(dark_level, color=MUTED, linewidth=1.1, linestyle=(0, (5, 3)))
    left.text(4950, dark_level - 14, f"dark level, {dark_level} counts", color=MUTED,
              ha="right", va="top", fontsize=10)
    left.set_xlim(0, 5000)
    left.set_ylim(0, 1000)
    left.set_xlabel("Brightness, IR2 (ADC counts)")
    left.set_ylabel("Blue channel (ADC counts)")
    left.set_title("(a) Blue signal against brightness")
    left.legend(loc="upper left", handletextpad=0.1)

    versions = (("as_recorded", red), ("dark_subtracted", subtract_dark_level(red, dark_level)))
    for block, (key, data) in enumerate(versions):
        table = summarise(data)
        for i, (date, color, _) in enumerate(days):
            values = table.loc[table["date"] == date, "redness"]
            y = 2.5 * block + i
            _dots(right, values, y + _jitter(len(values), i, 0.18), color)
            right.plot([values.mean()] * 2, [y - 0.36, y + 0.36], color=INK, linewidth=1.6)
        cut = rules[key]["thresholds"][-1]
        right.plot([cut] * 2, [2.5 * block - 0.5, 2.5 * block + 1.5], color=MUTED,
                   linewidth=1.1, linestyle=(0, (5, 3)), zorder=0)
    right.set_yticks(
        [0, 1, 2.5, 3.5],
        ["Day 1\nas recorded", "Day 2\nas recorded", "Day 1\ncorrected", "Day 2\ncorrected"],
    )
    right.set_ylim(4.1, -0.6)
    right.tick_params(axis="y", length=0)
    right.set_xlabel("Redness index of red fruits")
    right.set_title("(b) Effect on the index")
    return fig


def learning_curve(curve: dict[str, Any]) -> Figure:
    """Accuracy of every model against the number of training fruits."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.2), layout="constrained")
    looks = {
        "rule": (BLUE, "-", "o"), "ordinal_ratios": (INK, "--", "s"),
        "lda_ratios": (MUTED, "-", "^"), "rf_ratios": (ORANGE, "-", "D"),
        "network": (ORANGE, ":", "v"),
    }
    for key, entry in curve["models"].items():
        color, line, marker = looks[key]
        ax.plot(curve["sizes"], 100 * np.array(entry["accuracy"]), color=color, linestyle=line,
                marker=marker, markersize=5.5, linewidth=1.6, label=MODEL_BY_KEY[key].label)
    low, high = 100 * np.array(curve["models"]["rule"]["ci"]).T
    ax.fill_between(curve["sizes"], low, high, color=BLUE, alpha=0.1, linewidth=0,
                    label="95% interval of the redness index")
    ax.set_xticks(curve["sizes"])
    ax.set_ylim(60, 90)
    ax.set_yticks(range(60, 91, 10), [f"{v}%" for v in range(60, 91, 10)])
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_xlabel("Fruits used for training")
    ax.set_ylabel("Accuracy on held-out fruits")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=10)
    return fig


def errors_by_fruit(errors: pd.DataFrame, thresholds: list[float]) -> Figure:
    """Fruits that are usually graded wrongly, by the rule alone or by every model."""
    columns = [c for c in errors.columns if c.startswith("error_")]
    rule = errors["error_rule"] > 0.5
    every = (errors[columns] > 0.5).all(axis=1)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1), layout="constrained")
    y = errors["grade"].to_numpy(dtype=float) + _jitter(len(errors), 2, 0.2)
    for chosen, color, size, name in (
        (~rule, "#c4c4c4", 20, "Correct with the rule"),
        (rule & ~every, BLUE, 34, "Wrong with the rule, correct with another model"),
        (every, ORANGE, 34, "Wrong with every model"),
    ):
        ax.scatter(errors["redness"][chosen], y[chosen], s=size, color=color, edgecolor="white",
                   linewidth=0.6, label=f"{name} ({int(chosen.sum())})")
    for t in thresholds:
        ax.axvline(t, color=MUTED, linewidth=1.1, linestyle=(0, (5, 3)), zorder=0)
    ax.set_yticks(range(5), [f"{i}  {g}" for i, g in enumerate(GRADES)])
    ax.set_ylim(-0.5, 4.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Redness index of the fruit")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper left", ncols=2, fontsize=10,
               handletextpad=0.1)
    return fig


def system_diagram(dark_level: int, thresholds: list[float]) -> Figure:
    """Steps from the sensor to the valve."""
    fig, ax = plt.subplots(figsize=(WIDTH, 1.95))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 27)
    ax.axis("off")
    limits = ", ".join(f"{t:.2f}" for t in thresholds)
    steps = (
        ("Sensor", "six bands per lane,\nbelt encoder"),
        ("Fruit", "readings closer than\n13 counts are joined"),
        ("Redness index", f"dark level {dark_level}\nsubtracted, R and G\nsummed"),
        ("Grade 0 to 4", f"limits {limits[:10]},\n{limits[12:]}"),
        ("Valve", "opens 200 counts\nlater if the grade\nis not accepted"),
    )
    width, gap = 16.8, 3.6
    for i, (title, text) in enumerate(steps):
        x = 0.8 + i * (width + gap)
        ax.add_patch(Rectangle((x, 7), width, 18, facecolor="#f4f7fb", edgecolor=BLUE,
                               linewidth=1.0))
        ax.text(x + width / 2, 21.4, title, ha="center", va="center", fontsize=11.5,
                fontweight="bold")
        ax.text(x + width / 2, 13.2, text, ha="center", va="center", fontsize=9, linespacing=1.25)
        if i:
            ax.annotate("", (x - 0.3, 16), (x - gap + 0.3, 16),
                        arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 1.1})
    ax.text(50, 2.8, "The same program in C (microcontroller) and in IEC 61131-3 Structured Text "
            "(PLC)", ha="center", va="center", color=MUTED, fontsize=10)
    return fig


def social_preview(photo_dir: Path) -> Figure:
    """Image shown when the repository is shared, 1280 by 640 pixels."""
    fig = plt.figure(figsize=(6.4, 3.2))
    for grade, (name, cx, cy) in enumerate(PHOTOS):
        ax = fig.add_axes((0.2 * grade, 0.6, 0.2, 0.4))
        with Image.open(photo_dir / name) as photo:
            w, h = photo.size
            half = int(0.255 * w)
            x, y = int(cx * w), int(cy * h)
            ax.imshow(photo.crop((x - half, y - half, x + half, y + half)))
        ax.axis("off")
    fig.text(0.05, 0.4, "Ripeness grading of tomatoes", fontsize=23, va="center")
    fig.text(0.05, 0.25, "One colour index and four thresholds, from multispectral readings",
             fontsize=12.5, va="center")
    fig.text(0.05, 0.12, "Pietro Malfatto    |    Python, C, PLC and ESP32", fontsize=11,
             va="center", color=MUTED)
    return fig


def draw_all(
    root: Path, results: dict[str, Any], readings: pd.DataFrame, fruits: pd.DataFrame,
    errors: pd.DataFrame,
) -> list[Path]:
    """Draw every figure into ``docs/figures``."""
    thresholds = results["rules_fitted_on_day_1"]["as_recorded"]["thresholds"]
    standard = fruits[fruits["fruit_type"] == "standard"]
    output = root / "docs" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(STYLE):
        figures = {
            "1_grades": reference_photos(root / "data" / "photos"),
            "2_lanes": lanes_and_fruits(readings),
            "3_redness": redness_by_grade(standard, thresholds),
            "4_confusion": confusion(results["models"]["rule"]["confusion"]),
            "5_models": model_comparison(results["models"]),
            "6_day_shift": day_shift(
                readings, results["dark_level"], results["rules_fitted_on_day_1"]
            ),
            "8_learning": learning_curve(results["learning_curve"]),
            "9_errors": errors_by_fruit(errors, thresholds),
            "10_system": system_diagram(
                results["dark_level"], results["rules_fitted_on_day_1"]["dark_subtracted"]
                ["thresholds"],
            ),
            "social_preview": social_preview(root / "data" / "photos"),
        }
        for name, figure in figures.items():
            path = output / f"{name}.png"
            dpi = 200 if name == "social_preview" else STYLE["savefig.dpi"]
            figure.savefig(path, dpi=dpi, metadata={"Software": None})
            plt.close(figure)
            paths.append(path)
    return paths
