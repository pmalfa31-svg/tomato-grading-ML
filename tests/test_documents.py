"""The numbers and links in the README must agree with the results and the repository."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from tomato_grading.report import fill_tables, paper_numbers


@pytest.fixture(scope="module")
def readme(root: Path) -> str:
    return (root / "README.md").read_text(encoding="utf-8")


def test_tables_are_up_to_date(readme: str, results: dict[str, Any]) -> None:
    assert fill_tables(readme, results) == readme


def test_numbers_in_the_text(readme: str, results: dict[str, Any]) -> None:
    data, models, transfer = results["dataset"], results["models"], results["day_transfer"]
    rule, forest = models["rule"], models["rf_ratios"]
    low, high = (100 * v for v in rule["accuracy_ci"])
    d_low, d_high = (100 * v for v in forest["difference_from_rule_ci"])
    recorded = transfer["mean_redness_of_red_fruits"]["as_recorded"]
    corrected = transfer["mean_redness_of_red_fruits"]["dark_subtracted"]
    expected = [
        f"The data are {data['fruits']} tomatoes",
        f"{data['standard_fruits']} of them graded",
        f"to {100 * rule['accuracy']:.0f}% of the fruits (95% CI {low:.0f} to {high:.0f}%)",
        f"twelve features reaches {100 * forest['accuracy']:.0f}%",
        f"differ by {100 * forest['difference_from_rule']:.1f} percentage points",
        f"(95% CI {d_low:.1f} to {d_high:.1f})".replace("-", "−"),
        f"The {data['lane_transits']} lane transits",
        f"{data['fruits_seen_by_several_lanes']} of these were seen by more than one lane",
        f"at least {data['smallest_distance_between_fruit_starts']} counts apart",
        f"rejects {data['rejected_by_sensor']} of the {data['readings']} readings",
        f"Another {data['accepted_but_blank']} pass",
        f"leaves {data['usable_readings']} readings",
        f"(mean {recorded['2026-07-10']:.3f}) than those of day 1 ({recorded['2026-07-09']:.3f})",
        f"{corrected['2026-07-09']:.3f} on day 1 and {corrected['2026-07-10']:.3f} on day 2",
        f"lowest blue reading of day 1 ({results['dark_level']} counts)",
        f"appreciably ({100 * results['rule_with_dark_subtraction']['accuracy']:.1f}%)",
        f"control reaches {100 * models['rf_geometry']['accuracy']:.0f}% against "
        f"{100 * models['majority']['accuracy']:.0f}%",
    ]
    errors, curve = results["errors"], results["learning_curve"]["models"]
    robust, cuts = results["robustness"], results["rules_fitted_on_day_1"]["as_recorded"]
    others = [transfer["models"][k]["as_recorded"]["correct"]
              for k in ("ordinal_ratios", "lda_ratios", "rf_ratios", "network", "rf_intensity")]
    assert (min(others), max(others)) == (2, 9)
    gains = [100 * m["gain_from_60"] for k, m in curve.items() if k != "rule"]
    corrected_rule = robust["rule_dark_subtracted"]
    network = robust["network"]
    assert 100 * (network["none"] - min(network.values())) < 3
    assert transfer["models"]["ordinal_index"]["as_recorded"]["correct"] == 10
    red_loss = 100 * (corrected_rule["none"] - corrected_rule["red_minus_10_percent"])
    expected += [
        f"A small network reaches {100 * models['network']['accuracy']:.0f}%",
        f"usually misgrades {errors['usually_wrong']} of the {data['standard_fruits']} fruits, "
        f"and {errors['usually_wrong_by_all_models']} of these",
        f"the rule already reaches {100 * curve['rule']['accuracy'][0]:.0f}%, "
        f"and the network {100 * curve['network']['accuracy'][0]:.0f}%",
        f"the rule gains {100 * curve['rule']['gain_from_60']:.1f} percentage points "
        f"and the other models {min(gains):.1f} to {max(gains):.1f}",
        f"a loss of 10% in red costs it {red_loss:.0f} percentage points",
        f"instead of {cuts['thresholds'][-1]:.2f}",
    ]
    missing = [text for text in expected if text not in readme]
    assert not missing
    assert rule["within_one_grade"] > 0.99
    sweep = transfer["rule_correct_by_dark_level"]
    assert [level for level, hits in sweep.items() if hits == 10] == ["80", "90", "100", "110",
                                                                      "120"]


def test_paper_tables_are_up_to_date(root: Path, results: dict[str, Any]) -> None:
    assert (root / "paper" / "tables.tex").read_text(encoding="utf-8") == paper_numbers(results)


def test_links_point_to_existing_files(root: Path) -> None:
    for document in (root / "README.md", root / "data" / "README.md"):
        text = document.read_text(encoding="utf-8")
        for target in re.findall(r"\]\((?!https?:)([^)#]+)\)", text):
            assert (document.parent / target).is_file(), target


def test_photographs_have_no_metadata(root: Path) -> None:
    photos = sorted((root / "data" / "photos").glob("*.jpg"))
    assert len(photos) == 5
    for photo in photos:
        with Image.open(photo) as image:
            assert not image.getexif()
