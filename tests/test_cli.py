"""CLI tests for tomato-grading commands."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from tomato_grading.cli import main


def test_cli_info_lists_taxonomy_and_presets() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["info"])
    assert result.exit_code == 0
    assert "STD_MATURE_RED" in result.output
    assert "Full Red" in result.output
    assert "retail_ready_red_orange" in result.output


def test_cli_validate_schema_passes_on_repo_data() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["validate-schema"])
    assert result.exit_code == 0
    assert "[PASS]" in result.output
    assert "campaign_2026_07_10_day2" in result.output


def test_cli_simulate_recipe_applies_70_percent_cutoff() -> None:
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["simulate-recipe", "--preset", "retail_ready_red_orange", "--min-ripeness", "70"],
    )
    assert result.exit_code == 0
    assert "STD_TURNING" in result.output
    assert "below_min_ripeness" in result.output
    assert "STD_LIGHT_RED" in result.output
    assert "Red-Orange" in result.output
    assert "KEEP" in result.output


def test_cli_build_dataset_exports_to_tmp_dir(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["build-dataset", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0
    assert "Valid fruits=291" in result.output
    assert (tmp_path / "tomato_features_v2.csv").exists()
    assert (tmp_path / "dataset_summary.json").exists()
