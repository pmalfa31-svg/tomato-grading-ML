"""CLI tests for tomato-grading commands."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from tomato_grading.cli import main


def test_cli_info_lists_taxonomy_and_presets() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["info"])
    assert result.exit_code == 0
    assert "STD_MATURE_RED" in result.output
    assert "Full Red" in result.output
    assert "Dark Green Specialty" in result.output
    assert "retail_ready_red_orange" in result.output
    assert "cherry_dark_green_specialty" in result.output


def test_cli_validate_schema_passes_on_repo_data() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["validate-schema"])
    assert result.exit_code == 0
    assert "[PASS]" in result.output
    assert "campaign_2026_07_10_day2" in result.output


def test_cli_simulate_recipe_applies_70_percent_cutoff_and_cherry_colors() -> None:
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

    cherry_res = runner.invoke(
        main,
        ["simulate-recipe", "--preset", "cherry_dark_green_specialty"],
    )
    assert cherry_res.exit_code == 0
    assert "CHR_DARK_GREEN" in cherry_res.output
    assert "Dark Green Specialty" in cherry_res.output
    assert "KEEP" in cherry_res.output

    bad_cherry = runner.invoke(
        main,
        ["simulate-recipe", "--preset", "cherry_red_only", "--min-ripeness", "70"],
    )
    assert bad_cherry.exit_code != 0


def test_cli_build_dataset_exports_to_tmp_dir(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["build-dataset", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0
    assert "Valid fruits=291" in result.output
    assert (tmp_path / "tomato_features.csv").exists()
    assert (tmp_path / "dataset_summary.json").exists()


def test_cli_train_and_benchmark_in_tmp_path(tmp_path: Path) -> None:
    runner = CliRunner()
    model_dir = tmp_path / "models"
    train_res = runner.invoke(main, ["train", "--model-dir", str(model_dir)])
    assert train_res.exit_code == 0
    assert (model_dir / "model_standard.joblib").exists()
    assert (model_dir / "model_cherry.joblib").exists()
    assert (model_dir / "models_manifest.json").exists()

    bench_path = tmp_path / "ablation.json"
    bench_res = runner.invoke(main, ["benchmark", "--output", str(bench_path)])
    assert bench_res.exit_code == 0
    assert bench_path.exists()
    payload = json.loads(bench_path.read_text(encoding="utf-8"))
    assert len(payload["entries"]) == 15


def test_cli_export_plc_in_tmp_path(tmp_path: Path) -> None:
    runner = CliRunner()
    plc_out = tmp_path / "plc"
    res = runner.invoke(main, ["export-plc", "--plc-dir", str(plc_out)])
    assert res.exit_code == 0
    assert (plc_out / "include" / "tomato_model_weights.h").exists()
    assert (plc_out / "src" / "tomato_model_weights.c").exists()
    assert "TOTAL ROM WEIGHTS" in res.output


def test_cli_hmi_help_exposes_host_and_port() -> None:
    runner = CliRunner()
    res = runner.invoke(main, ["hmi", "--help"])
    assert res.exit_code == 0
    assert "--host" in res.output
    assert "--port" in res.output


def test_cli_report_generates_bundle_in_tmp_path(tmp_path: Path) -> None:
    runner = CliRunner()
    out_dir = tmp_path / "reports"
    res = runner.invoke(main, ["report", "--output-dir", str(out_dir)])
    assert res.exit_code == 0
    assert (out_dir / "technical_report_bundle.html").exists()
    assert (out_dir / "01_executive_and_buyer_quality_report.md").exists()
    assert (out_dir / "assets" / "01_domain_shift_invariance.png").exists()


def test_cli_export_iec61131_web_and_visuals_in_tmp_path(tmp_path: Path) -> None:
    runner = CliRunner()

    st_dir = tmp_path / "iec"
    res_st = runner.invoke(main, ["export-iec61131", "--output-dir", str(st_dir)])
    assert res_st.exit_code == 0
    assert (st_dir / "TomatoSortingFB.st").exists()

    web_js = tmp_path / "plc_data.js"
    res_web = runner.invoke(main, ["export-web", "--output", str(web_js)])
    assert res_web.exit_code == 0
    assert web_js.exists()

    vis_dir = tmp_path / "vis"
    res_vis = runner.invoke(main, ["generate-visuals", "--output-dir", str(vis_dir)])
    assert res_vis.exit_code == 0
    assert (vis_dir / "hero_optical_sorter.gif").exists()
    assert (vis_dir / "social_preview_1280x640.png").exists()
