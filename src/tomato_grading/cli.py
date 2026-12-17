"""Command-line interface for the industrial tomato grading platform."""

from __future__ import annotations

from pathlib import Path

import click

from tomato_grading.dataset import build_feature_dataset, export_processed_dataset
from tomato_grading.domain import GRADE_BY_ID, GRADES, grades_for_batch
from tomato_grading.recipes import BUYER_PRESETS, evaluate_sorting_decision, get_buyer_preset
from tomato_grading.schema import validate_raw_data_against_schema


@click.group(help="Industrial multi-spectral optical tomato grading CLI.")
def main() -> None:
    """Top-level CLI command group."""


@main.command("info")
def info_cmd() -> None:
    """Display canonical optical sorting grades and buyer recipe presets."""
    click.echo("=== Optical Sorting Grade Taxonomy ===")
    for spec in GRADES:
        click.echo(
            f"  [{spec.grade_id}] {spec.code:<14} | batch={spec.batch_mode.value:<8} | "
            f"prefix={spec.csv_prefix} | {spec.ripeness_anchor_pct:3.0f}% "
            f"({spec.color_label:<13}) | {spec.name}"
        )

    click.echo("\n=== Buyer Recipe Presets ===")
    for recipe in BUYER_PRESETS.values():
        click.echo(
            f"  - {recipe.recipe_id:<26} | batch={recipe.batch_mode.value:<8} | "
            f"ripeness=[{recipe.min_ripeness_pct:3.0f}%, {recipe.max_ripeness_pct:3.0f}%] | "
            f"grades={list(recipe.allowed_grade_ids)} | {recipe.name}"
        )


@main.command("validate-schema")
@click.option(
    "--repo-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Repository root directory (auto-detected if omitted).",
)
def validate_schema_cmd(repo_root: Path | None) -> None:
    """Validate all raw telemetry CSVs against sensor_frame_schema.json."""
    report = validate_raw_data_against_schema(repo_root)
    click.echo(
        f"Schema v{report.schema_version} | Manifest v{report.manifest_version} | "
        f"Files={len(report.file_results)} | Rows={report.total_rows} | "
        f"Fruit transits={report.total_fruits}"
    )
    for item in report.file_results:
        status = "PASS" if item.passed else "FAIL"
        click.echo(
            f"  [{status}] {item.campaign_id} | {item.relative_path} "
            f"({item.rows} slices, {item.fruits_detected} fruits)"
        )
        for err in item.errors:
            click.echo(f"         ERROR: {err}", err=True)

    if not report.passed:
        raise click.ClickException("One or more raw telemetry files failed schema validation.")


@main.command("build-dataset")
@click.option(
    "--repo-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Repository root directory (auto-detected if omitted).",
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Output directory for tomato_features_v2.csv and dataset_summary.json.",
)
def build_dataset_cmd(repo_root: Path | None, output_dir: Path | None) -> None:
    """Stream raw campaign CSVs in O(1) memory and export the processed v2 dataset."""
    csv_path, summary_path = export_processed_dataset(repo_root=repo_root, output_dir=output_dir)
    _, summary = build_feature_dataset(repo_root=repo_root)

    click.echo(
        f"Processed dataset exported: {csv_path}\n"
        f"Summary exported:           {summary_path}\n"
        f"Raw slices={summary.total_raw_slices} | Transits={summary.total_transits} | "
        f"Discarded belt={summary.discarded_belt_transits} | "
        f"Valid fruits={summary.valid_fruit_samples} | "
        f"Features={len(summary.feature_columns)}"
    )
    click.echo("Campaign breakdown:")
    for cid, count in summary.samples_by_campaign.items():
        click.echo(f"  - {cid}: {count} valid fruits")
    click.echo("Grade breakdown:")
    for gid, count in sorted(summary.samples_by_grade.items()):
        spec = GRADE_BY_ID[gid]
        click.echo(
            f"  [{gid}] {spec.code:<14} ({spec.color_label:<13} | "
            f"{spec.ripeness_anchor_pct:3.0f}%): {count}"
        )


@main.command("simulate-recipe")
@click.option(
    "--preset",
    type=click.Choice(sorted(BUYER_PRESETS)),
    required=True,
    help="Buyer preset identifier.",
)
@click.option(
    "--min-ripeness",
    type=float,
    default=None,
    help="Override minimum ripeness percentage (0-100).",
)
@click.option(
    "--max-ripeness",
    type=float,
    default=None,
    help="Override maximum ripeness percentage (0-100).",
)
@click.option(
    "--transit-len",
    type=float,
    default=None,
    help=(
        "Simulated fruit transit_len in encoder steps "
        "(defaults to 24 for standard, 8 for cherry)."
    ),
)
def simulate_recipe_cmd(
    preset: str,
    min_ripeness: float | None,
    max_ripeness: float | None,
    transit_len: float | None,
) -> None:
    """Simulate a buyer recipe decision sweep across canonical grades in its batch."""
    recipe = get_buyer_preset(preset)
    if min_ripeness is not None or max_ripeness is not None:
        recipe = recipe.with_ripeness_window(
            min_ripeness_pct=recipe.min_ripeness_pct if min_ripeness is None else min_ripeness,
            max_ripeness_pct=recipe.max_ripeness_pct if max_ripeness is None else max_ripeness,
        )

    effective_transit = (
        transit_len
        if transit_len is not None
        else (24.0 if recipe.batch_mode.value == "standard" else 8.0)
    )
    click.echo(
        f"Recipe: {recipe.name} ({recipe.recipe_id}) | batch={recipe.batch_mode.value} | "
        f"window=[{recipe.min_ripeness_pct:.0f}%, {recipe.max_ripeness_pct:.0f}%] | "
        f"transit_len={effective_transit:.1f}"
    )

    for spec in grades_for_batch(recipe.batch_mode):
        probs = {
            g.grade_id: (1.0 if g.grade_id == spec.grade_id else 0.0)
            for g in grades_for_batch(recipe.batch_mode)
        }
        decision = evaluate_sorting_decision(
            batch_mode=recipe.batch_mode,
            class_probabilities=probs,
            transit_len=effective_transit,
            valid_slices=5,
            recipe=recipe,
        )
        click.echo(
            f"  [{spec.grade_id}] {spec.code:<14} | ripeness={decision.ripeness_pct:3.0f}% "
            f"({decision.ripeness_color_stage:<13}) | "
            f"action={decision.action.value.upper():<5} | reason={decision.reason.value}"
        )
