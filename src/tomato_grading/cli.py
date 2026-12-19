"""Command-line interface for the industrial tomato grading platform."""

from __future__ import annotations

import json
from pathlib import Path

import click

from tomato_grading.codegen import export_plc_models
from tomato_grading.dataset import build_feature_dataset, export_processed_dataset
from tomato_grading.domain import GRADE_BY_ID, GRADES, BatchMode, grades_for_batch
from tomato_grading.evaluation import (
    evaluate_batch_cv,
    evaluate_cross_campaign_domain_shift,
    run_ablation_benchmark,
)
from tomato_grading.features import FEATURE_SETS
from tomato_grading.hmi import HmiPlcController, create_hmi_app
from tomato_grading.iec61131 import export_iec61131_structured_text
from tomato_grading.modeling import (
    CANDIDATE_MODELS,
    DEFAULT_FEATURE_SET,
    DEFAULT_MODEL_KEY,
    load_trained_model,
    save_model_bundle,
    train_batch_model,
)
from tomato_grading.plc_bridge import (
    NativePlcRuntime,
    compile_and_run_cpp17_wrapper_smoke_test,
    compile_plc_shared_library,
)
from tomato_grading.recipes import BUYER_PRESETS, evaluate_sorting_decision, get_buyer_preset
from tomato_grading.reporting import generate_technical_reports
from tomato_grading.schema import resolve_repo_root, validate_raw_data_against_schema
from tomato_grading.visuals import generate_hero_gif, generate_social_preview_png
from tomato_grading.web_export import export_web_digital_twin_bundle


@click.group(help="Industrial multi-spectral optical tomato grading CLI.")
def main() -> None:
    """Top-level CLI command group."""


@main.command("info")
def info_cmd() -> None:
    """Display canonical optical sorting grades and buyer recipe presets."""
    click.echo("=== Optical Sorting Grade Taxonomy ===")
    for spec in GRADES:
        ripeness_tag = (
            f"{spec.ripeness_anchor_pct:3.0f}%"
            if spec.ripeness_anchor_pct is not None
            else "CULT"
        )
        click.echo(
            f"  [{spec.grade_id}] {spec.code:<14} | batch={spec.batch_mode.value:<8} | "
            f"prefix={spec.csv_prefix} | {ripeness_tag} ({spec.color_label:<20}) | {spec.name}"
        )

    click.echo("\n=== Buyer Recipe Presets ===")
    for recipe in BUYER_PRESETS.values():
        mode_tag = (
            f"ripeness=[{recipe.min_ripeness_pct:3.0f}%, {recipe.max_ripeness_pct:3.0f}%]"
            if recipe.min_ripeness_pct is not None and recipe.max_ripeness_pct is not None
            else "mode=color-select       "
        )
        click.echo(
            f"  - {recipe.recipe_id:<28} | batch={recipe.batch_mode.value:<8} | "
            f"{mode_tag} | grades={list(recipe.allowed_grade_ids)} | {recipe.name}"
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
    help="Output directory for tomato_features.csv and dataset_summary.json.",
)
def build_dataset_cmd(repo_root: Path | None, output_dir: Path | None) -> None:
    """Stream raw campaign CSVs in O(1) memory and export the processed dataset."""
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
        ripeness_tag = (
            f"{spec.ripeness_anchor_pct:3.0f}%"
            if spec.ripeness_anchor_pct is not None
            else "cultivar"
        )
        click.echo(
            f"  [{gid}] {spec.code:<14} ({spec.color_label:<20} | {ripeness_tag:<8}): {count}"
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
    help="Override minimum ripeness percentage (0-100, Standard batches only).",
)
@click.option(
    "--max-ripeness",
    type=float,
    default=None,
    help="Override maximum ripeness percentage (0-100, Standard batches only).",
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
        if recipe.batch_mode is BatchMode.CHERRY:
            raise click.ClickException(
                "Cherry presets select by cultivar color and do not accept ripeness percentages."
            )
        assert recipe.min_ripeness_pct is not None
        assert recipe.max_ripeness_pct is not None
        recipe = recipe.with_ripeness_window(
            min_ripeness_pct=recipe.min_ripeness_pct if min_ripeness is None else min_ripeness,
            max_ripeness_pct=recipe.max_ripeness_pct if max_ripeness is None else max_ripeness,
        )

    effective_transit = (
        transit_len
        if transit_len is not None
        else (24.0 if recipe.batch_mode is BatchMode.STANDARD else 8.0)
    )
    window_desc = (
        f"window=[{recipe.min_ripeness_pct:.0f}%, {recipe.max_ripeness_pct:.0f}%]"
        if recipe.min_ripeness_pct is not None and recipe.max_ripeness_pct is not None
        else f"colors={list(recipe.allowed_grade_ids)}"
    )
    click.echo(
        f"Recipe: {recipe.name} ({recipe.recipe_id}) | batch={recipe.batch_mode.value} | "
        f"{window_desc} | transit_len={effective_transit:.1f}"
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
        ripeness_col = (
            f"ripeness={decision.ripeness_pct:3.0f}% ({decision.ripeness_color_stage:<13})"
            if decision.ripeness_pct is not None and decision.ripeness_color_stage is not None
            else f"color={decision.predicted_color_label:<20}"
        )
        click.echo(
            f"  [{spec.grade_id}] {spec.code:<14} | {ripeness_col} | "
            f"action={decision.action.value.upper():<5} | reason={decision.reason.value}"
        )


@main.command("train")
@click.option(
    "--feature-set",
    type=click.Choice(sorted(FEATURE_SETS)),
    default=DEFAULT_FEATURE_SET,
    show_default=True,
    help="Feature set used for training.",
)
@click.option(
    "--model",
    "model_key",
    type=click.Choice(sorted(CANDIDATE_MODELS)),
    default=DEFAULT_MODEL_KEY,
    show_default=True,
    help="Classifier architecture key.",
)
@click.option(
    "--model-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory where model_*.joblib and models_manifest.json are saved.",
)
@click.option(
    "--repo-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Repository root directory (auto-detected if omitted).",
)
def train_cmd(
    feature_set: str,
    model_key: str,
    model_dir: Path | None,
    repo_root: Path | None,
) -> None:
    """Evaluate CV + cross-campaign domain shift, train STANDARD & CHERRY models, and save."""
    root = resolve_repo_root(repo_root)
    target_dir = model_dir if model_dir is not None else (root / "models")
    df, _ = build_feature_dataset(root)

    std_cv = evaluate_batch_cv(
        df, BatchMode.STANDARD, feature_set_name=feature_set, model_key=model_key
    )
    chr_cv = evaluate_batch_cv(
        df, BatchMode.CHERRY, feature_set_name=feature_set, model_key=model_key
    )
    shift = evaluate_cross_campaign_domain_shift(
        df, feature_set_name=feature_set, model_key=model_key
    )

    std_model = train_batch_model(
        df, BatchMode.STANDARD, feature_set_name=feature_set, model_key=model_key
    )
    chr_model = train_batch_model(
        df, BatchMode.CHERRY, feature_set_name=feature_set, model_key=model_key
    )

    manifest_path = save_model_bundle(
        {BatchMode.STANDARD: std_model, BatchMode.CHERRY: chr_model},
        {
            "standard_cv": std_cv.to_dict(),
            "cherry_cv": chr_cv.to_dict(),
            "cross_campaign_domain_shift": shift.to_dict(),
        },
        target_dir,
    )

    combined_kb = std_model.estimated_flash_kb + chr_model.estimated_flash_kb
    click.echo(f"Model bundle saved: {manifest_path}")
    click.echo(
        f"Config: feature_set={feature_set} | model={model_key} | "
        f"combined_flash={combined_kb:.1f} KB"
    )
    click.echo(
        f"STANDARD (n={std_cv.n_samples}, 5-class): acc={std_cv.accuracy_pct:.2f}% | "
        f"macroF1={std_cv.macro_f1_pct:.2f}% | adj+-1={std_cv.adjacent_accuracy_pct:.2f}% | "
        f"QWK={std_cv.quadratic_weighted_kappa:.3f} | RipMAE={std_cv.ripeness_mae_pct:.2f}% | "
        f"flash={std_model.estimated_flash_kb:.1f} KB"
    )
    click.echo("  Buyer recipe sorting accuracy (STANDARD):")
    for rid, acc in std_cv.recipe_sorting_accuracy_pct.items():
        click.echo(f"    - {rid:<26}: {acc:.2f}%")
    click.echo(
        f"CHERRY   (n={chr_cv.n_samples}, 3-cultivar): acc={chr_cv.accuracy_pct:.2f}% | "
        f"macroF1={chr_cv.macro_f1_pct:.2f}% | flash={chr_model.estimated_flash_kb:.1f} KB"
    )
    click.echo(
        f"CROSS-CAMPAIGN (Grade 0 vs 4): Day1->Day2={shift.day1_to_day2_accuracy_pct:.2f}% | "
        f"Day2->Day1={shift.day2_to_day1_accuracy_pct:.2f}% | "
        f"Mean={shift.mean_cross_campaign_accuracy_pct:.2f}%"
    )
    top5 = list(std_model.feature_importances.items())[:5]
    click.echo(
        "Top 5 STANDARD features: "
        + ", ".join(f"{name}={val * 100:.1f}%" for name, val in top5)
    )


@main.command("benchmark")
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output JSON file path (defaults to models/ablation_benchmark.json).",
)
@click.option(
    "--repo-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Repository root directory (auto-detected if omitted).",
)
def benchmark_cmd(output: Path | None, repo_root: Path | None) -> None:
    """Run full feature-set × model ablation and domain-shift benchmark."""
    root = resolve_repo_root(repo_root)
    df, _ = build_feature_dataset(root)
    report = run_ablation_benchmark(df)

    out_path = output if output is not None else (root / "models" / "ablation_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")

    click.echo(f"Ablation benchmark saved: {out_path}")
    click.echo(
        "Feature Set            | Model           | StdAcc | MacroF1 | RipMAE | "
        "D1->D2 | D2->D1 | ChrAcc | FlashKB"
    )
    ranked = sorted(
        report.entries,
        key=lambda e: (e.standard_cv.accuracy_pct, e.standard_cv.macro_f1_pct),
        reverse=True,
    )
    for entry in ranked:
        s = entry.standard_cv
        c = entry.cherry_cv
        x = entry.cross_campaign
        mae_val = s.ripeness_mae_pct if s.ripeness_mae_pct is not None else 0.0
        click.echo(
            f"{entry.feature_set_name:<22} | {entry.model_key:<15} | "
            f"{s.accuracy_pct:5.2f}% | {s.macro_f1_pct:6.2f}% | {mae_val:5.2f}% | "
            f"{x.day1_to_day2_accuracy_pct:5.1f}% | {x.day2_to_day1_accuracy_pct:5.1f}% | "
            f"{c.accuracy_pct:5.1f}% | {entry.combined_flash_kb:6.1f}"
        )


@main.command("export-plc")
@click.option(
    "--model-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory containing model_standard.joblib & model_cherry.joblib (defaults to models/).",
)
@click.option(
    "--plc-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Target PLC C/C++ SDK directory (defaults to plc/).",
)
@click.option(
    "--verify-compile",
    is_flag=True,
    default=False,
    help="Compile generated PLC SDK in strict C & C++17 modes and measure native latency.",
)
@click.option(
    "--repo-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Repository root directory (auto-detected if omitted).",
)
def export_plc_cmd(
    model_dir: Path | None,
    plc_dir: Path | None,
    verify_compile: bool,
    repo_root: Path | None,
) -> None:
    """Transpile trained STANDARD & CHERRY models into deterministic C99/C++17 weight tables."""
    root = resolve_repo_root(repo_root)
    src_models = model_dir if model_dir is not None else (root / "models")
    target_plc = plc_dir if plc_dir is not None else (root / "plc")

    if (
        (src_models / "model_standard.joblib").exists()
        and (src_models / "model_cherry.joblib").exists()
    ):
        std_model = load_trained_model(BatchMode.STANDARD, src_models)
        chr_model = load_trained_model(BatchMode.CHERRY, src_models)
    else:
        df, _ = build_feature_dataset(root)
        std_model = train_batch_model(df, BatchMode.STANDARD)
        chr_model = train_batch_model(df, BatchMode.CHERRY)

    summary = export_plc_models(std_model, chr_model, target_plc)
    click.echo(
        f"PLC weight tables exported:\n"
        f"  Header: {summary.header_path}\n"
        f"  Source: {summary.source_path}\n"
        f"  STANDARD: {summary.standard_nodes} nodes, {summary.standard_leaves} leaves "
        f"({summary.standard_rom_bytes / 1024.0:.2f} KB ROM)\n"
        f"  CHERRY:   {summary.cherry_nodes} nodes, {summary.cherry_leaves} leaves "
        f"({summary.cherry_rom_bytes / 1024.0:.2f} KB ROM)\n"
        f"  TOTAL ROM WEIGHTS: {summary.total_rom_bytes / 1024.0:.2f} KB"
    )

    if verify_compile:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp)
            c_lib = compile_plc_shared_library(target_plc, build_dir / "c", language="c")
            cpp_lib = compile_plc_shared_library(target_plc, build_dir / "cpp", language="cpp17")
            compile_and_run_cpp17_wrapper_smoke_test(target_plc, build_dir / "smoke")

            with (
                NativePlcRuntime(c_lib) as rt_c,
                NativePlcRuntime(cpp_lib) as rt_cpp,
            ):
                mem = rt_c.memory_profile()
                dummy_vec = [0.5] * 18
                lat_std = rt_c.benchmark_inference_us(BatchMode.STANDARD, dummy_vec)
                lat_chr = rt_c.benchmark_inference_us(BatchMode.CHERRY, dummy_vec)
                lat_cpp = rt_cpp.benchmark_inference_us(BatchMode.STANDARD, dummy_vec)
                click.echo(
                    f"Strict C & C++17 compile PASS | "
                    f"node={mem['tree_node_bytes']}B, lane={mem['lane_state_bytes']}B, "
                    f"engine={mem['engine_bytes']}B\n"
                    f"Native inference latency: STANDARD(C)={lat_std:.2f} us | "
                    f"STANDARD(C++17)={lat_cpp:.2f} us | CHERRY(C)={lat_chr:.2f} us"
                )


@main.command("hmi")
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host address.")
@click.option("--port", default=8000, type=int, show_default=True, help="HTTP listen port.")
@click.option(
    "--repo-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Repository root directory (auto-detected if omitted).",
)
def hmi_cmd(host: str, port: int, repo_root: Path | None) -> None:
    """Launch the Field Operator Touchscreen HMI backed by the native C/C++17 PLC."""
    import uvicorn

    root = resolve_repo_root(repo_root)
    controller = HmiPlcController(repo_root=root)
    app = create_hmi_app(controller)
    click.echo(f"Starting Field Operator HMI at http://{host}:{port}")
    try:
        uvicorn.run(app, host=host, port=port, log_level="info")
    finally:
        controller.close()


@main.command("report")
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=(
        "Target directory for charts, Markdown reports, and HTML dossier "
        "(defaults to docs/reports/)."
    ),
)
@click.option(
    "--repo-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Repository root directory (auto-detected if omitted).",
)
def report_cmd(output_dir: Path | None, repo_root: Path | None) -> None:
    """Generate stakeholder Markdown reports, 6 PNG charts, and printable HTML dossier."""
    artifacts = generate_technical_reports(repo_root=repo_root, output_dir=output_dir)
    click.echo(f"Technical report bundle generated in: {artifacts.output_dir}")
    click.echo(f"  Charts ({len(artifacts.chart_paths)}):")
    for p in artifacts.chart_paths:
        click.echo(f"    - {p.name}")
    click.echo(f"  Markdown reports ({len(artifacts.markdown_paths)}):")
    for p in artifacts.markdown_paths:
        click.echo(f"    - {p.name}")
    click.echo(f"  HTML dossier: {artifacts.html_bundle_path.name}")


@main.command("export-iec61131")
@click.option(
    "--repo-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Repository root directory (auto-detected if omitted).",
)
@click.option(
    "--model-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory containing trained models (trains fresh models if absent).",
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Target directory for TomatoSortingFB.st (defaults to plc/iec61131/).",
)
def export_iec61131_cmd(
    repo_root: Path | None,
    model_dir: Path | None,
    output_dir: Path | None,
) -> None:
    """Transpile trained ensembles into IEC 61131-3 Structured Text (CODESYS / TwinCAT / SCL)."""
    root = resolve_repo_root(repo_root)
    src_models = model_dir if model_dir is not None else (root / "models")
    target_dir = output_dir if output_dir is not None else (root / "plc" / "iec61131")

    if (
        (src_models / "model_standard.joblib").exists()
        and (src_models / "model_cherry.joblib").exists()
    ):
        std_model = load_trained_model(BatchMode.STANDARD, src_models)
        chr_model = load_trained_model(BatchMode.CHERRY, src_models)
    else:
        df, _ = build_feature_dataset(root)
        std_model = train_batch_model(df, BatchMode.STANDARD)
        chr_model = train_batch_model(df, BatchMode.CHERRY)

    summary = export_iec61131_structured_text(std_model, chr_model, target_dir)
    click.echo(
        f"IEC 61131-3 Structured Text POU exported:\n"
        f"  File:     {summary.st_path}\n"
        f"  STANDARD: {summary.standard_nodes} nodes, {summary.standard_leaves} leaves\n"
        f"  CHERRY:   {summary.cherry_nodes} nodes, {summary.cherry_leaves} leaves\n"
        f"  Lines:    {summary.total_lines} ({summary.size_kb:.2f} KB)"
    )


@main.command("export-web")
@click.option(
    "--repo-root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Repository root directory (auto-detected if omitted).",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Output JS bundle path (defaults to docs/demo/plc_data.js).",
)
def export_web_cmd(repo_root: Path | None, output: Path | None) -> None:
    """Export client-side PLC Digital Twin bundle (preorder FP32 forests & raw transits)."""
    bundle_path = export_web_digital_twin_bundle(repo_root=repo_root, output_path=output)
    size_kb = bundle_path.stat().st_size / 1024.0
    click.echo(f"Web Digital Twin bundle exported: {bundle_path} ({size_kb:.2f} KB)")


@main.command("generate-visuals")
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
    help="Target directory for hero GIF and social preview PNG (defaults to docs/assets/).",
)
def generate_visuals_cmd(repo_root: Path | None, output_dir: Path | None) -> None:
    """Render deterministic animated hero conveyor GIF and 1280x640 social preview PNG."""
    root = resolve_repo_root(repo_root)
    target_dir = output_dir if output_dir is not None else (root / "docs" / "assets")
    gif_path = generate_hero_gif(target_dir / "hero_optical_sorter.gif")
    png_path = generate_social_preview_png(target_dir / "social_preview_1280x640.png")
    click.echo(
        f"Visual assets generated:\n"
        f"  Hero GIF:       {gif_path} ({gif_path.stat().st_size / 1024.0:.1f} KB)\n"
        f"  Social Preview: {png_path} ({png_path.stat().st_size / 1024.0:.1f} KB)"
    )
