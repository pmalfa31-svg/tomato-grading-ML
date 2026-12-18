"""Unit and regression tests for FP32 ML training, CV metrics, domain shift, and persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tomato_grading.dataset import build_feature_dataset
from tomato_grading.domain import BatchMode
from tomato_grading.evaluation import (
    evaluate_batch_cv,
    evaluate_cross_campaign_domain_shift,
    run_ablation_benchmark,
)
from tomato_grading.modeling import (
    DEFAULT_FEATURE_SET,
    DEFAULT_MODEL_KEY,
    load_trained_model,
    save_model_bundle,
    train_batch_model,
)
from tomato_grading.schema import resolve_repo_root


@pytest.fixture(scope="module")
def processed_df():
    df, _ = build_feature_dataset(resolve_repo_root())
    return df


def test_champion_standard_cv_and_cherry_cv_metrics(processed_df) -> None:
    std_cv = evaluate_batch_cv(
        processed_df,
        BatchMode.STANDARD,
        feature_set_name=DEFAULT_FEATURE_SET,
        model_key=DEFAULT_MODEL_KEY,
    )
    assert std_cv.n_samples == 268
    assert std_cv.accuracy_pct >= 77.0
    assert std_cv.macro_f1_pct >= 72.0
    assert std_cv.adjacent_accuracy_pct is not None and std_cv.adjacent_accuracy_pct >= 98.0
    assert (
        std_cv.quadratic_weighted_kappa is not None
        and std_cv.quadratic_weighted_kappa >= 0.94
    )
    assert std_cv.ripeness_mae_pct is not None and std_cv.ripeness_mae_pct < 9.0
    assert std_cv.recipe_sorting_accuracy_pct["retail_ready_red_orange"] >= 94.0

    chr_cv = evaluate_batch_cv(
        processed_df,
        BatchMode.CHERRY,
        feature_set_name=DEFAULT_FEATURE_SET,
        model_key=DEFAULT_MODEL_KEY,
    )
    assert chr_cv.n_samples == 23
    assert chr_cv.accuracy_pct == pytest.approx(100.0)
    assert chr_cv.ripeness_mae_pct is None
    assert chr_cv.adjacent_accuracy_pct is None
    assert chr_cv.quadratic_weighted_kappa is None
    assert len(chr_cv.recipe_sorting_accuracy_pct) == 5
    assert all(acc == pytest.approx(100.0) for acc in chr_cv.recipe_sorting_accuracy_pct.values())


def test_invariant_spectral_outperforms_raw_adc_baseline_on_cv_and_domain_shift(
    processed_df,
) -> None:
    base_cv = evaluate_batch_cv(
        processed_df,
        BatchMode.STANDARD,
        feature_set_name="raw_adc_baseline",
        model_key="rf_35_d6",
    )
    champ_cv = evaluate_batch_cv(
        processed_df,
        BatchMode.STANDARD,
        feature_set_name=DEFAULT_FEATURE_SET,
        model_key=DEFAULT_MODEL_KEY,
    )
    assert champ_cv.accuracy_pct > base_cv.accuracy_pct
    assert champ_cv.ripeness_mae_pct is not None and base_cv.ripeness_mae_pct is not None
    assert champ_cv.ripeness_mae_pct < base_cv.ripeness_mae_pct

    base_shift = evaluate_cross_campaign_domain_shift(
        processed_df, feature_set_name="raw_adc_baseline", model_key="rf_35_d6"
    )
    champ_shift = evaluate_cross_campaign_domain_shift(
        processed_df, feature_set_name=DEFAULT_FEATURE_SET, model_key=DEFAULT_MODEL_KEY
    )
    assert base_shift.day1_to_day2_accuracy_pct < 92.0
    assert champ_shift.day1_to_day2_accuracy_pct == pytest.approx(100.0)
    assert (
        champ_shift.mean_cross_campaign_accuracy_pct
        > base_shift.mean_cross_campaign_accuracy_pct
    )


def test_trained_model_persistence_roundtrip_and_fp32_inference(
    processed_df,
    tmp_path: Path,
) -> None:
    std_model = train_batch_model(processed_df, BatchMode.STANDARD)
    chr_model = train_batch_model(processed_df, BatchMode.CHERRY)

    combined_flash = std_model.estimated_flash_kb + chr_model.estimated_flash_kb
    assert combined_flash < 64.0

    manifest_path = save_model_bundle(
        {BatchMode.STANDARD: std_model, BatchMode.CHERRY: chr_model},
        {"note": "unit-test"},
        tmp_path,
    )
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["models"]) == {"standard", "cherry"}

    reloaded_std = load_trained_model(BatchMode.STANDARD, tmp_path)
    reloaded_chr = load_trained_model(BatchMode.CHERRY, tmp_path)

    std_sub = processed_df[processed_df["batch_mode"] == "standard"].head(10)
    assert np.allclose(
        std_model.predict_batch_proba(std_sub),
        reloaded_std.predict_batch_proba(std_sub),
        atol=1e-7,
    )

    chr_row = processed_df[processed_df["batch_mode"] == "cherry"].iloc[0]
    feat_map = {col: float(chr_row[col]) for col in reloaded_chr.feature_columns}
    p_orig = chr_model.predict_single_proba(feat_map)
    p_reload = reloaded_chr.predict_single_proba(feat_map)
    assert set(p_reload) == {5, 6, 7}
    for gid in (5, 6, 7):
        assert p_orig[gid] == pytest.approx(p_reload[gid], abs=1e-7)


def test_ablation_benchmark_covers_all_feature_sets_and_models(processed_df) -> None:
    report = run_ablation_benchmark(processed_df)
    assert len(report.entries) == 15
