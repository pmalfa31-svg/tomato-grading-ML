"""IEC 61131-3 Structured Text export, syntax structure, and 291-fruit FP32 parity tests."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tomato_grading.dataset import build_feature_dataset
from tomato_grading.domain import BatchMode
from tomato_grading.iec61131 import (
    IecExportSummary,
    export_iec61131_structured_text,
    parse_and_simulate_st_forest,
    simulate_st_decision,
)
from tomato_grading.modeling import TrainedBatchModel, train_batch_model
from tomato_grading.recipes import BUYER_PRESETS, evaluate_sorting_decision
from tomato_grading.schema import resolve_repo_root


@pytest.fixture(scope="module")
def dataset_and_models() -> tuple[pd.DataFrame, TrainedBatchModel, TrainedBatchModel]:
    """Build the 291-fruit feature dataset and train Standard and Cherry ensembles."""
    df = build_feature_dataset(resolve_repo_root())[0]
    std_model = train_batch_model(df, BatchMode.STANDARD)
    chr_model = train_batch_model(df, BatchMode.CHERRY)
    return df, std_model, chr_model


def test_export_iec61131_structured_text_keywords_and_safety_invariants(
    dataset_and_models: tuple[pd.DataFrame, TrainedBatchModel, TrainedBatchModel],
    tmp_path: Path,
) -> None:
    _, std_model, chr_model = dataset_and_models
    summary = export_iec61131_structured_text(std_model, chr_model, tmp_path)

    assert isinstance(summary, IecExportSummary)
    assert summary.st_path == tmp_path / "TomatoSortingFB.st"
    assert summary.st_path.exists()
    assert summary.standard_nodes == std_model.total_tree_nodes
    assert summary.cherry_nodes == chr_model.total_tree_nodes
    assert summary.standard_leaves > 0
    assert summary.cherry_leaves > 0
    assert summary.total_lines > 150
    assert summary.size_kb > 5.0

    st_text = summary.st_path.read_text(encoding="utf-8")

    required_keywords = (
        "TYPE",
        "ST_TgSortingRecipe",
        "ST_TgDecision",
        "STRUCT",
        "END_STRUCT",
        "END_TYPE",
        "FUNCTION_BLOCK FB_TomatoSorter",
        "VAR_INPUT",
        "VAR_OUTPUT",
        "VAR CONSTANT",
        "WHILE",
        "END_WHILE",
        "END_FUNCTION_BLOCK",
        "STD_TREE_ROOTS",
        "STD_NODE_THRESH",
        "STD_NODE_FEAT",
        "STD_NODE_RIGHT_OR_LEAF",
        "STD_LEAF_PROBS",
        "CHR_TREE_ROOTS",
        "CHR_NODE_THRESH",
        "CHR_NODE_FEAT",
        "CHR_NODE_RIGHT_OR_LEAF",
        "CHR_LEAF_PROBS",
        "WHILE (feat_idx >= 0) AND (depth_steps < 64) DO",
    )
    for keyword in required_keywords:
        assert keyword in st_text, f"Missing required IEC 61131-3 construct: {keyword!r}"

    # Verify zero pointers, zero dynamic allocation, and zero C-style float 'f' suffixes
    assert "POINTER TO" not in st_text
    assert "REFERENCE TO" not in st_text
    assert "__NEW" not in st_text
    assert re.search(r",\s*\]\s*;", st_text) is None
    assert re.search(r"\d+\.\d+f\b", st_text) is None


def test_st_forest_fp32_parity_across_all_268_standard_and_23_cherry_fruits(
    dataset_and_models: tuple[pd.DataFrame, TrainedBatchModel, TrainedBatchModel],
    tmp_path: Path,
) -> None:
    df, std_model, chr_model = dataset_and_models
    summary = export_iec61131_structured_text(std_model, chr_model, tmp_path)

    std_df = df[df["batch_mode"] == BatchMode.STANDARD.value].reset_index(drop=True)
    chr_df = df[df["batch_mode"] == BatchMode.CHERRY.value].reset_index(drop=True)
    assert len(std_df) == 268
    assert len(chr_df) == 23

    for batch_mode, model, sub_df in (
        (BatchMode.STANDARD, std_model, std_df),
        (BatchMode.CHERRY, chr_model, chr_df),
    ):
        x_f32 = sub_df[list(model.feature_columns)].to_numpy(dtype=np.float32)
        expected_probs = model.predict_batch_proba(x_f32)
        st_probs = parse_and_simulate_st_forest(summary.st_path, batch_mode, x_f32)

        assert st_probs.shape == expected_probs.shape
        np.testing.assert_allclose(st_probs, expected_probs, atol=1e-6, rtol=0.0)

        expected_argmax = np.argmax(expected_probs, axis=1)
        st_argmax = np.argmax(st_probs, axis=1)
        assert np.array_equal(st_argmax, expected_argmax)


def test_st_decision_precedence_matches_python_across_all_presets_and_edge_cases(
    dataset_and_models: tuple[pd.DataFrame, TrainedBatchModel, TrainedBatchModel],
    tmp_path: Path,
) -> None:
    df, std_model, chr_model = dataset_and_models
    summary = export_iec61131_structured_text(std_model, chr_model, tmp_path)
    models_by_mode = {
        BatchMode.STANDARD: std_model,
        BatchMode.CHERRY: chr_model,
    }

    for recipe in BUYER_PRESETS.values():
        model = models_by_mode[recipe.batch_mode]
        sub_df = df[df["batch_mode"] == recipe.batch_mode.value].reset_index(drop=True)
        x_f32 = sub_df[list(model.feature_columns)].to_numpy(dtype=np.float32)

        for idx in range(len(sub_df)):
            row = sub_df.iloc[idx]
            feat_vec = x_f32[idx]
            transit_len = float(row["transit_len"])
            valid_slices = int(row["valid_slices"])

            py_probs = model.predict_single_proba(feat_vec.tolist())
            py_dec = evaluate_sorting_decision(
                batch_mode=recipe.batch_mode,
                class_probabilities=py_probs,
                transit_len=transit_len,
                valid_slices=valid_slices,
                recipe=recipe,
            )
            st_dec = simulate_st_decision(
                st_path=summary.st_path,
                model_features=feat_vec,
                transit_len=transit_len,
                valid_slices=valid_slices,
                recipe=recipe,
            )

            assert st_dec.action == py_dec.action.plc_code
            assert st_dec.eject_valve_open is (py_dec.action.plc_code == 1)
            assert st_dec.reason == py_dec.reason.plc_code
            assert st_dec.predicted_grade_id == py_dec.predicted_grade_id
            assert st_dec.size_anomaly is py_dec.size_anomaly
            assert st_dec.confidence == pytest.approx(py_dec.confidence, abs=1e-6)
            if py_dec.ripeness_pct is None:
                assert st_dec.ripeness_pct == pytest.approx(-1.0, abs=1e-6)
            else:
                assert st_dec.ripeness_pct == pytest.approx(py_dec.ripeness_pct, abs=1e-4)

    # Verify INVALID_SCAN (reason=1) and LOW_CONFIDENCE (reason=3) precedence branches
    sample_vec = (
        df[df["batch_mode"] == BatchMode.STANDARD.value][list(std_model.feature_columns)]
        .to_numpy(dtype=np.float32)[0]
    )
    std_recipe = BUYER_PRESETS["retail_ready_red_orange"]
    invalid_dec = simulate_st_decision(
        st_path=summary.st_path,
        model_features=sample_vec,
        transit_len=18.0,
        valid_slices=0,
        recipe=std_recipe,
    )
    assert invalid_dec.action == 1
    assert invalid_dec.reason == 1

    strict_conf_recipe = BUYER_PRESETS["standard_commercial"].__class__(
        recipe_id="strict_conf",
        name="Strict Confidence",
        description="High confidence gate",
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=0.0,
        max_ripeness_pct=100.0,
        min_confidence=0.999999,
    )
    # Find a sample whose top probability is < 0.999999
    std_x = df[df["batch_mode"] == BatchMode.STANDARD.value][
        list(std_model.feature_columns)
    ].to_numpy(dtype=np.float32)
    std_probs = std_model.predict_batch_proba(std_x)
    uncertain_idx = int(np.argmin(np.max(std_probs, axis=1)))
    low_conf_dec = simulate_st_decision(
        st_path=summary.st_path,
        model_features=std_x[uncertain_idx],
        transit_len=20.0,
        valid_slices=15,
        recipe=strict_conf_recipe,
    )
    assert low_conf_dec.action == 1
    assert low_conf_dec.reason == 3


def test_export_rejects_mismatched_batch_modes_and_checks_guide_exists(
    dataset_and_models: tuple[pd.DataFrame, TrainedBatchModel, TrainedBatchModel],
    tmp_path: Path,
) -> None:
    _, std_model, chr_model = dataset_and_models
    with pytest.raises(ValueError, match="BatchMode.STANDARD"):
        export_iec61131_structured_text(chr_model, chr_model, tmp_path)
    with pytest.raises(ValueError, match="BatchMode.CHERRY"):
        export_iec61131_structured_text(std_model, std_model, tmp_path)

    guide_path = resolve_repo_root() / "plc" / "iec61131" / "README.md"
    assert guide_path.exists()
    guide_text = guide_path.read_text(encoding="utf-8")
    for platform in ("CODESYS v3.5", "Beckhoff TwinCAT 3", "Siemens TIA Portal"):
        assert platform in guide_text
