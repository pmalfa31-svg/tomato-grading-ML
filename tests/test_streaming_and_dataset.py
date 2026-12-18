"""Unit and mathematical parity tests for the O(1) Welford streaming data engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tomato_grading.dataset import build_feature_dataset, export_processed_dataset
from tomato_grading.features import (
    ALL_FEATURE_COLUMNS,
    EPSILON,
    FEATURE_SETS,
    METADATA_COLUMNS,
)
from tomato_grading.schema import load_campaigns_manifest, resolve_repo_root
from tomato_grading.streaming import (
    MultiLaneStreamProcessor,
    RawSensorSlice,
    WelfordStats,
    encoder_delta_u16,
)


def _batch_pandas_reference_rows(repo_root: Path) -> list[dict[str, float]]:
    """Compute exact reference features via Pandas batch groupby for parity verification."""
    manifest = load_campaigns_manifest(repo_root / "data" / "schema" / "campaigns_manifest.json")
    channel_cols = {
        "ir1": 8,
        "ir2": 9,
        "green": 10,
        "red": 11,
        "blue": 12,
        "ir3": 13,
        "sat": 14,
        "hue": 15,
    }
    reference_rows: list[dict[str, float]] = []

    for _, entry in manifest.all_files:
        df = pd.read_csv(repo_root / entry.relative_path, sep=";", header=None)
        df["transit_id"] = (df[1] == 1).cumsum()

        for _, grp in df.groupby("transit_id"):
            valid = grp[grp[16] == 0]
            if len(valid) == 0:
                continue

            red = valid[11].astype(float)
            green = valid[10].astype(float)
            blue = valid[12].astype(float)
            ir1 = valid[8].astype(float)
            ir2 = valid[9].astype(float)
            ir3 = valid[13].astype(float)
            hue = valid[15].astype(float)

            vis_sum = red + green + blue + EPSILON
            r_chrom = red / vis_sum
            g_chrom = green / vis_sum
            rg_ndvi = (red - green) / (red + green + EPSILON)
            nir_vis_ndvi = (ir1 - red) / (ir1 + red + EPSILON)

            peak_pos = int(np.argmax(ir2.to_numpy()))

            row: dict[str, float] = {
                "transit_len": float(valid[4].iloc[0]),
                "valid_slices": float(len(valid)),
                "valid_slice_ratio": float(len(valid)) / float(max(1, int(grp[2].iloc[0]))),
            }
            for name, col_idx in channel_cols.items():
                series = valid[col_idx].astype(float)
                row[f"{name}_mean"] = float(series.mean())
                row[f"{name}_std"] = float(series.std(ddof=1)) if len(series) >= 2 else 0.0

            row["red_green_ratio"] = row["red_mean"] / (row["green_mean"] + EPSILON)
            row["ir1_ir2_ratio"] = row["ir1_mean"] / (row["ir2_mean"] + EPSILON)
            row["ir3_ir2_ratio"] = row["ir3_mean"] / (row["ir2_mean"] + EPSILON)
            row["r_chromaticity_mean"] = float(r_chrom.mean())
            row["r_chromaticity_std"] = float(r_chrom.std(ddof=1)) if len(r_chrom) >= 2 else 0.0
            row["g_chromaticity_mean"] = float(g_chrom.mean())
            row["g_chromaticity_std"] = float(g_chrom.std(ddof=1)) if len(g_chrom) >= 2 else 0.0
            row["rg_ndvi_mean"] = float(rg_ndvi.mean())
            row["rg_ndvi_std"] = float(rg_ndvi.std(ddof=1)) if len(rg_ndvi) >= 2 else 0.0
            row["nir_vis_ndvi_mean"] = float(nir_vis_ndvi.mean())
            row["nir_vis_ndvi_std"] = (
                float(nir_vis_ndvi.std(ddof=1)) if len(nir_vis_ndvi) >= 2 else 0.0
            )
            row["peak_hue"] = float(hue.iloc[peak_pos])
            row["peak_rg_ndvi"] = float(rg_ndvi.iloc[peak_pos])
            row["peak_ir3_ir2_ratio"] = float(ir3.iloc[peak_pos] / (ir2.iloc[peak_pos] + EPSILON))
            reference_rows.append(row)

    return reference_rows


def test_welford_streaming_matches_batch_pandas_across_all_291_real_fruits() -> None:
    root = resolve_repo_root()
    df_stream, summary = build_feature_dataset(root)
    ref_rows = _batch_pandas_reference_rows(root)

    assert len(df_stream) == len(ref_rows) == 291
    assert summary.valid_fruit_samples == 291

    for idx, ref in enumerate(ref_rows):
        stream_row = df_stream.iloc[idx]
        for col in ALL_FEATURE_COLUMNS:
            assert float(stream_row[col]) == pytest.approx(
                ref[col], rel=1e-10, abs=1e-10
            ), f"Mismatch at sample={stream_row['sample_id']} col={col}"


def test_dataset_summary_exact_counts_and_campaign_provenance() -> None:
    df, summary = build_feature_dataset(resolve_repo_root())

    assert summary.total_files == 10
    assert summary.total_raw_slices == 2647
    assert summary.total_transits == 365
    assert summary.discarded_belt_transits == 74
    assert summary.valid_fruit_samples == 291
    assert summary.partial_validity_samples == 158
    assert summary.single_valid_slice_samples == 4
    assert summary.truncated_transits == 0
    assert summary.samples_by_campaign == {
        "campaign_2026_07_09_day1": 231,
        "campaign_2026_07_10_day2": 60,
    }
    assert df[list(ALL_FEATURE_COLUMNS)].isna().sum().sum() == 0
    assert df[df["batch_mode"] == "standard"]["ripeness_target_pct"].isna().sum() == 0
    assert df[df["batch_mode"] == "cherry"]["ripeness_target_pct"].isna().all()
    assert df["sample_id"].is_unique

    # Verify Grade 0 and Grade 4 both preserve distinct Day 1 vs Day 2 provenance
    g0_counts = df[df["grade_id"] == 0]["campaign_id"].value_counts().to_dict()
    g4_counts = df[df["grade_id"] == 4]["campaign_id"].value_counts().to_dict()
    assert g0_counts == {"campaign_2026_07_09_day1": 40, "campaign_2026_07_10_day2": 19}
    assert g4_counts == {"campaign_2026_07_09_day1": 86, "campaign_2026_07_10_day2": 18}


def test_multilane_interleaved_slices_emit_immediately_without_cross_talk() -> None:
    proc = MultiLaneStreamProcessor()

    s_lane15_1 = RawSensorSlice(
        15, 1, 2, 100, 9, 160, 2, 1, 1000, 800, 500, 1200, 200, 1100, 8000, 100, 0
    )
    s_lane16_1 = RawSensorSlice(
        16, 1, 2, 200, 24, 270, 7, 1, 2000, 1600, 1500, 1400, 600, 2100, 6000, 1800, 0
    )
    s_lane15_2 = RawSensorSlice(
        15, 2, 2, 103, 9, 160, 2, 1, 1200, 1000, 700, 1400, 300, 1300, 8200, 120, 0
    )
    s_lane16_2 = RawSensorSlice(
        16, 2, 2, 203, 24, 270, 7, 1, 2200, 1800, 1700, 1600, 700, 2300, 6200, 1900, 0
    )

    assert proc.push_slice(s_lane15_1) == ()
    assert proc.push_slice(s_lane16_1) == ()

    out_15 = proc.push_slice(s_lane15_2)
    assert len(out_15) == 1
    assert out_15[0].channel_id == 15
    assert out_15[0].valid_slices == 2
    assert out_15[0].features["red_mean"] == pytest.approx(1300.0)
    assert out_15[0].features["transit_len"] == pytest.approx(9.0)

    out_16 = proc.push_slice(s_lane16_2)
    assert len(out_16) == 1
    assert out_16[0].channel_id == 16
    assert out_16[0].valid_slices == 2
    assert out_16[0].features["red_mean"] == pytest.approx(1500.0)
    assert out_16[0].features["transit_len"] == pytest.approx(24.0)
    assert proc.flush_all() == ()


def test_encoder_u16_wraparound_span_calculation() -> None:
    assert encoder_delta_u16(65530, 5) == 11
    assert encoder_delta_u16(100, 112) == 12

    proc = MultiLaneStreamProcessor()
    s1 = RawSensorSlice(
        15, 1, 2, 65530, 12, 50, 2, 1, 1000, 800, 500, 900, 200, 1000, 7000, 200, 0
    )
    s2 = RawSensorSlice(
        15, 2, 2, 5, 12, 50, 2, 1, 1000, 800, 500, 900, 200, 1000, 7000, 200, 0
    )
    assert proc.push_slice(s1) == ()
    out = proc.push_slice(s2)
    assert len(out) == 1
    assert out[0].enc_span_steps == 11


def test_truncated_transit_flushes_cleanly_on_unexpected_rising_edge() -> None:
    proc = MultiLaneStreamProcessor()
    s1 = RawSensorSlice(
        15, 1, 5, 100, 15, 200, 2, 1, 1000, 800, 500, 900, 200, 1000, 7000, 200, 0
    )
    s2 = RawSensorSlice(
        15, 2, 5, 103, 15, 200, 2, 1, 1100, 900, 600, 1000, 250, 1100, 7100, 210, 0
    )
    next_fruit = RawSensorSlice(
        15, 1, 1, 300, 9, 350, 2, 1, 2000, 1500, 400, 1800, 150, 2100, 9000, 80, 0
    )

    assert proc.push_slice(s1) == ()
    assert proc.push_slice(s2) == ()
    emitted = proc.push_slice(next_fruit)
    assert len(emitted) == 2

    truncated, completed = emitted
    assert truncated.truncated_transit is True
    assert truncated.raw_slices_seen == 2
    assert truncated.features["red_mean"] == pytest.approx(950.0)

    assert completed.truncated_transit is False
    assert completed.raw_slices_seen == 1
    assert completed.features["red_mean"] == pytest.approx(1800.0)


def test_welford_single_observation_has_zero_std() -> None:
    stats = WelfordStats()
    stats.update(42.5)
    assert stats.count == 1
    assert stats.mean == pytest.approx(42.5)
    assert stats.variance == 0.0
    assert stats.std == 0.0


def test_feature_sets_whitelist_has_zero_metadata_leakage() -> None:
    df, _ = build_feature_dataset(resolve_repo_root())
    metadata_set = set(METADATA_COLUMNS)
    for set_name, cols in FEATURE_SETS.items():
        assert metadata_set.isdisjoint(cols), f"Metadata leaked into {set_name}"
        assert set(cols).issubset(df.columns)

    invariant_cols = set(FEATURE_SETS["v2_invariant_spectral"])
    raw_adc_cols = {"ir1_mean", "ir2_mean", "green_mean", "red_mean", "blue_mean", "ir3_mean"}
    assert invariant_cols.isdisjoint(raw_adc_cols)


def test_export_processed_dataset_writes_to_tmp_path(tmp_path: Path) -> None:
    csv_path, summary_path = export_processed_dataset(
        repo_root=resolve_repo_root(),
        output_dir=tmp_path,
    )
    assert csv_path.exists()
    assert summary_path.exists()

    exported_df = pd.read_csv(csv_path)
    assert len(exported_df) == 291
    assert "campaign_id" in exported_df.columns
    assert "ripeness_target_pct" in exported_df.columns

    summary_json = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary_json["valid_fruit_samples"] == 291
    assert summary_json["discarded_belt_transits"] == 74
