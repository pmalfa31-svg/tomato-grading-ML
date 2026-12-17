"""Canonical feature registry and metadata column isolation guards."""

from __future__ import annotations

EPSILON: float = 1e-5

METADATA_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "campaign_id",
    "acquisition_date",
    "source_file",
    "batch_mode",
    "grade_id",
    "grade_code",
    "color_label",
    "ripeness_target_pct",
    "channel_id",
    "nozzle_id",
    "enc_start",
    "enc_end",
    "enc_span_steps",
    "enc_eject_trigger",
    "status_flag_mask",
    "total_frames",
)

V1_LEGACY_18_FEATURES: tuple[str, ...] = (
    "transit_len",
    "valid_slices",
    "ir1_mean",
    "ir2_mean",
    "green_mean",
    "red_mean",
    "blue_mean",
    "ir3_mean",
    "sat_mean",
    "hue_mean",
    "ir1_std",
    "green_std",
    "red_std",
    "sat_std",
    "hue_std",
    "red_green_ratio",
    "ir1_ir2_ratio",
    "ir3_ir2_ratio",
)

V2_INVARIANT_SPECTRAL_FEATURES: tuple[str, ...] = (
    "valid_slice_ratio",
    "hue_mean",
    "hue_std",
    "sat_mean",
    "sat_std",
    "red_green_ratio",
    "ir1_ir2_ratio",
    "ir3_ir2_ratio",
    "r_chromaticity_mean",
    "r_chromaticity_std",
    "g_chromaticity_mean",
    "g_chromaticity_std",
    "rg_ndvi_mean",
    "rg_ndvi_std",
    "nir_vis_ndvi_mean",
    "peak_hue",
    "peak_rg_ndvi",
    "peak_ir3_ir2_ratio",
)

V2_FULL_HYBRID_FEATURES: tuple[str, ...] = (
    # Kinematics & scan coverage
    "transit_len",
    "valid_slices",
    "valid_slice_ratio",
    # Raw channel means
    "ir1_mean",
    "ir2_mean",
    "green_mean",
    "red_mean",
    "blue_mean",
    "ir3_mean",
    "sat_mean",
    "hue_mean",
    # Raw channel standard deviations
    "ir1_std",
    "ir2_std",
    "green_std",
    "red_std",
    "blue_std",
    "ir3_std",
    "sat_std",
    "hue_std",
    # Illumination/gain-invariant spectral ratios & chromaticities
    "red_green_ratio",
    "ir1_ir2_ratio",
    "ir3_ir2_ratio",
    "r_chromaticity_mean",
    "r_chromaticity_std",
    "g_chromaticity_mean",
    "g_chromaticity_std",
    "rg_ndvi_mean",
    "rg_ndvi_std",
    "nir_vis_ndvi_mean",
    "nir_vis_ndvi_std",
    # Equatorial peak-IR2 slice signature
    "peak_hue",
    "peak_rg_ndvi",
    "peak_ir3_ir2_ratio",
)

ALL_FEATURE_COLUMNS: tuple[str, ...] = V2_FULL_HYBRID_FEATURES

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "v1_legacy_18": V1_LEGACY_18_FEATURES,
    "v2_invariant_spectral": V2_INVARIANT_SPECTRAL_FEATURES,
    "v2_full_hybrid": V2_FULL_HYBRID_FEATURES,
}

# Structural invariant: metadata / target columns must never overlap model features.
assert set(METADATA_COLUMNS).isdisjoint(ALL_FEATURE_COLUMNS)


def get_feature_columns(feature_set_name: str = "v2_full_hybrid") -> tuple[str, ...]:
    """Return the ordered feature column tuple for a named feature set."""
    if feature_set_name not in FEATURE_SETS:
        available = ", ".join(sorted(FEATURE_SETS))
        raise KeyError(f"Unknown feature set {feature_set_name!r}. Available: {available}")
    return FEATURE_SETS[feature_set_name]
