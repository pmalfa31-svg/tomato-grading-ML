"""Unit tests for canonical grade taxonomy, continuous ripeness index, and buyer recipes."""

from __future__ import annotations

import pytest

from tomato_grading.domain import (
    GRADE_BY_ID,
    GRADE_BY_PREFIX,
    GRADES,
    BatchMode,
    all_grades_mask_for_batch,
    compute_ripeness_pct,
    describe_ripeness_color,
    grade_ids_for_batch,
    grades_to_bitmask,
)
from tomato_grading.recipes import (
    BUYER_PRESETS,
    DecisionAction,
    RejectionReason,
    SortingRecipe,
    check_batch_size_consistency,
    evaluate_sorting_decision,
    get_buyer_preset,
)


def test_taxonomy_covers_all_8_grades_and_unique_prefixes() -> None:
    assert len(GRADES) == 8
    assert [g.grade_id for g in GRADES] == list(range(8))
    assert len(GRADE_BY_PREFIX) == 8
    assert set(grade_ids_for_batch(BatchMode.STANDARD)) == {0, 1, 2, 3, 4}
    assert set(grade_ids_for_batch(BatchMode.CHERRY)) == {5, 6, 7}
    assert all(g.color_label for g in GRADES)


def test_batch_mode_plc_codes_are_distinct() -> None:
    assert BatchMode.STANDARD.plc_code == 0
    assert BatchMode.CHERRY.plc_code == 1


def test_standard_ripeness_anchors_are_quarters_and_cherry_has_none() -> None:
    std_anchors = [GRADE_BY_ID[gid].ripeness_anchor_pct for gid in range(5)]
    assert std_anchors == [0.0, 25.0, 50.0, 75.0, 100.0]

    for gid in (5, 6, 7):
        assert GRADE_BY_ID[gid].ripeness_anchor_pct is None
        assert GRADE_BY_ID[gid].ripeness_band_pct is None
    assert GRADE_BY_ID[7].color_label == "Dark Green Specialty"


def test_describe_ripeness_color_maps_standard_and_returns_none_for_cherry() -> None:
    assert describe_ripeness_color(0.0, BatchMode.STANDARD) == "Green"
    assert describe_ripeness_color(25.0, BatchMode.STANDARD) == "Yellow-Green"
    assert describe_ripeness_color(50.0, BatchMode.STANDARD) == "Orange-Yellow"
    assert describe_ripeness_color(75.0, BatchMode.STANDARD) == "Red-Orange"
    assert describe_ripeness_color(100.0, BatchMode.STANDARD) == "Full Red"
    assert describe_ripeness_color(50.0, BatchMode.CHERRY) is None
    assert describe_ripeness_color(None, BatchMode.STANDARD) is None
    with pytest.raises(ValueError, match="ripeness_pct"):
        describe_ripeness_color(120.0, BatchMode.STANDARD)


def test_grades_to_bitmask_and_invalid_grade() -> None:
    assert grades_to_bitmask([3, 4]) == 0b00011000
    assert all_grades_mask_for_batch(BatchMode.STANDARD) == 0b00011111
    assert all_grades_mask_for_batch(BatchMode.CHERRY) == 0b11100000
    with pytest.raises(ValueError, match="Unknown grade_id"):
        grades_to_bitmask([9])


def test_compute_ripeness_pct_for_standard_and_none_for_cherry() -> None:
    pct = compute_ripeness_pct({2: 0.5, 3: 0.5}, BatchMode.STANDARD)
    assert pct == pytest.approx(62.5)
    assert compute_ripeness_pct({4: 1.0}, BatchMode.STANDARD) == pytest.approx(100.0)
    assert compute_ripeness_pct({3: 2.0, 4: 2.0}, BatchMode.STANDARD) == pytest.approx(87.5)
    assert compute_ripeness_pct({7: 1.0}, BatchMode.CHERRY) is None


def test_compute_ripeness_pct_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_ripeness_pct({}, BatchMode.STANDARD)
    with pytest.raises(ValueError, match="invalid"):
        compute_ripeness_pct({5: 1.0}, BatchMode.STANDARD)
    with pytest.raises(ValueError, match="negative"):
        compute_ripeness_pct({4: -0.1, 3: 1.1}, BatchMode.STANDARD)
    with pytest.raises(ValueError, match="positive"):
        compute_ripeness_pct({0: 0.0, 1: 0.0}, BatchMode.STANDARD)


def test_batch_size_consistency_exact_boundary_at_12() -> None:
    assert check_batch_size_consistency(BatchMode.CHERRY, 12.0) is True
    assert check_batch_size_consistency(BatchMode.CHERRY, 12.1) is False
    assert check_batch_size_consistency(BatchMode.STANDARD, 12.0) is False
    assert check_batch_size_consistency(BatchMode.STANDARD, 12.1) is True


def test_canning_sauce_preset_requires_full_red_90_percent() -> None:
    recipe = get_buyer_preset("canning_sauce_red")
    dec_light_red = evaluate_sorting_decision(
        BatchMode.STANDARD, {3: 1.0}, transit_len=24.0, valid_slices=7, recipe=recipe
    )
    assert dec_light_red.action is DecisionAction.EJECT
    assert dec_light_red.reason is RejectionReason.BELOW_MIN_RIPENESS
    assert dec_light_red.predicted_color_label == "Red-Orange"

    dec_mature = evaluate_sorting_decision(
        BatchMode.STANDARD, {4: 1.0}, transit_len=24.0, valid_slices=7, recipe=recipe
    )
    assert dec_mature.action is DecisionAction.KEEP
    assert dec_mature.ripeness_color_stage == "Full Red"


def test_field_threshold_70_percent_keeps_red_orange_and_full_red() -> None:
    recipe = get_buyer_preset("retail_ready_red_orange").with_ripeness_window(70.0, 100.0)

    dec_light_red = evaluate_sorting_decision(
        BatchMode.STANDARD, {3: 1.0}, transit_len=24.0, valid_slices=7, recipe=recipe
    )
    assert dec_light_red.action is DecisionAction.KEEP
    assert dec_light_red.reason is RejectionReason.NONE
    assert dec_light_red.ripeness_color_stage == "Red-Orange"

    dec_red = evaluate_sorting_decision(
        BatchMode.STANDARD, {4: 1.0}, transit_len=24.0, valid_slices=7, recipe=recipe
    )
    assert dec_red.action is DecisionAction.KEEP

    dec_turning = evaluate_sorting_decision(
        BatchMode.STANDARD, {2: 1.0}, transit_len=24.0, valid_slices=7, recipe=recipe
    )
    assert dec_turning.action is DecisionAction.EJECT
    assert dec_turning.reason is RejectionReason.BELOW_MIN_RIPENESS

    dec_exact_70 = evaluate_sorting_decision(
        BatchMode.STANDARD, {2: 0.2, 3: 0.8}, transit_len=24.0, valid_slices=7, recipe=recipe
    )
    assert dec_exact_70.ripeness_pct == pytest.approx(70.0)
    assert dec_exact_70.action is DecisionAction.KEEP

    dec_below_70 = evaluate_sorting_decision(
        BatchMode.STANDARD, {2: 0.3, 3: 0.7}, transit_len=24.0, valid_slices=7, recipe=recipe
    )
    assert dec_below_70.ripeness_pct == pytest.approx(67.5)
    assert dec_below_70.action is DecisionAction.EJECT
    assert dec_below_70.reason is RejectionReason.BELOW_MIN_RIPENESS


def test_standard_commercial_preset_keeps_orange_yellow_to_red() -> None:
    recipe = get_buyer_preset("standard_commercial")
    assert evaluate_sorting_decision(
        BatchMode.STANDARD, {2: 1.0}, transit_len=20.0, valid_slices=6, recipe=recipe
    ).action is DecisionAction.KEEP
    assert evaluate_sorting_decision(
        BatchMode.STANDARD, {1: 1.0}, transit_len=20.0, valid_slices=6, recipe=recipe
    ).reason is RejectionReason.GRADE_EXCLUDED


def test_export_band_ejects_overripe_full_red() -> None:
    recipe = get_buyer_preset("export_long_shelf_life")
    dec_mature = evaluate_sorting_decision(
        BatchMode.STANDARD, {4: 1.0}, transit_len=24.0, valid_slices=7, recipe=recipe
    )
    assert dec_mature.action is DecisionAction.EJECT
    assert dec_mature.reason is RejectionReason.GRADE_EXCLUDED

    band_only = SortingRecipe(
        recipe_id="band_only",
        name="Band Only",
        description="Test upper cap",
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=40.0,
        max_ripeness_pct=85.0,
        allowed_grades_mask=all_grades_mask_for_batch(BatchMode.STANDARD),
    )
    dec_overripe = evaluate_sorting_decision(
        BatchMode.STANDARD, {4: 1.0}, transit_len=24.0, valid_slices=7, recipe=band_only
    )
    assert dec_overripe.action is DecisionAction.EJECT
    assert dec_overripe.reason is RejectionReason.ABOVE_MAX_RIPENESS


def test_cherry_cultivar_presets_select_by_color_with_no_ripeness_pct() -> None:
    red_only = get_buyer_preset("cherry_red_only")
    assert red_only.allowed_grade_ids == (6,)
    dec_red = evaluate_sorting_decision(
        BatchMode.CHERRY, {6: 1.0}, transit_len=8.0, valid_slices=4, recipe=red_only
    )
    assert dec_red.action is DecisionAction.KEEP
    assert dec_red.ripeness_pct is None
    assert dec_red.ripeness_color_stage is None
    assert dec_red.predicted_color_label == "Red"

    assert evaluate_sorting_decision(
        BatchMode.CHERRY, {5: 1.0}, transit_len=8.0, valid_slices=4, recipe=red_only
    ).reason is RejectionReason.GRADE_EXCLUDED

    dark_green_spec = get_buyer_preset("cherry_dark_green_specialty")
    assert dark_green_spec.allowed_grade_ids == (7,)
    dec_dg = evaluate_sorting_decision(
        BatchMode.CHERRY, {7: 1.0}, transit_len=8.0, valid_slices=4, recipe=dark_green_spec
    )
    assert dec_dg.action is DecisionAction.KEEP
    assert dec_dg.predicted_color_label == "Dark Green Specialty"
    assert dec_dg.ripeness_pct is None

    custom_dg_red = SortingRecipe.for_cherry_colors([6, 7])
    assert custom_dg_red.allowed_grade_ids == (6, 7)
    assert evaluate_sorting_decision(
        BatchMode.CHERRY, {7: 1.0}, transit_len=8.0, valid_slices=4, recipe=custom_dg_red
    ).action is DecisionAction.KEEP
    assert evaluate_sorting_decision(
        BatchMode.CHERRY, {5: 1.0}, transit_len=8.0, valid_slices=4, recipe=custom_dg_red
    ).reason is RejectionReason.GRADE_EXCLUDED


def test_cherry_recipes_forbid_ripeness_percentages() -> None:
    with pytest.raises(ValueError, match="must not set ripeness percentages"):
        SortingRecipe(
            recipe_id="invalid_cherry_pct",
            name="Invalid Cherry",
            description="Should fail",
            batch_mode=BatchMode.CHERRY,
            min_ripeness_pct=70.0,
            max_ripeness_pct=100.0,
            allowed_grades_mask=grades_to_bitmask([6]),
        )

    cherry_preset = get_buyer_preset("cherry_red_yellow_mix")
    with pytest.raises(ValueError, match="Cannot set a ripeness percentage"):
        cherry_preset.with_ripeness_window(70.0, 100.0)

    toggled = cherry_preset.with_allowed_grades([5, 7])
    assert toggled.allowed_grade_ids == (5, 7)


def test_decision_precedence_invalid_scan_anomaly_and_low_confidence() -> None:
    recipe = SortingRecipe(
        recipe_id="strict_test",
        name="Strict Test",
        description="Test precedence",
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=70.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([3, 4]),
        min_confidence=0.60,
        eject_on_size_anomaly=True,
    )

    d_invalid = evaluate_sorting_decision(
        BatchMode.STANDARD, {4: 1.0}, transit_len=24.0, valid_slices=0, recipe=recipe
    )
    assert d_invalid.action is DecisionAction.EJECT
    assert d_invalid.reason is RejectionReason.INVALID_SCAN

    d_anomaly = evaluate_sorting_decision(
        BatchMode.STANDARD, {4: 1.0}, transit_len=12.0, valid_slices=5, recipe=recipe
    )
    assert d_anomaly.action is DecisionAction.EJECT
    assert d_anomaly.reason is RejectionReason.BATCH_SIZE_ANOMALY
    assert d_anomaly.size_anomaly is True

    d_conf = evaluate_sorting_decision(
        BatchMode.STANDARD,
        {0: 0.1, 1: 0.1, 2: 0.2, 3: 0.2, 4: 0.4},
        transit_len=24.0,
        valid_slices=6,
        recipe=recipe,
    )
    assert d_conf.action is DecisionAction.EJECT
    assert d_conf.reason is RejectionReason.LOW_CONFIDENCE


def test_size_anomaly_can_be_flagged_without_forcing_eject() -> None:
    recipe = SortingRecipe(
        recipe_id="warn_only_anomaly",
        name="Warn Only",
        description="Allow small standard fruits while still reporting size_anomaly",
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=70.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([3, 4]),
        eject_on_size_anomaly=False,
    )
    dec = evaluate_sorting_decision(
        BatchMode.STANDARD, {4: 1.0}, transit_len=11.0, valid_slices=5, recipe=recipe
    )
    assert dec.size_anomaly is True
    assert dec.action is DecisionAction.KEEP
    assert dec.reason is RejectionReason.NONE


def test_mismatched_batch_mode_raises_error() -> None:
    recipe = get_buyer_preset("cherry_red_only")
    with pytest.raises(ValueError, match="does not match"):
        evaluate_sorting_decision(
            BatchMode.STANDARD, {4: 1.0}, transit_len=24.0, valid_slices=6, recipe=recipe
        )


def test_all_nine_presets_and_plc_register_serialization() -> None:
    assert len(BUYER_PRESETS) == 9
    for recipe in BUYER_PRESETS.values():
        regs = recipe.to_plc_registers()
        assert regs["batch_mode"] in (0, 1)
        assert int(regs["allowed_grades_mask"]) > 0
        if recipe.batch_mode is BatchMode.STANDARD:
            assert regs["use_ripeness_window"] == 1
            min_r = float(regs["min_ripeness_pct"])
            max_r = float(regs["max_ripeness_pct"])
            assert 0.0 <= min_r <= max_r <= 100.0
        else:
            assert regs["use_ripeness_window"] == 0
            assert regs["min_ripeness_pct"] == -1.0
            assert regs["max_ripeness_pct"] == -1.0

    with pytest.raises(KeyError, match="Unknown buyer preset"):
        get_buyer_preset("nonexistent_preset")


def test_recipe_validation_rejects_invalid_windows_and_masks() -> None:
    with pytest.raises(ValueError, match="ripeness window"):
        SortingRecipe(
            recipe_id="bad_window",
            name="Bad",
            description="Bad",
            batch_mode=BatchMode.STANDARD,
            min_ripeness_pct=80.0,
            max_ripeness_pct=60.0,
        )
    with pytest.raises(ValueError, match="enables no grades"):
        SortingRecipe(
            recipe_id="bad_mask",
            name="Bad",
            description="Bad",
            batch_mode=BatchMode.CHERRY,
            min_ripeness_pct=None,
            max_ripeness_pct=None,
            allowed_grades_mask=grades_to_bitmask([0, 1]),
        )
