"""Tests validating the versioned sensor schema, campaign manifest, and raw CSVs."""

from __future__ import annotations

from tomato_grading.domain import GRADE_BY_ID
from tomato_grading.schema import (
    load_campaigns_manifest,
    load_sensor_schema,
    resolve_repo_root,
    validate_raw_data_against_schema,
)


def test_sensor_frame_schema_has_17_ordered_columns() -> None:
    schema = load_sensor_schema()
    assert schema.schema_version == "2.0.0"
    assert schema.delimiter == ";"
    assert schema.has_header is False
    assert schema.num_columns == 17
    assert len(schema.columns) == 17
    assert schema.column_names[0] == "channel_id"
    assert schema.column_names[4] == "transit_len"
    assert schema.column_names[15] == "hue"
    assert schema.column_names[16] == "validity_flag"


def test_campaigns_manifest_covers_both_field_campaigns() -> None:
    manifest = load_campaigns_manifest()
    assert len(manifest.campaigns) == 2
    campaign_ids = [c.campaign_id for c in manifest.campaigns]
    assert campaign_ids == ["campaign_2026_07_09_day1", "campaign_2026_07_10_day2"]
    assert len(manifest.all_files) == 10

    grade_ids_covered = {entry.grade_id for _, entry in manifest.all_files}
    assert grade_ids_covered == set(GRADE_BY_ID)


def test_all_raw_csv_files_pass_schema_validation() -> None:
    report = validate_raw_data_against_schema(resolve_repo_root())
    assert report.passed, [
        (r.relative_path, r.errors) for r in report.file_results if not r.passed
    ]
    assert len(report.file_results) == 10
    assert report.total_rows > 2500
    assert report.total_fruits > 300
