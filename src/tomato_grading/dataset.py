"""Campaign-aware O(1) streaming dataset builder and processed artifact exporter."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from tomato_grading.domain import GRADE_BY_ID
from tomato_grading.features import ALL_FEATURE_COLUMNS, METADATA_COLUMNS
from tomato_grading.schema import load_campaigns_manifest, resolve_repo_root
from tomato_grading.streaming import CompletedTransit, MultiLaneStreamProcessor, RawSensorSlice


@dataclass(frozen=True, slots=True)
class DatasetBuildSummary:
    """Audit summary emitted when building the streaming feature dataset."""

    total_files: int
    total_raw_slices: int
    total_transits: int
    discarded_belt_transits: int
    valid_fruit_samples: int
    partial_validity_samples: int
    single_valid_slice_samples: int
    truncated_transits: int
    samples_by_campaign: dict[str, int]
    samples_by_grade: dict[int, int]
    feature_columns: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to JSON-compatible dictionary."""
        return {
            "total_files": self.total_files,
            "total_raw_slices": self.total_raw_slices,
            "total_transits": self.total_transits,
            "discarded_belt_transits": self.discarded_belt_transits,
            "valid_fruit_samples": self.valid_fruit_samples,
            "partial_validity_samples": self.partial_validity_samples,
            "single_valid_slice_samples": self.single_valid_slice_samples,
            "truncated_transits": self.truncated_transits,
            "samples_by_campaign": dict(self.samples_by_campaign),
            "samples_by_grade": {str(k): v for k, v in sorted(self.samples_by_grade.items())},
            "feature_columns": list(self.feature_columns),
        }


def stream_csv_file(csv_path: Path, delimiter: str = ";") -> Iterator[CompletedTransit]:
    """Stream one raw telemetry CSV slice-by-slice in O(1) memory."""
    processor = MultiLaneStreamProcessor()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        for row in reader:
            if not row:
                continue
            raw_slice = RawSensorSlice.from_row(row)
            yield from processor.push_slice(raw_slice)
    yield from processor.flush_all()


def build_feature_dataset(
    repo_root: Path | None = None,
) -> tuple[pd.DataFrame, DatasetBuildSummary]:
    """
    Stream all campaign CSVs defined in campaigns_manifest.json into an in-memory DataFrame.

    Does not write anything to disk; use export_processed_dataset() to persist artifacts.
    """
    root = resolve_repo_root(repo_root)
    manifest = load_campaigns_manifest(root / "data" / "schema" / "campaigns_manifest.json")
    campaign_dates = {c.campaign_id: c.acquisition_date for c in manifest.campaigns}

    records: list[dict[str, Any]] = []
    samples_by_campaign: dict[str, int] = {c.campaign_id: 0 for c in manifest.campaigns}
    samples_by_grade: dict[int, int] = {}

    total_raw_slices = 0
    total_transits = 0
    discarded_belt_transits = 0
    partial_validity_samples = 0
    single_valid_slice_samples = 0
    truncated_transits = 0
    sample_counter = 0

    for campaign_id, entry in manifest.all_files:
        csv_path = root / entry.relative_path
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing campaign CSV: {csv_path}")

        grade_spec = GRADE_BY_ID[entry.grade_id]
        acq_date = campaign_dates[campaign_id]

        for transit in stream_csv_file(csv_path, delimiter=";"):
            total_raw_slices += transit.raw_slices_seen
            total_transits += 1
            if transit.truncated_transit:
                truncated_transits += 1

            if not transit.is_valid_fruit:
                discarded_belt_transits += 1
                continue

            sample_counter += 1
            if transit.valid_slices < transit.raw_slices_seen:
                partial_validity_samples += 1
            if transit.valid_slices == 1:
                single_valid_slice_samples += 1

            samples_by_campaign[campaign_id] = samples_by_campaign.get(campaign_id, 0) + 1
            samples_by_grade[entry.grade_id] = samples_by_grade.get(entry.grade_id, 0) + 1

            row: dict[str, Any] = {
                "sample_id": f"tomato_{sample_counter:04d}",
                "campaign_id": campaign_id,
                "acquisition_date": acq_date,
                "source_file": entry.relative_path,
                "batch_mode": entry.batch_mode.value,
                "grade_id": entry.grade_id,
                "grade_code": grade_spec.code,
                "color_label": grade_spec.color_label,
                "ripeness_target_pct": grade_spec.ripeness_anchor_pct,
                "channel_id": transit.channel_id,
                "nozzle_id": transit.nozzle_id,
                "enc_start": transit.enc_start,
                "enc_end": transit.enc_end,
                "enc_span_steps": transit.enc_span_steps,
                "enc_eject_trigger": transit.enc_eject_trigger,
                "status_flag_mask": transit.status_flag_mask,
                "total_frames": transit.total_frames,
            }
            for col in ALL_FEATURE_COLUMNS:
                row[col] = transit.features[col]
            records.append(row)

    ordered_columns = [*METADATA_COLUMNS, *ALL_FEATURE_COLUMNS]
    df = pd.DataFrame.from_records(records, columns=ordered_columns)

    summary = DatasetBuildSummary(
        total_files=len(manifest.all_files),
        total_raw_slices=total_raw_slices,
        total_transits=total_transits,
        discarded_belt_transits=discarded_belt_transits,
        valid_fruit_samples=len(df),
        partial_validity_samples=partial_validity_samples,
        single_valid_slice_samples=single_valid_slice_samples,
        truncated_transits=truncated_transits,
        samples_by_campaign=samples_by_campaign,
        samples_by_grade=samples_by_grade,
        feature_columns=ALL_FEATURE_COLUMNS,
    )
    return df, summary


def export_processed_dataset(
    repo_root: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Build the v2 streaming feature dataset and write CSV + summary JSON to disk."""
    root = resolve_repo_root(repo_root)
    target_dir = output_dir if output_dir is not None else (root / "data" / "processed")
    target_dir.mkdir(parents=True, exist_ok=True)

    df, summary = build_feature_dataset(root)
    csv_path = target_dir / "tomato_features_v2.csv"
    summary_path = target_dir / "dataset_summary.json"

    df.to_csv(csv_path, index=False, float_format="%.8f")
    summary_path.write_text(json.dumps(summary.to_dict(), indent=2) + "\n", encoding="utf-8")
    return csv_path, summary_path
