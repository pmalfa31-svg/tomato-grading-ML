"""Schema and campaign manifest loaders and raw telemetry validators."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tomato_grading.domain import GRADE_BY_ID, BatchMode

DEFAULT_SENSOR_SCHEMA_REL = Path("data/schema/sensor_frame_schema.json")
DEFAULT_CAMPAIGNS_MANIFEST_REL = Path("data/schema/campaigns_manifest.json")


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    """Contract for a single column inside the raw 17-column sensor telemetry CSV."""

    index: int
    name: str
    c_type: str
    unit: str
    role: str
    min_value: int
    max_value: int
    allowed_values: tuple[int, ...] | None
    description: str


@dataclass(frozen=True, slots=True)
class SensorFrameSchema:
    """Full versioned schema for raw optical sorter telemetry slices."""

    schema_version: str
    delimiter: str
    has_header: bool
    num_columns: int
    description: str
    columns: tuple[ColumnSpec, ...]

    @property
    def column_names(self) -> tuple[str, ...]:
        """Return ordered column names matching column indices 0..N-1."""
        return tuple(col.name for col in self.columns)


@dataclass(frozen=True, slots=True)
class CampaignFileEntry:
    """Metadata for a single raw CSV file belonging to an acquisition campaign."""

    relative_path: str
    csv_prefix: str
    grade_id: int
    batch_mode: BatchMode


@dataclass(frozen=True, slots=True)
class CampaignEntry:
    """Metadata for one field acquisition campaign."""

    campaign_id: str
    acquisition_date: str
    directory: str
    notes: str
    files: tuple[CampaignFileEntry, ...]


@dataclass(frozen=True, slots=True)
class CampaignsManifest:
    """Versioned registry of all field acquisition campaigns."""

    manifest_version: str
    description: str
    campaigns: tuple[CampaignEntry, ...]

    @property
    def all_files(self) -> tuple[tuple[str, CampaignFileEntry], ...]:
        """Return (campaign_id, file_entry) pairs across all campaigns."""
        return tuple(
            (campaign.campaign_id, file_entry)
            for campaign in self.campaigns
            for file_entry in campaign.files
        )


@dataclass(frozen=True, slots=True)
class FileValidationResult:
    """Validation outcome for a single raw CSV file."""

    campaign_id: str
    relative_path: str
    rows: int
    fruits_detected: int
    errors: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """True when zero schema violations occurred."""
        return len(self.errors) == 0


@dataclass(frozen=True, slots=True)
class SchemaValidationReport:
    """Aggregated validation report across the manifest and raw CSV files."""

    schema_version: str
    manifest_version: str
    file_results: tuple[FileValidationResult, ...]

    @property
    def passed(self) -> bool:
        """True when every declared raw CSV file passed schema validation."""
        return len(self.file_results) > 0 and all(item.passed for item in self.file_results)

    @property
    def total_rows(self) -> int:
        """Total telemetry rows validated across all files."""
        return sum(item.rows for item in self.file_results)

    @property
    def total_fruits(self) -> int:
        """Total fruit rising edges (frame_id == 1) observed across all files."""
        return sum(item.fruits_detected for item in self.file_results)


def resolve_repo_root(start: Path | None = None) -> Path:
    """Find repository root containing pyproject.toml and data/schema."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists() and (candidate / "data" / "schema").exists():
            return candidate
    return current


def load_sensor_schema(schema_path: Path | None = None) -> SensorFrameSchema:
    """Load and structurally validate sensor_frame_schema.json."""
    path = schema_path or (resolve_repo_root() / DEFAULT_SENSOR_SCHEMA_REL)
    raw = json.loads(path.read_text(encoding="utf-8"))

    cols = tuple(
        ColumnSpec(
            index=int(item["index"]),
            name=str(item["name"]),
            c_type=str(item["c_type"]),
            unit=str(item["unit"]),
            role=str(item["role"]),
            min_value=int(item["min_value"]),
            max_value=int(item["max_value"]),
            allowed_values=(
                tuple(int(v) for v in item["allowed_values"])
                if item.get("allowed_values") is not None
                else None
            ),
            description=str(item["description"]),
        )
        for item in raw["columns"]
    )
    num_columns = int(raw["num_columns"])
    if len(cols) != num_columns:
        raise ValueError(f"Expected {num_columns} columns in schema, found {len(cols)}")
    for expected_idx, col in enumerate(cols):
        if col.index != expected_idx:
            raise ValueError(f"Column index mismatch at position {expected_idx}: {col.index}")

    return SensorFrameSchema(
        schema_version=str(raw["schema_version"]),
        delimiter=str(raw["delimiter"]),
        has_header=bool(raw["has_header"]),
        num_columns=num_columns,
        description=str(raw["description"]),
        columns=cols,
    )


def load_campaigns_manifest(manifest_path: Path | None = None) -> CampaignsManifest:
    """Load and validate campaigns_manifest.json."""
    path = manifest_path or (resolve_repo_root() / DEFAULT_CAMPAIGNS_MANIFEST_REL)
    raw = json.loads(path.read_text(encoding="utf-8"))

    campaigns: list[CampaignEntry] = []
    for c_raw in raw["campaigns"]:
        files: list[CampaignFileEntry] = []
        for f_raw in c_raw["files"]:
            grade_id = int(f_raw["grade_id"])
            batch_mode = BatchMode(str(f_raw["batch_mode"]))
            if grade_id not in GRADE_BY_ID:
                raise ValueError(f"Unknown grade_id {grade_id} in campaigns manifest")
            if GRADE_BY_ID[grade_id].batch_mode is not batch_mode:
                raise ValueError(
                    f"Manifest batch_mode {batch_mode.value!r} mismatches grade {grade_id}"
                )
            files.append(
                CampaignFileEntry(
                    relative_path=str(f_raw["relative_path"]),
                    csv_prefix=str(f_raw["csv_prefix"]),
                    grade_id=grade_id,
                    batch_mode=batch_mode,
                )
            )
        campaigns.append(
            CampaignEntry(
                campaign_id=str(c_raw["campaign_id"]),
                acquisition_date=str(c_raw["acquisition_date"]),
                directory=str(c_raw["directory"]),
                notes=str(c_raw["notes"]),
                files=tuple(files),
            )
        )

    return CampaignsManifest(
        manifest_version=str(raw["manifest_version"]),
        description=str(raw["description"]),
        campaigns=tuple(campaigns),
    )


def validate_raw_data_against_schema(repo_root: Path | None = None) -> SchemaValidationReport:
    """Validate every raw CSV file declared in campaigns_manifest.json against the schema."""
    root = resolve_repo_root(repo_root)
    schema = load_sensor_schema(root / DEFAULT_SENSOR_SCHEMA_REL)
    manifest = load_campaigns_manifest(root / DEFAULT_CAMPAIGNS_MANIFEST_REL)

    results: list[FileValidationResult] = []
    for campaign_id, entry in manifest.all_files:
        csv_path = root / entry.relative_path
        errors: list[str] = []

        if not csv_path.exists():
            results.append(
                FileValidationResult(
                    campaign_id=campaign_id,
                    relative_path=entry.relative_path,
                    rows=0,
                    fruits_detected=0,
                    errors=(f"Missing raw CSV file: {csv_path}",),
                )
            )
            continue

        if not csv_path.name.startswith(f"{entry.csv_prefix}_"):
            errors.append(
                f"Filename {csv_path.name!r} does not start with expected prefix "
                f"{entry.csv_prefix}_"
            )

        header = 0 if schema.has_header else None
        df = pd.read_csv(csv_path, sep=schema.delimiter, header=header)

        if df.shape[1] != schema.num_columns:
            errors.append(
                f"Expected {schema.num_columns} columns, found {df.shape[1]}"
            )
        else:
            for col in schema.columns:
                series = df.iloc[:, col.index]
                if series.isna().any():
                    errors.append(f"Column {col.name} (idx {col.index}) contains NaN values")
                    continue
                if not pd.api.types.is_integer_dtype(series):
                    errors.append(f"Column {col.name} (idx {col.index}) is not integer dtype")
                    continue
                col_min = int(series.min())
                col_max = int(series.max())
                if col_min < col.min_value or col_max > col.max_value:
                    errors.append(
                        f"Column {col.name} out of bounds [{col.min_value}, {col.max_value}]: "
                        f"observed [{col_min}, {col_max}]"
                    )
                if col.allowed_values is not None:
                    observed = {int(v) for v in series.unique()}
                    unexpected = sorted(observed - set(col.allowed_values))
                    if unexpected:
                        errors.append(
                            f"Column {col.name} has unexpected values {unexpected}; "
                            f"allowed {list(col.allowed_values)}"
                        )

        fruits_detected = int((df.iloc[:, 1] == 1).sum()) if df.shape[1] > 1 else 0
        results.append(
            FileValidationResult(
                campaign_id=campaign_id,
                relative_path=entry.relative_path,
                rows=len(df),
                fruits_detected=fruits_detected,
                errors=tuple(errors),
            )
        )

    return SchemaValidationReport(
        schema_version=schema.schema_version,
        manifest_version=manifest.manifest_version,
        file_results=tuple(results),
    )
