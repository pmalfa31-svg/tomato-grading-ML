"""Industrial multi-spectral optical tomato grading and PLC recipe platform."""

from tomato_grading.domain import (
    GRADE_BY_ID,
    GRADE_BY_PREFIX,
    GRADES,
    BatchMode,
    GradeSpec,
    all_grades_mask_for_batch,
    compute_ripeness_pct,
    grade_ids_for_batch,
    grades_for_batch,
    grades_to_bitmask,
)
from tomato_grading.recipes import (
    BUYER_PRESETS,
    DecisionAction,
    RejectionReason,
    SortingDecision,
    SortingRecipe,
    check_batch_size_consistency,
    evaluate_sorting_decision,
    get_buyer_preset,
)
from tomato_grading.schema import (
    CampaignEntry,
    CampaignFileEntry,
    CampaignsManifest,
    ColumnSpec,
    SchemaValidationReport,
    SensorFrameSchema,
    load_campaigns_manifest,
    load_sensor_schema,
    validate_raw_data_against_schema,
)

__version__ = "2.0.0a1"

__all__ = [
    "BUYER_PRESETS",
    "BatchMode",
    "CampaignEntry",
    "CampaignFileEntry",
    "CampaignsManifest",
    "ColumnSpec",
    "DecisionAction",
    "GRADE_BY_ID",
    "GRADE_BY_PREFIX",
    "GRADES",
    "GradeSpec",
    "RejectionReason",
    "SchemaValidationReport",
    "SensorFrameSchema",
    "SortingDecision",
    "SortingRecipe",
    "__version__",
    "all_grades_mask_for_batch",
    "check_batch_size_consistency",
    "compute_ripeness_pct",
    "evaluate_sorting_decision",
    "get_buyer_preset",
    "grade_ids_for_batch",
    "grades_for_batch",
    "grades_to_bitmask",
    "load_campaigns_manifest",
    "load_sensor_schema",
    "validate_raw_data_against_schema",
]
