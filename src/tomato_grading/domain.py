"""Core optical sorting taxonomy and continuous ripeness index definitions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum


class BatchMode(StrEnum):
    """Operational line batch mode configured upstream per shift or lot."""

    STANDARD = "standard"
    CHERRY = "cherry"

    @property
    def plc_code(self) -> int:
        """Numeric enum representation used in the C/C++ PLC runtime."""
        return 0 if self is BatchMode.STANDARD else 1


@dataclass(frozen=True, slots=True)
class GradeSpec:
    """Canonical specification for one optical tomato sorting grade."""

    grade_id: int
    csv_prefix: str
    code: str
    name: str
    color_label: str
    batch_mode: BatchMode
    ordinal_stage: int | None
    ripeness_anchor_pct: float | None
    ripeness_band_pct: tuple[float, float] | None
    description: str


GRADES: tuple[GradeSpec, ...] = (
    GradeSpec(
        grade_id=0,
        csv_prefix="01",
        code="STD_GREEN",
        name="Green (Unripe)",
        color_label="Green",
        batch_mode=BatchMode.STANDARD,
        ordinal_stage=0,
        ripeness_anchor_pct=0.0,
        ripeness_band_pct=(0.0, 15.0),
        description="Unripe green standard tomato prior to color break.",
    ),
    GradeSpec(
        grade_id=1,
        csv_prefix="02",
        code="STD_BREAKER",
        name="Yellow-Green (Breaker)",
        color_label="Yellow-Green",
        batch_mode=BatchMode.STANDARD,
        ordinal_stage=1,
        ripeness_anchor_pct=25.0,
        ripeness_band_pct=(15.0, 40.0),
        description="Early breaker stage with first yellow-green chlorophyll fade.",
    ),
    GradeSpec(
        grade_id=2,
        csv_prefix="03",
        code="STD_TURNING",
        name="Orange-Yellow (Turning)",
        color_label="Orange-Yellow",
        batch_mode=BatchMode.STANDARD,
        ordinal_stage=2,
        ripeness_anchor_pct=50.0,
        ripeness_band_pct=(40.0, 65.0),
        description="Mid-turning fruit suitable for long-transit shelf ripening.",
    ),
    GradeSpec(
        grade_id=3,
        csv_prefix="04",
        code="STD_LIGHT_RED",
        name="Red-Orange (Light Red)",
        color_label="Red-Orange",
        batch_mode=BatchMode.STANDARD,
        ordinal_stage=3,
        ripeness_anchor_pct=75.0,
        ripeness_band_pct=(65.0, 85.0),
        description="Pre-ripe red-orange fruit ideal for retail distribution.",
    ),
    GradeSpec(
        grade_id=4,
        csv_prefix="05",
        code="STD_MATURE_RED",
        name="Full Red (Mature)",
        color_label="Full Red",
        batch_mode=BatchMode.STANDARD,
        ordinal_stage=4,
        ripeness_anchor_pct=100.0,
        ripeness_band_pct=(85.0, 100.0),
        description="Fully ripe red tomato ready for immediate consumption or processing.",
    ),
    GradeSpec(
        grade_id=5,
        csv_prefix="13",
        code="CHR_YELLOW",
        name="Yellow Cherry",
        color_label="Yellow",
        batch_mode=BatchMode.CHERRY,
        ordinal_stage=None,
        ripeness_anchor_pct=None,
        ripeness_band_pct=None,
        description="Yellow cherry cultivar.",
    ),
    GradeSpec(
        grade_id=6,
        csv_prefix="15",
        code="CHR_RED",
        name="Red Cherry",
        color_label="Red",
        batch_mode=BatchMode.CHERRY,
        ordinal_stage=None,
        ripeness_anchor_pct=None,
        ripeness_band_pct=None,
        description="Red cherry cultivar.",
    ),
    GradeSpec(
        grade_id=7,
        csv_prefix="16",
        code="CHR_DARK_GREEN",
        name="Dark Green Mottled Cherry",
        color_label="Dark Green Specialty",
        batch_mode=BatchMode.CHERRY,
        ordinal_stage=None,
        ripeness_anchor_pct=None,
        ripeness_band_pct=None,
        description="Dark-green mottled gourmet specialty cherry cultivar.",
    ),
)

GRADE_BY_ID: dict[int, GradeSpec] = {spec.grade_id: spec for spec in GRADES}
GRADE_BY_PREFIX: dict[str, GradeSpec] = {spec.csv_prefix: spec for spec in GRADES}


def grades_for_batch(batch_mode: BatchMode) -> tuple[GradeSpec, ...]:
    """Return all GradeSpec entries belonging to the given BatchMode."""
    return tuple(spec for spec in GRADES if spec.batch_mode is batch_mode)


def grade_ids_for_batch(batch_mode: BatchMode) -> tuple[int, ...]:
    """Return sorted grade IDs belonging to the given BatchMode."""
    return tuple(spec.grade_id for spec in grades_for_batch(batch_mode))


def grades_to_bitmask(grade_ids: Iterable[int]) -> int:
    """Convert an iterable of grade IDs (0..7) into an 8-bit PLC bitmask."""
    mask = 0
    for gid in grade_ids:
        if gid not in GRADE_BY_ID:
            raise ValueError(f"Unknown grade_id: {gid!r} (expected 0..7)")
        mask |= 1 << gid
    return mask


def all_grades_mask_for_batch(batch_mode: BatchMode) -> int:
    """Return the bitmask enabling every grade valid for the given BatchMode."""
    return grades_to_bitmask(grade_ids_for_batch(batch_mode))


def describe_ripeness_color(
    ripeness_pct: float | None,
    batch_mode: BatchMode = BatchMode.STANDARD,
) -> str | None:
    """Map a continuous ripeness percentage (0..100) to a Standard tomato color stage."""
    if batch_mode is BatchMode.CHERRY or ripeness_pct is None:
        return None
    if not (0.0 <= ripeness_pct <= 100.0):
        raise ValueError(f"ripeness_pct must be in [0, 100], got {ripeness_pct}")

    if ripeness_pct < 15.0:
        return "Green"
    if ripeness_pct < 40.0:
        return "Yellow-Green"
    if ripeness_pct < 65.0:
        return "Orange-Yellow"
    if ripeness_pct < 85.0:
        return "Red-Orange"
    return "Full Red"


def compute_ripeness_pct(
    class_probabilities: Mapping[int, float],
    batch_mode: BatchMode,
) -> float | None:
    """
    Compute the expected continuous ripeness percentage in [0.0, 100.0] for Standard batches.

    Returns None for BatchMode.CHERRY because cherry grades represent distinct cultivar
    colors (Yellow, Red, Dark Green Specialty) selected by color rather than ripeness %.
    """
    if not class_probabilities:
        raise ValueError("class_probabilities cannot be empty")

    valid_ids = set(grade_ids_for_batch(batch_mode))
    weighted_sum = 0.0
    total_prob = 0.0

    for grade_id, prob in class_probabilities.items():
        if grade_id not in valid_ids:
            raise ValueError(
                f"Grade ID {grade_id} is invalid for batch_mode={batch_mode.value!r} "
                f"(valid: {sorted(valid_ids)})"
            )
        if prob < 0.0:
            raise ValueError(f"Probability for grade {grade_id} cannot be negative: {prob}")
        spec = GRADE_BY_ID[grade_id]
        if spec.ripeness_anchor_pct is not None:
            weighted_sum += prob * spec.ripeness_anchor_pct
        total_prob += prob

    if total_prob <= 0.0:
        raise ValueError("Total probability mass must be strictly positive")

    if batch_mode is BatchMode.CHERRY:
        return None

    ripeness = weighted_sum / total_prob
    return max(0.0, min(100.0, ripeness))
