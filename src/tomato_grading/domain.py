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
    batch_mode: BatchMode
    ordinal_stage: int | None
    ripeness_anchor_pct: float
    ripeness_band_pct: tuple[float, float]
    description: str


GRADES: tuple[GradeSpec, ...] = (
    GradeSpec(
        grade_id=0,
        csv_prefix="01",
        code="STD_GREEN",
        name="Green (Unripe)",
        batch_mode=BatchMode.STANDARD,
        ordinal_stage=0,
        ripeness_anchor_pct=10.0,
        ripeness_band_pct=(0.0, 20.0),
        description="Unripe green standard tomato prior to color break.",
    ),
    GradeSpec(
        grade_id=1,
        csv_prefix="02",
        code="STD_BREAKER",
        name="Yellow-Green (Breaker)",
        batch_mode=BatchMode.STANDARD,
        ordinal_stage=1,
        ripeness_anchor_pct=30.0,
        ripeness_band_pct=(20.0, 42.0),
        description="Early breaker stage with first yellow-green chlorophyll fade.",
    ),
    GradeSpec(
        grade_id=2,
        csv_prefix="03",
        code="STD_TURNING",
        name="Orange-Yellow (Turning)",
        batch_mode=BatchMode.STANDARD,
        ordinal_stage=2,
        ripeness_anchor_pct=55.0,
        ripeness_band_pct=(42.0, 68.0),
        description="Mid-turning fruit suitable for long-transit shelf ripening.",
    ),
    GradeSpec(
        grade_id=3,
        csv_prefix="04",
        code="STD_LIGHT_RED",
        name="Red-Orange (Light Red)",
        batch_mode=BatchMode.STANDARD,
        ordinal_stage=3,
        ripeness_anchor_pct=78.0,
        ripeness_band_pct=(68.0, 88.0),
        description="Pre-ripe red-orange fruit ideal for retail distribution.",
    ),
    GradeSpec(
        grade_id=4,
        csv_prefix="05",
        code="STD_MATURE_RED",
        name="Mature Red",
        batch_mode=BatchMode.STANDARD,
        ordinal_stage=4,
        ripeness_anchor_pct=96.0,
        ripeness_band_pct=(88.0, 100.0),
        description="Fully ripe red tomato ready for immediate consumption or processing.",
    ),
    GradeSpec(
        grade_id=5,
        csv_prefix="13",
        code="CHR_YELLOW",
        name="Yellow Cherry",
        batch_mode=BatchMode.CHERRY,
        ordinal_stage=None,
        ripeness_anchor_pct=90.0,
        ripeness_band_pct=(75.0, 100.0),
        description="Ripe yellow cherry cultivar.",
    ),
    GradeSpec(
        grade_id=6,
        csv_prefix="15",
        code="CHR_RED",
        name="Red Cherry",
        batch_mode=BatchMode.CHERRY,
        ordinal_stage=None,
        ripeness_anchor_pct=95.0,
        ripeness_band_pct=(80.0, 100.0),
        description="Ripe red cherry cultivar.",
    ),
    GradeSpec(
        grade_id=7,
        csv_prefix="16",
        code="CHR_DARK_GREEN",
        name="Dark Green Mottled Cherry",
        batch_mode=BatchMode.CHERRY,
        ordinal_stage=None,
        ripeness_anchor_pct=20.0,
        ripeness_band_pct=(0.0, 45.0),
        description="Unripe or dark-mottled cherry tomato (specialty / reject case).",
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


def compute_ripeness_pct(
    class_probabilities: Mapping[int, float],
    batch_mode: BatchMode,
) -> float:
    """
    Compute the expected continuous ripeness percentage in [0.0, 100.0].

    Defined as the probability-weighted average of canonical grade ripeness
    anchors: sum_g P(g) * anchor_g, normalized by total probability mass.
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
        weighted_sum += prob * spec.ripeness_anchor_pct
        total_prob += prob

    if total_prob <= 0.0:
        raise ValueError("Total probability mass must be strictly positive")

    ripeness = weighted_sum / total_prob
    return max(0.0, min(100.0, ripeness))
