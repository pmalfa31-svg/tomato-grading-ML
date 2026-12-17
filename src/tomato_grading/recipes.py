"""Dynamic field buyer recipe engine and PLC sorting decision logic."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from tomato_grading.domain import (
    GRADE_BY_ID,
    BatchMode,
    all_grades_mask_for_batch,
    compute_ripeness_pct,
    grade_ids_for_batch,
    grades_to_bitmask,
)

DEFAULT_STANDARD_MIN_TRANSIT_LEN = 12.0
DEFAULT_CHERRY_MAX_TRANSIT_LEN = 12.0


class DecisionAction(StrEnum):
    """Final pneumatic actuator command for a scanned fruit."""

    KEEP = "keep"
    EJECT = "eject"

    @property
    def plc_code(self) -> int:
        """Numeric PLC actuator flag (0 = keep on belt, 1 = fire eject valve)."""
        return 0 if self is DecisionAction.KEEP else 1


class RejectionReason(StrEnum):
    """Deterministic diagnostic code explaining why a fruit was ejected."""

    NONE = "none"
    INVALID_SCAN = "invalid_scan"
    BATCH_SIZE_ANOMALY = "batch_size_anomaly"
    LOW_CONFIDENCE = "low_confidence"
    GRADE_EXCLUDED = "grade_excluded"
    BELOW_MIN_RIPENESS = "below_min_ripeness"
    ABOVE_MAX_RIPENESS = "above_max_ripeness"

    @property
    def plc_code(self) -> int:
        """Numeric PLC diagnostic code matching C/C++ enum order."""
        mapping = {
            RejectionReason.NONE: 0,
            RejectionReason.INVALID_SCAN: 1,
            RejectionReason.BATCH_SIZE_ANOMALY: 2,
            RejectionReason.LOW_CONFIDENCE: 3,
            RejectionReason.GRADE_EXCLUDED: 4,
            RejectionReason.BELOW_MIN_RIPENESS: 5,
            RejectionReason.ABOVE_MAX_RIPENESS: 6,
        }
        return mapping[self]


@dataclass(frozen=True, slots=True)
class SortingRecipe:
    """
    Buyer-configurable sorting recipe applied by the PLC runtime and HMI.

    Allows field operators to set continuous ripeness thresholds (e.g. keep
    fruits with ripeness >= 70%), upper export ripeness caps, grade bitmasks
    (e.g. red-only vs yellow+red cherry), and confidence/size safety guards.
    """

    recipe_id: str
    name: str
    description: str
    batch_mode: BatchMode
    min_ripeness_pct: float = 70.0
    max_ripeness_pct: float = 100.0
    allowed_grades_mask: int = 0xFF
    min_confidence: float = 0.0
    eject_on_size_anomaly: bool = True
    standard_min_transit_len: float = DEFAULT_STANDARD_MIN_TRANSIT_LEN
    cherry_max_transit_len: float = DEFAULT_CHERRY_MAX_TRANSIT_LEN

    def __post_init__(self) -> None:
        if not self.recipe_id.strip():
            raise ValueError("recipe_id must be non-empty")
        if not (0.0 <= self.min_ripeness_pct <= self.max_ripeness_pct <= 100.0):
            raise ValueError(
                f"Invalid ripeness window [{self.min_ripeness_pct}, {self.max_ripeness_pct}]; "
                "must satisfy 0 <= min <= max <= 100"
            )
        if not (0.0 <= self.min_confidence <= 1.0):
            raise ValueError(f"min_confidence must be in [0, 1], got {self.min_confidence}")
        if self.standard_min_transit_len < 0.0 or self.cherry_max_transit_len < 0.0:
            raise ValueError("Transit length thresholds must be non-negative")
        batch_mask = all_grades_mask_for_batch(self.batch_mode)
        if (self.allowed_grades_mask & batch_mask) == 0:
            raise ValueError(
                f"allowed_grades_mask=0x{self.allowed_grades_mask:02X} enables no grades for "
                f"batch_mode={self.batch_mode.value!r}"
            )

    def allows_grade(self, grade_id: int) -> bool:
        """Return True if the bitmask permits the specified grade ID."""
        if grade_id not in GRADE_BY_ID:
            return False
        return bool(self.allowed_grades_mask & (1 << grade_id))

    @property
    def allowed_grade_ids(self) -> tuple[int, ...]:
        """Return sorted grade IDs enabled by this recipe within its BatchMode."""
        return tuple(
            gid for gid in grade_ids_for_batch(self.batch_mode) if self.allows_grade(gid)
        )

    def with_ripeness_window(
        self,
        min_ripeness_pct: float,
        max_ripeness_pct: float | None = None,
    ) -> SortingRecipe:
        """Return a copy of this recipe with an updated ripeness threshold window."""
        return SortingRecipe(
            recipe_id=self.recipe_id,
            name=self.name,
            description=self.description,
            batch_mode=self.batch_mode,
            min_ripeness_pct=min_ripeness_pct,
            max_ripeness_pct=(
                self.max_ripeness_pct if max_ripeness_pct is None else max_ripeness_pct
            ),
            allowed_grades_mask=self.allowed_grades_mask,
            min_confidence=self.min_confidence,
            eject_on_size_anomaly=self.eject_on_size_anomaly,
            standard_min_transit_len=self.standard_min_transit_len,
            cherry_max_transit_len=self.cherry_max_transit_len,
        )

    def to_plc_registers(self) -> dict[str, int | float]:
        """Serialize recipe parameters into flat numeric fields matching the PLC C struct."""
        return {
            "batch_mode": self.batch_mode.plc_code,
            "min_ripeness_pct": float(self.min_ripeness_pct),
            "max_ripeness_pct": float(self.max_ripeness_pct),
            "allowed_grades_mask": int(self.allowed_grades_mask & 0xFF),
            "min_confidence": float(self.min_confidence),
            "eject_on_size_anomaly": 1 if self.eject_on_size_anomaly else 0,
            "standard_min_transit_len": float(self.standard_min_transit_len),
            "cherry_max_transit_len": float(self.cherry_max_transit_len),
        }


def check_batch_size_consistency(
    batch_mode: BatchMode,
    transit_len: float,
    standard_min_transit_len: float = DEFAULT_STANDARD_MIN_TRANSIT_LEN,
    cherry_max_transit_len: float = DEFAULT_CHERRY_MAX_TRANSIT_LEN,
) -> bool:
    """
    Verify physical transit_len compatibility with the declared batch mode.

    Uses strict '>' for standard batches because 10/23 cherry samples sit exactly
    at transit_len == 12 encoder steps; anything <= 12 in a standard batch is
    physically indistinguishable from a cherry tomato.
    """
    if batch_mode is BatchMode.STANDARD:
        return transit_len > standard_min_transit_len
    return transit_len <= cherry_max_transit_len


@dataclass(frozen=True, slots=True)
class SortingDecision:
    """Complete PLC sorting evaluation outcome for one scanned fruit."""

    action: DecisionAction
    reason: RejectionReason
    predicted_grade_id: int
    predicted_grade_code: str
    ripeness_pct: float
    confidence: float
    size_anomaly: bool


def evaluate_sorting_decision(
    batch_mode: BatchMode,
    class_probabilities: Mapping[int, float],
    transit_len: float,
    valid_slices: int,
    recipe: SortingRecipe,
) -> SortingDecision:
    """
    Evaluate model probabilities and physical kinematics against a SortingRecipe.

    Deterministic PLC decision precedence:
    1. INVALID_SCAN (valid_slices <= 0 or transit_len <= 0)
    2. BATCH_SIZE_ANOMALY (if recipe.eject_on_size_anomaly is enabled)
    3. LOW_CONFIDENCE (top class probability < recipe.min_confidence)
    4. GRADE_EXCLUDED (top grade bit unset in recipe.allowed_grades_mask)
    5. BELOW_MIN_RIPENESS (ripeness_pct < recipe.min_ripeness_pct)
    6. ABOVE_MAX_RIPENESS (ripeness_pct > recipe.max_ripeness_pct)
    7. KEEP
    """
    if recipe.batch_mode is not batch_mode:
        raise ValueError(
            f"Recipe batch_mode ({recipe.batch_mode.value}) does not match "
            f"active line batch_mode ({batch_mode.value})"
        )

    valid_ids = set(grade_ids_for_batch(batch_mode))
    if not class_probabilities:
        raise ValueError("class_probabilities cannot be empty")
    for gid, prob in class_probabilities.items():
        if gid not in valid_ids:
            raise ValueError(
                f"Grade ID {gid} does not belong to batch_mode={batch_mode.value!r}"
            )
        if prob < 0.0:
            raise ValueError(f"Negative probability {prob} for grade {gid}")

    total_prob = sum(class_probabilities.values())
    if total_prob <= 0.0:
        raise ValueError("Total probability mass must be strictly positive")

    normalized_probs = {gid: prob / total_prob for gid, prob in class_probabilities.items()}
    best_grade_id = max(
        sorted(normalized_probs),
        key=lambda gid: normalized_probs[gid],
    )
    confidence = normalized_probs[best_grade_id]
    ripeness_pct = compute_ripeness_pct(normalized_probs, batch_mode)
    grade_code = GRADE_BY_ID[best_grade_id].code

    size_anomaly = not check_batch_size_consistency(
        batch_mode=batch_mode,
        transit_len=transit_len,
        standard_min_transit_len=recipe.standard_min_transit_len,
        cherry_max_transit_len=recipe.cherry_max_transit_len,
    )

    if valid_slices <= 0 or transit_len <= 0.0:
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.INVALID_SCAN,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            ripeness_pct=ripeness_pct,
            confidence=confidence,
            size_anomaly=size_anomaly,
        )

    if size_anomaly and recipe.eject_on_size_anomaly:
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.BATCH_SIZE_ANOMALY,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            ripeness_pct=ripeness_pct,
            confidence=confidence,
            size_anomaly=True,
        )

    if confidence < recipe.min_confidence:
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.LOW_CONFIDENCE,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            ripeness_pct=ripeness_pct,
            confidence=confidence,
            size_anomaly=size_anomaly,
        )

    if not recipe.allows_grade(best_grade_id):
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.GRADE_EXCLUDED,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            ripeness_pct=ripeness_pct,
            confidence=confidence,
            size_anomaly=size_anomaly,
        )

    if ripeness_pct < recipe.min_ripeness_pct:
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.BELOW_MIN_RIPENESS,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            ripeness_pct=ripeness_pct,
            confidence=confidence,
            size_anomaly=size_anomaly,
        )

    if ripeness_pct > recipe.max_ripeness_pct:
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.ABOVE_MAX_RIPENESS,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            ripeness_pct=ripeness_pct,
            confidence=confidence,
            size_anomaly=size_anomaly,
        )

    return SortingDecision(
        action=DecisionAction.KEEP,
        reason=RejectionReason.NONE,
        predicted_grade_id=best_grade_id,
        predicted_grade_code=grade_code,
        ripeness_pct=ripeness_pct,
        confidence=confidence,
        size_anomaly=size_anomaly,
    )


BUYER_PRESETS: dict[str, SortingRecipe] = {
    "canning_sauce_red": SortingRecipe(
        recipe_id="canning_sauce_red",
        name="Canning / Sauce (Pure Mature Red)",
        description=(
            "Strict industrial processing spec: keep only fully mature red "
            "tomatoes (>= 86% ripeness)."
        ),
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=86.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([3, 4]),
    ),
    "retail_ready_red_orange": SortingRecipe(
        recipe_id="retail_ready_red_orange",
        name="Retail Ready (Red & Red-Orange)",
        description=(
            "Supermarket direct delivery: keep fruit with >= 70% ripeness "
            "(Red-Orange and Mature Red)."
        ),
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=70.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([2, 3, 4]),
    ),
    "standard_commercial": SortingRecipe(
        recipe_id="standard_commercial",
        name="Standard Commercial (Turning to Red)",
        description=(
            "Default fresh-market baseline keeping Turning, Red-Orange, "
            "and Mature Red (>= 45% ripeness)."
        ),
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=45.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([2, 3, 4]),
    ),
    "export_long_shelf_life": SortingRecipe(
        recipe_id="export_long_shelf_life",
        name="Export Long-Transit (Turning / Pink Band)",
        description=(
            "Cold-chain export band (45%-84% ripeness) avoiding unripe green "
            "and over-ripe soft red."
        ),
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=45.0,
        max_ripeness_pct=84.0,
        allowed_grades_mask=grades_to_bitmask([2, 3]),
    ),
    "cherry_red_only": SortingRecipe(
        recipe_id="cherry_red_only",
        name="Cherry — Red Cultivar Only",
        description="Packinghouse cherry line selecting exclusively ripe Red Cherry (grade 6).",
        batch_mode=BatchMode.CHERRY,
        min_ripeness_pct=75.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([6]),
    ),
    "cherry_yellow_only": SortingRecipe(
        recipe_id="cherry_yellow_only",
        name="Cherry — Yellow Cultivar Only",
        description=(
            "Specialty yellow cherry punnet line selecting exclusively "
            "Yellow Cherry (grade 5)."
        ),
        batch_mode=BatchMode.CHERRY,
        min_ripeness_pct=75.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([5]),
    ),
    "cherry_ripe_mix": SortingRecipe(
        recipe_id="cherry_ripe_mix",
        name="Cherry — Ripe Mix (Red + Yellow)",
        description=(
            "Mixed gourmet cherry tray keeping ripe Yellow and Red cherry "
            "while ejecting Dark Green."
        ),
        batch_mode=BatchMode.CHERRY,
        min_ripeness_pct=70.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([5, 6]),
    ),
}


def get_buyer_preset(recipe_id: str) -> SortingRecipe:
    """Look up a canonical buyer recipe preset by recipe_id."""
    if recipe_id not in BUYER_PRESETS:
        available = ", ".join(sorted(BUYER_PRESETS))
        raise KeyError(f"Unknown buyer preset {recipe_id!r}. Available: {available}")
    return BUYER_PRESETS[recipe_id]
