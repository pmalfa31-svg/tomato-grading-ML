"""Dynamic field buyer recipe engine and PLC sorting decision logic."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from tomato_grading.domain import (
    GRADE_BY_ID,
    BatchMode,
    all_grades_mask_for_batch,
    compute_ripeness_pct,
    describe_ripeness_color,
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

    - Standard batches filter by continuous ripeness percentage window [min, max]
      and allowed grade bitmask (e.g. keep >= 70% ripeness).
    - Cherry batches filter strictly by allowed cultivar color bitmask (Yellow, Red,
      Dark Green Specialty) with ripeness percentages set to None.
    """

    recipe_id: str
    name: str
    description: str
    batch_mode: BatchMode
    min_ripeness_pct: float | None = 70.0
    max_ripeness_pct: float | None = 100.0
    allowed_grades_mask: int = 0xFF
    min_confidence: float = 0.0
    eject_on_size_anomaly: bool = True
    standard_min_transit_len: float = DEFAULT_STANDARD_MIN_TRANSIT_LEN
    cherry_max_transit_len: float = DEFAULT_CHERRY_MAX_TRANSIT_LEN

    def __post_init__(self) -> None:
        if not self.recipe_id.strip():
            raise ValueError("recipe_id must be non-empty")
        if self.batch_mode is BatchMode.STANDARD:
            if self.min_ripeness_pct is None or self.max_ripeness_pct is None:
                raise ValueError(
                    "Standard recipes must specify both min_ripeness_pct and max_ripeness_pct"
                )
            if not (0.0 <= self.min_ripeness_pct <= self.max_ripeness_pct <= 100.0):
                raise ValueError(
                    f"Invalid ripeness window [{self.min_ripeness_pct}, "
                    f"{self.max_ripeness_pct}]; must satisfy 0 <= min <= max <= 100"
                )
        else:
            if self.min_ripeness_pct is not None or self.max_ripeness_pct is not None:
                raise ValueError(
                    "Cherry recipes select by cultivar color mask and must not set "
                    "ripeness percentages"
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

    @classmethod
    def for_cherry_colors(
        cls,
        grade_ids: Iterable[int],
        *,
        recipe_id: str = "custom_cherry",
        name: str = "Custom Cherry Colors",
        description: str = "Custom cherry cultivar color selection.",
        min_confidence: float = 0.0,
        eject_on_size_anomaly: bool = True,
    ) -> SortingRecipe:
        """Build a Cherry recipe selecting the requested cultivar grade IDs (5, 6, 7)."""
        ids = tuple(grade_ids)
        valid_cherry = set(grade_ids_for_batch(BatchMode.CHERRY))
        if not ids or not set(ids).issubset(valid_cherry):
            raise ValueError(
                f"Cherry color selection requires non-empty subset of {sorted(valid_cherry)}, "
                f"got {ids!r}"
            )
        return cls(
            recipe_id=recipe_id,
            name=name,
            description=description,
            batch_mode=BatchMode.CHERRY,
            min_ripeness_pct=None,
            max_ripeness_pct=None,
            allowed_grades_mask=grades_to_bitmask(ids),
            min_confidence=min_confidence,
            eject_on_size_anomaly=eject_on_size_anomaly,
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
        """Return a copy of a Standard recipe with an updated ripeness threshold window."""
        if self.batch_mode is BatchMode.CHERRY:
            raise ValueError(
                "Cannot set a ripeness percentage window on a Cherry recipe; "
                "use with_allowed_grades() to select cultivar colors instead."
            )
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

    def with_allowed_grades(self, grade_ids: Iterable[int]) -> SortingRecipe:
        """Return a copy of this recipe with an updated allowed grade/color bitmask."""
        valid = set(grade_ids_for_batch(self.batch_mode))
        ids = tuple(grade_ids)
        if not ids or not set(ids).issubset(valid):
            raise ValueError(
                f"Expected non-empty subset of {sorted(valid)} for "
                f"batch_mode={self.batch_mode.value!r}, got {ids!r}"
            )
        return SortingRecipe(
            recipe_id=self.recipe_id,
            name=self.name,
            description=self.description,
            batch_mode=self.batch_mode,
            min_ripeness_pct=self.min_ripeness_pct,
            max_ripeness_pct=self.max_ripeness_pct,
            allowed_grades_mask=grades_to_bitmask(ids),
            min_confidence=self.min_confidence,
            eject_on_size_anomaly=self.eject_on_size_anomaly,
            standard_min_transit_len=self.standard_min_transit_len,
            cherry_max_transit_len=self.cherry_max_transit_len,
        )

    def to_plc_registers(self) -> dict[str, int | float]:
        """Serialize recipe parameters into flat numeric fields matching the PLC C struct."""
        return {
            "batch_mode": self.batch_mode.plc_code,
            "use_ripeness_window": 1 if self.batch_mode is BatchMode.STANDARD else 0,
            "min_ripeness_pct": (
                float(self.min_ripeness_pct) if self.min_ripeness_pct is not None else -1.0
            ),
            "max_ripeness_pct": (
                float(self.max_ripeness_pct) if self.max_ripeness_pct is not None else -1.0
            ),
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
    predicted_color_label: str
    ripeness_pct: float | None
    ripeness_color_stage: str | None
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
    5. BELOW_MIN_RIPENESS (Standard batches only: ripeness_pct < recipe.min_ripeness_pct)
    6. ABOVE_MAX_RIPENESS (Standard batches only: ripeness_pct > recipe.max_ripeness_pct)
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
    grade_spec = GRADE_BY_ID[best_grade_id]
    grade_code = grade_spec.code
    color_label = grade_spec.color_label
    ripeness_color_stage = describe_ripeness_color(ripeness_pct, batch_mode)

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
            predicted_color_label=color_label,
            ripeness_pct=ripeness_pct,
            ripeness_color_stage=ripeness_color_stage,
            confidence=confidence,
            size_anomaly=size_anomaly,
        )

    if size_anomaly and recipe.eject_on_size_anomaly:
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.BATCH_SIZE_ANOMALY,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            predicted_color_label=color_label,
            ripeness_pct=ripeness_pct,
            ripeness_color_stage=ripeness_color_stage,
            confidence=confidence,
            size_anomaly=True,
        )

    if confidence < recipe.min_confidence:
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.LOW_CONFIDENCE,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            predicted_color_label=color_label,
            ripeness_pct=ripeness_pct,
            ripeness_color_stage=ripeness_color_stage,
            confidence=confidence,
            size_anomaly=size_anomaly,
        )

    if not recipe.allows_grade(best_grade_id):
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.GRADE_EXCLUDED,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            predicted_color_label=color_label,
            ripeness_pct=ripeness_pct,
            ripeness_color_stage=ripeness_color_stage,
            confidence=confidence,
            size_anomaly=size_anomaly,
        )

    if (
        ripeness_pct is not None
        and recipe.min_ripeness_pct is not None
        and ripeness_pct < recipe.min_ripeness_pct
    ):
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.BELOW_MIN_RIPENESS,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            predicted_color_label=color_label,
            ripeness_pct=ripeness_pct,
            ripeness_color_stage=ripeness_color_stage,
            confidence=confidence,
            size_anomaly=size_anomaly,
        )

    if (
        ripeness_pct is not None
        and recipe.max_ripeness_pct is not None
        and ripeness_pct > recipe.max_ripeness_pct
    ):
        return SortingDecision(
            action=DecisionAction.EJECT,
            reason=RejectionReason.ABOVE_MAX_RIPENESS,
            predicted_grade_id=best_grade_id,
            predicted_grade_code=grade_code,
            predicted_color_label=color_label,
            ripeness_pct=ripeness_pct,
            ripeness_color_stage=ripeness_color_stage,
            confidence=confidence,
            size_anomaly=size_anomaly,
        )

    return SortingDecision(
        action=DecisionAction.KEEP,
        reason=RejectionReason.NONE,
        predicted_grade_id=best_grade_id,
        predicted_grade_code=grade_code,
        predicted_color_label=color_label,
        ripeness_pct=ripeness_pct,
        ripeness_color_stage=ripeness_color_stage,
        confidence=confidence,
        size_anomaly=size_anomaly,
    )


BUYER_PRESETS: dict[str, SortingRecipe] = {
    "canning_sauce_red": SortingRecipe(
        recipe_id="canning_sauce_red",
        name="Canning / Sauce — Full Red Only (>= 90%)",
        description=(
            "Strict processing spec: keep Full Red tomatoes (>= 90% ripeness), "
            "ejecting Red-Orange, Orange-Yellow, and Green."
        ),
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=90.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([3, 4]),
    ),
    "retail_ready_red_orange": SortingRecipe(
        recipe_id="retail_ready_red_orange",
        name="Retail Ready — Red-Orange & Full Red (>= 70%)",
        description=(
            "Supermarket spec: keep Red-Orange and Full Red tomatoes (>= 70% ripeness), "
            "ejecting Orange-Yellow, Yellow-Green, and Green."
        ),
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=70.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([2, 3, 4]),
    ),
    "standard_commercial": SortingRecipe(
        recipe_id="standard_commercial",
        name="Standard Commercial — Orange-Yellow to Full Red (>= 40%)",
        description=(
            "Fresh-market baseline: keep Orange-Yellow, Red-Orange, and Full Red "
            "(>= 40% ripeness), ejecting Yellow-Green and Green."
        ),
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=40.0,
        max_ripeness_pct=100.0,
        allowed_grades_mask=grades_to_bitmask([2, 3, 4]),
    ),
    "export_long_shelf_life": SortingRecipe(
        recipe_id="export_long_shelf_life",
        name="Export Shelf-Life — Orange-Yellow & Red-Orange (40%–85%)",
        description=(
            "Cold-chain export band (40%–85%): keep Orange-Yellow and Red-Orange, "
            "ejecting unripe Green and soft Full Red."
        ),
        batch_mode=BatchMode.STANDARD,
        min_ripeness_pct=40.0,
        max_ripeness_pct=85.0,
        allowed_grades_mask=grades_to_bitmask([2, 3]),
    ),
    "cherry_red_only": SortingRecipe.for_cherry_colors(
        [6],
        recipe_id="cherry_red_only",
        name="Cherry — Red Cultivar Only",
        description=(
            "Packinghouse cherry line keeping only Red Cherry, "
            "ejecting Yellow & Dark Green."
        ),
    ),
    "cherry_yellow_only": SortingRecipe.for_cherry_colors(
        [5],
        recipe_id="cherry_yellow_only",
        name="Cherry — Yellow Cultivar Only",
        description="Specialty cherry line keeping only Yellow Cherry, ejecting Red & Dark Green.",
    ),
    "cherry_dark_green_specialty": SortingRecipe.for_cherry_colors(
        [7],
        recipe_id="cherry_dark_green_specialty",
        name="Cherry — Dark Green Specialty Only",
        description="Gourmet cultivar line keeping Dark Green Mottled Cherry specialty fruit.",
    ),
    "cherry_red_yellow_mix": SortingRecipe.for_cherry_colors(
        [5, 6],
        recipe_id="cherry_red_yellow_mix",
        name="Cherry — Red + Yellow Mix",
        description="Mixed punnet line keeping Red and Yellow Cherry, ejecting Dark Green.",
    ),
    "cherry_gourmet_trio": SortingRecipe.for_cherry_colors(
        [5, 6, 7],
        recipe_id="cherry_gourmet_trio",
        name="Cherry — Gourmet Trio (Red + Yellow + Dark Green)",
        description="Assorted specialty punnet keeping all three cherry cultivar colors.",
    ),
}


def get_buyer_preset(recipe_id: str) -> SortingRecipe:
    """Look up a canonical buyer recipe preset by recipe_id."""
    if recipe_id not in BUYER_PRESETS:
        available = ", ".join(sorted(BUYER_PRESETS))
        raise KeyError(f"Unknown buyer preset {recipe_id!r}. Available: {available}")
    return BUYER_PRESETS[recipe_id]
