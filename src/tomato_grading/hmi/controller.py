"""Live PLC runtime controller backing the Field Operator Touchscreen HMI."""

from __future__ import annotations

import csv
import random
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tomato_grading.codegen import export_plc_models
from tomato_grading.dataset import build_feature_dataset
from tomato_grading.domain import (
    GRADE_BY_ID,
    GRADES,
    BatchMode,
    describe_ripeness_color,
    grade_ids_for_batch,
    grades_to_bitmask,
)
from tomato_grading.modeling import load_trained_model, train_batch_model
from tomato_grading.plc_bridge import (
    NativeEjectCommand,
    NativePlcEngineSession,
    NativePlcRuntime,
    compile_plc_shared_library,
)
from tomato_grading.recipes import (
    BUYER_PRESETS,
    DecisionAction,
    SortingRecipe,
    evaluate_sorting_decision,
    get_buyer_preset,
)
from tomato_grading.schema import load_campaigns_manifest, resolve_repo_root
from tomato_grading.streaming import CompletedTransit, MultiLaneStreamProcessor, RawSensorSlice

GRADE_SWATCH_HEX: dict[int, str] = {
    0: "#2ea043",
    1: "#9bb830",
    2: "#e89c25",
    3: "#eb5a28",
    4: "#d62828",
    5: "#f4c430",
    6: "#d92525",
    7: "#2f6f4e",
}


@dataclass(frozen=True, slots=True)
class _RawTransitSample:
    """Authentic raw telemetry transit grouped from field CSV recordings."""

    campaign_id: str
    true_grade_id: int
    batch_mode: BatchMode
    slices: tuple[RawSensorSlice, ...]


@dataclass(frozen=True, slots=True)
class _PrecomputedFruitPrediction:
    """Cached native C forest prediction used for instant recipe yield preview."""

    true_grade_id: int
    class_probs: dict[int, float]
    transit_len: float
    valid_slices: int


def _load_shuffled_field_transits(
    repo_root: Path,
) -> dict[BatchMode, tuple[_RawTransitSample, ...]]:
    manifest = load_campaigns_manifest(repo_root / "data" / "schema" / "campaigns_manifest.json")
    grouped: dict[BatchMode, list[_RawTransitSample]] = {
        BatchMode.STANDARD: [],
        BatchMode.CHERRY: [],
    }

    for campaign_id, entry in manifest.all_files:
        csv_path = repo_root / entry.relative_path
        current: list[RawSensorSlice] = []
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle, delimiter=";"):
                if not row:
                    continue
                raw_slice = RawSensorSlice.from_row(row)
                if raw_slice.frame_id == 1 and current:
                    grouped[entry.batch_mode].append(
                        _RawTransitSample(
                            campaign_id=campaign_id,
                            true_grade_id=entry.grade_id,
                            batch_mode=entry.batch_mode,
                            slices=tuple(current),
                        )
                    )
                    current = []
                current.append(raw_slice)
        if current:
            grouped[entry.batch_mode].append(
                _RawTransitSample(
                    campaign_id=campaign_id,
                    true_grade_id=entry.grade_id,
                    batch_mode=entry.batch_mode,
                    slices=tuple(current),
                )
            )

    rng = random.Random(42)
    rng.shuffle(grouped[BatchMode.STANDARD])
    rng.shuffle(grouped[BatchMode.CHERRY])
    return {mode: tuple(items) for mode, items in grouped.items()}


def _precompute_native_predictions(
    transits: dict[BatchMode, tuple[_RawTransitSample, ...]],
    runtime: NativePlcRuntime,
    model_feature_cols: tuple[str, ...],
) -> dict[BatchMode, tuple[_PrecomputedFruitPrediction, ...]]:
    cached: dict[BatchMode, list[_PrecomputedFruitPrediction]] = {
        BatchMode.STANDARD: [],
        BatchMode.CHERRY: [],
    }
    for mode, samples in transits.items():
        for sample in samples:
            proc = MultiLaneStreamProcessor()
            completed: list[CompletedTransit] = []
            for raw_slice in sample.slices:
                completed.extend(proc.push_slice(raw_slice))
            completed.extend(proc.flush_all())
            for tr in completed:
                if not tr.is_valid_fruit:
                    continue
                vec = [tr.features[col] for col in model_feature_cols]
                probs = runtime.predict_proba(mode, vec)
                cached[mode].append(
                    _PrecomputedFruitPrediction(
                        true_grade_id=sample.true_grade_id,
                        class_probs=probs,
                        transit_len=float(tr.transit_len),
                        valid_slices=tr.valid_slices,
                    )
                )
    return {mode: tuple(items) for mode, items in cached.items()}


def _describe_active_recipe(recipe: SortingRecipe) -> str:
    if recipe.batch_mode is BatchMode.STANDARD:
        assert recipe.min_ripeness_pct is not None and recipe.max_ripeness_pct is not None
        min_stage = describe_ripeness_color(recipe.min_ripeness_pct, BatchMode.STANDARD)
        max_stage = describe_ripeness_color(recipe.max_ripeness_pct, BatchMode.STANDARD)
        if recipe.max_ripeness_pct >= 100.0:
            return (
                f"KEEP >= {recipe.min_ripeness_pct:.0f}% ripeness "
                f"({min_stage} to {max_stage})"
            )
        return (
            f"KEEP {recipe.min_ripeness_pct:.0f}%–{recipe.max_ripeness_pct:.0f}% ripeness "
            f"({min_stage} to {max_stage})"
        )
    colors = ", ".join(GRADE_BY_ID[gid].color_label for gid in recipe.allowed_grade_ids)
    return f"KEEP cherry cultivars: {colors}"


class HmiPlcController:
    """Thread-safe controller bridging the Touch HMI with the native C/C++17 PLC runtime."""

    def __init__(
        self,
        repo_root: Path | None = None,
        build_dir: Path | None = None,
        *,
        initial_preset_id: str = "retail_ready_red_orange",
    ) -> None:
        self._root = resolve_repo_root(repo_root)
        self._lock = threading.Lock()
        self._closed = False

        models_dir = self._root / "models"
        if (
            (models_dir / "model_standard.joblib").exists()
            and (models_dir / "model_cherry.joblib").exists()
        ):
            std_model = load_trained_model(BatchMode.STANDARD, models_dir)
            chr_model = load_trained_model(BatchMode.CHERRY, models_dir)
        else:
            df, _ = build_feature_dataset(self._root)
            std_model = train_batch_model(df, BatchMode.STANDARD)
            chr_model = train_batch_model(df, BatchMode.CHERRY)

        plc_dir = self._root / "plc"
        if not (plc_dir / "src" / "tomato_model_weights.c").exists():
            export_plc_models(std_model, chr_model, plc_dir)

        target_build = build_dir if build_dir is not None else (self._root / ".cache" / "plc_hmi")
        lib_path = compile_plc_shared_library(plc_dir, target_build, language="c")
        self._runtime = NativePlcRuntime(lib_path)

        dummy_vec = [0.5] * len(std_model.feature_columns)
        self._std_latency_us = self._runtime.benchmark_inference_us(
            BatchMode.STANDARD, dummy_vec, iterations=5000
        )
        self._chr_latency_us = self._runtime.benchmark_inference_us(
            BatchMode.CHERRY, dummy_vec, iterations=5000
        )
        self._mem_profile = self._runtime.memory_profile()

        self._transits = _load_shuffled_field_transits(self._root)
        self._precomputed = _precompute_native_predictions(
            self._transits, self._runtime, std_model.feature_columns
        )

        self._cursors: dict[BatchMode, int] = {
            BatchMode.STANDARD: 0,
            BatchMode.CHERRY: 0,
        }
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=25)
        self._event_counter = 0

        self._active_recipe = get_buyer_preset(initial_preset_id)
        self._session: NativePlcEngineSession = self._runtime.create_engine(self._active_recipe)

    def close(self) -> None:
        """Release compiled PLC shared library resources."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._runtime.close()

    def __enter__(self) -> HmiPlcController:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _compute_batch_impact_preview(self, recipe: SortingRecipe) -> dict[str, Any]:
        preds = self._precomputed[recipe.batch_mode]
        kept = 0
        ejected = 0
        per_grade: dict[int, dict[str, Any]] = {
            gid: {
                "grade_id": gid,
                "code": GRADE_BY_ID[gid].code,
                "color_label": GRADE_BY_ID[gid].color_label,
                "swatch_hex": GRADE_SWATCH_HEX[gid],
                "ripeness_anchor_pct": GRADE_BY_ID[gid].ripeness_anchor_pct,
                "total": 0,
                "kept": 0,
                "ejected": 0,
            }
            for gid in grade_ids_for_batch(recipe.batch_mode)
        }

        for item in preds:
            dec = evaluate_sorting_decision(
                recipe.batch_mode,
                item.class_probs,
                item.transit_len,
                item.valid_slices,
                recipe,
            )
            bucket = per_grade[item.true_grade_id]
            bucket["total"] += 1
            if dec.action is DecisionAction.KEEP:
                kept += 1
                bucket["kept"] += 1
            else:
                ejected += 1
                bucket["ejected"] += 1

        total = len(preds)
        yield_pct = (float(kept) / float(total) * 100.0) if total > 0 else 0.0
        return {
            "total_fruits": total,
            "kept_fruits": kept,
            "ejected_fruits": ejected,
            "expected_yield_pct": round(yield_pct, 1),
            "per_grade_breakdown": [per_grade[gid] for gid in sorted(per_grade)],
        }

    def _build_state_unlocked(self) -> dict[str, Any]:
        tel = self._session.telemetry()
        valid_fruits = int(tel["valid_fruits"])
        kept_count = int(tel["kept_count"])
        ejected_count = int(tel["ejected_count"])
        yield_pct = (float(kept_count) / float(valid_fruits) * 100.0) if valid_fruits > 0 else 0.0
        reject_pct = (
            (float(ejected_count) / float(valid_fruits) * 100.0) if valid_fruits > 0 else 0.0
        )

        taxonomy_payload = [
            {
                "grade_id": spec.grade_id,
                "code": spec.code,
                "name": spec.name,
                "color_label": spec.color_label,
                "swatch_hex": GRADE_SWATCH_HEX[spec.grade_id],
                "batch_mode": spec.batch_mode.value,
                "ripeness_anchor_pct": spec.ripeness_anchor_pct,
                "ripeness_band_pct": (
                    list(spec.ripeness_band_pct) if spec.ripeness_band_pct is not None else None
                ),
                "description": spec.description,
            }
            for spec in GRADES
        ]

        presets_payload = [
            {
                "recipe_id": r.recipe_id,
                "name": r.name,
                "description": r.description,
                "batch_mode": r.batch_mode.value,
                "min_ripeness_pct": r.min_ripeness_pct,
                "max_ripeness_pct": r.max_ripeness_pct,
                "allowed_grade_ids": list(r.allowed_grade_ids),
            }
            for r in BUYER_PRESETS.values()
        ]

        recipe = self._active_recipe
        return {
            "engine_info": {
                "backend": "native_c_plc",
                "library_name": self._runtime.library_path.name,
                "standard_latency_us": round(self._std_latency_us, 3),
                "cherry_latency_us": round(self._chr_latency_us, 3),
                "memory_profile": self._mem_profile,
            },
            "active_recipe": {
                "recipe_id": recipe.recipe_id,
                "name": recipe.name,
                "description": recipe.description,
                "batch_mode": recipe.batch_mode.value,
                "min_ripeness_pct": recipe.min_ripeness_pct,
                "max_ripeness_pct": recipe.max_ripeness_pct,
                "allowed_grade_ids": list(recipe.allowed_grade_ids),
                "allowed_grades_mask_hex": f"0x{recipe.allowed_grades_mask & 0xFF:02X}",
                "min_confidence": recipe.min_confidence,
                "eject_on_size_anomaly": recipe.eject_on_size_anomaly,
                "operator_summary": _describe_active_recipe(recipe),
                "plc_registers": recipe.to_plc_registers(),
            },
            "taxonomy": taxonomy_payload,
            "presets": presets_payload,
            "telemetry": {
                **tel,
                "yield_pct": round(yield_pct, 1),
                "reject_pct": round(reject_pct, 1),
            },
            "recent_events": list(self._recent_events),
            "batch_impact_preview": self._compute_batch_impact_preview(recipe),
        }

    def get_state(self) -> dict[str, Any]:
        """Return complete live HMI state snapshot."""
        with self._lock:
            return self._build_state_unlocked()

    def _activate_recipe_unlocked(
        self,
        recipe: SortingRecipe,
        *,
        reset_counters: bool,
    ) -> None:
        batch_changed = recipe.batch_mode is not self._active_recipe.batch_mode
        self._active_recipe = recipe
        if batch_changed or reset_counters:
            self._session = self._runtime.create_engine(recipe)
            self._recent_events.clear()
        else:
            self._session.set_recipe(recipe)

    def apply_preset(self, preset_id: str, *, reset_counters: bool = False) -> dict[str, Any]:
        """Apply a named buyer recipe preset live on the native C/C++ PLC runtime."""
        recipe = get_buyer_preset(preset_id)
        with self._lock:
            self._activate_recipe_unlocked(recipe, reset_counters=reset_counters)
            return self._build_state_unlocked()

    def update_custom_recipe(
        self,
        *,
        batch_mode: BatchMode,
        min_ripeness_pct: float | None = None,
        max_ripeness_pct: float | None = None,
        allowed_grade_ids: Sequence[int] | None = None,
        min_confidence: float = 0.0,
        eject_on_size_anomaly: bool = True,
    ) -> dict[str, Any]:
        """Validate and push a custom touchscreen recipe to the compiled PLC engine."""
        valid_ids = set(grade_ids_for_batch(batch_mode))

        if batch_mode is BatchMode.STANDARD:
            min_r = 70.0 if min_ripeness_pct is None else float(min_ripeness_pct)
            max_r = 100.0 if max_ripeness_pct is None else float(max_ripeness_pct)
            grade_list = (
                list(grade_ids_for_batch(BatchMode.STANDARD))
                if allowed_grade_ids is None
                else [int(g) for g in allowed_grade_ids]
            )
            if not grade_list or not set(grade_list).issubset(valid_ids):
                raise ValueError(
                    f"allowed_grade_ids must be a non-empty subset of {sorted(valid_ids)}"
                )
            recipe = SortingRecipe(
                recipe_id="custom_standard",
                name=f"Custom Field Spec (>= {min_r:.0f}%)",
                description="Operator touchscreen custom ripeness specification.",
                batch_mode=BatchMode.STANDARD,
                min_ripeness_pct=min_r,
                max_ripeness_pct=max_r,
                allowed_grades_mask=grades_to_bitmask(grade_list),
                min_confidence=float(min_confidence),
                eject_on_size_anomaly=bool(eject_on_size_anomaly),
            )
        else:
            if min_ripeness_pct is not None or max_ripeness_pct is not None:
                raise ValueError(
                    "Cherry mode selects by cultivar color and does not accept "
                    "ripeness percentages."
                )
            grade_list = (
                list(grade_ids_for_batch(BatchMode.CHERRY))
                if allowed_grade_ids is None
                else [int(g) for g in allowed_grade_ids]
            )
            if not grade_list or not set(grade_list).issubset(valid_ids):
                raise ValueError(
                    f"allowed_grade_ids must be a non-empty subset of {sorted(valid_ids)}"
                )
            colors = " + ".join(GRADE_BY_ID[gid].color_label for gid in sorted(set(grade_list)))
            recipe = SortingRecipe.for_cherry_colors(
                grade_list,
                recipe_id="custom_cherry",
                name=f"Custom Cherry ({colors})",
                description="Operator touchscreen cherry cultivar color selection.",
                min_confidence=float(min_confidence),
                eject_on_size_anomaly=bool(eject_on_size_anomaly),
            )

        with self._lock:
            self._activate_recipe_unlocked(recipe, reset_counters=False)
            return self._build_state_unlocked()

    def _event_from_command(
        self,
        cmd: NativeEjectCommand,
        sample: _RawTransitSample,
    ) -> dict[str, Any]:
        self._event_counter += 1
        true_spec = GRADE_BY_ID[sample.true_grade_id]
        return {
            "event_id": self._event_counter,
            "campaign_id": sample.campaign_id,
            "true_grade_id": sample.true_grade_id,
            "true_color_label": true_spec.color_label,
            "predicted_grade_id": cmd.predicted_grade_id,
            "predicted_grade_code": cmd.predicted_grade_code,
            "predicted_color_label": cmd.predicted_color_label,
            "swatch_hex": GRADE_SWATCH_HEX[cmd.predicted_grade_id],
            "ripeness_pct": round(cmd.ripeness_pct, 1) if cmd.ripeness_pct is not None else None,
            "ripeness_color_stage": cmd.ripeness_color_stage,
            "confidence_pct": round(cmd.confidence * 100.0, 1),
            "action": cmd.action.value,
            "eject_valve_open": cmd.eject_valve_open,
            "reason": cmd.reason.value,
            "channel_id": cmd.channel_id,
            "nozzle_id": cmd.nozzle_id,
            "trigger_encoder_step": cmd.trigger_encoder_step,
            "transit_len": round(cmd.transit_len, 1),
            "valid_slices": cmd.valid_slices,
            "size_anomaly": cmd.size_anomaly,
        }

    def step_conveyor(self, count: int = 1) -> dict[str, Any]:
        """Replay real sensor transits slice-by-slice through the native C PLC engine."""
        if not (1 <= count <= 100):
            raise ValueError("count must be between 1 and 100")

        with self._lock:
            mode = self._active_recipe.batch_mode
            samples = self._transits[mode]
            if not samples:
                raise RuntimeError(f"No raw transits loaded for batch_mode={mode.value!r}")

            new_events: list[dict[str, Any]] = []
            guard_limit = len(samples) * (count + 2)
            steps = 0

            while len(new_events) < count and steps < guard_limit:
                steps += 1
                idx = self._cursors[mode] % len(samples)
                self._cursors[mode] = (idx + 1) % len(samples)
                sample = samples[idx]

                emitted: list[NativeEjectCommand] = []
                for raw_slice in sample.slices:
                    emitted.extend(self._session.push_slice(raw_slice))
                emitted.extend(self._session.flush_all())

                for cmd in emitted:
                    ev = self._event_from_command(cmd, sample)
                    self._recent_events.appendleft(ev)
                    new_events.append(ev)

            state = self._build_state_unlocked()
            state["new_events"] = new_events
            return state

    def reset_telemetry(self) -> dict[str, Any]:
        """Reset live conveyor telemetry counters and recent event log."""
        with self._lock:
            mode = self._active_recipe.batch_mode
            self._cursors[mode] = 0
            self._recent_events.clear()
            self._session = self._runtime.create_engine(self._active_recipe)
            return self._build_state_unlocked()
