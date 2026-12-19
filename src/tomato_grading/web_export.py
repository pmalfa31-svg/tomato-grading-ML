"""Deterministic client-side PLC Digital Twin bundle exporter for web & WebAssembly demos."""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tomato_grading.codegen import FlattenedForest, flatten_estimator_preorder
from tomato_grading.dataset import build_feature_dataset
from tomato_grading.domain import GRADE_BY_ID, GRADES, BatchMode
from tomato_grading.features import ALL_FEATURE_COLUMNS, EPSILON
from tomato_grading.hmi.controller import GRADE_SWATCH_HEX
from tomato_grading.modeling import TrainedBatchModel, load_trained_model, train_batch_model
from tomato_grading.recipes import BUYER_PRESETS
from tomato_grading.schema import (
    DEFAULT_CAMPAIGNS_MANIFEST_REL,
    load_campaigns_manifest,
    resolve_repo_root,
)
from tomato_grading.streaming import CompletedTransit, MultiLaneStreamProcessor, RawSensorSlice

MAX_SAMPLED_TRANSITS_TOTAL = 80
MAX_SAMPLED_TRANSITS_PER_GRADE = 10


@dataclass(frozen=True, slots=True)
class _ExtractedRawTransit:
    """One valid fruit transit paired with its exact 17-integer raw slice rows."""

    campaign_id: str
    true_grade_id: int
    batch_mode: BatchMode
    completed: CompletedTransit
    raw_rows: tuple[tuple[int, ...], ...]


def _predict_preorder_fp32(
    forest: FlattenedForest,
    features_f32: Sequence[float],
) -> dict[int, float]:
    """Evaluate a FlattenedForest in IEEE-754 float32 matching C99 tg_predict_forest."""
    x_f32 = np.asarray(features_f32, dtype=np.float32)
    out_probs = np.zeros(forest.n_classes, dtype=np.float32)

    for root_idx in forest.tree_roots:
        node_idx = int(root_idx)
        while True:
            node = forest.nodes[node_idx]
            if node.feature_index < 0:
                leaf = forest.leaf_probs[node.right_or_leaf]
                for c_idx in range(forest.n_classes):
                    out_probs[c_idx] = np.float32(
                        out_probs[c_idx] + np.float32(leaf[c_idx])
                    )
                break
            threshold_f32 = np.float32(node.threshold)
            if x_f32[node.feature_index] <= threshold_f32:
                node_idx += 1
            else:
                node_idx = int(node.right_or_leaf)

    inv_trees = np.float32(1.0 / float(forest.n_trees))
    out_probs *= inv_trees
    return {
        int(gid): float(out_probs[idx])
        for idx, gid in enumerate(forest.class_ids)
    }


def _extract_campaign_transits(repo_root: Path) -> list[_ExtractedRawTransit]:
    """Stream all raw campaign CSVs in manifest order, pairing valid transits with raw slices."""
    manifest = load_campaigns_manifest(repo_root / DEFAULT_CAMPAIGNS_MANIFEST_REL)
    extracted: list[_ExtractedRawTransit] = []

    for campaign_id, entry in manifest.all_files:
        csv_path = repo_root / entry.relative_path
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing campaign CSV: {csv_path}")

        processor = MultiLaneStreamProcessor()
        lane_rows: dict[int, list[tuple[int, ...]]] = {}

        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter=";")
            for row in reader:
                if not row:
                    continue
                int_tuple = tuple(int(str(cell).strip()) for cell in row)
                raw_slice = RawSensorSlice.from_row(int_tuple)
                ch = raw_slice.channel_id
                buf = lane_rows.setdefault(ch, [])

                pending_batches: list[tuple[tuple[int, ...], ...]] = []
                if buf and raw_slice.frame_id == 1:
                    pending_batches.append(tuple(buf))
                    buf = []
                    lane_rows[ch] = buf

                buf.append(int_tuple)
                if raw_slice.frame_id >= raw_slice.total_frames:
                    pending_batches.append(tuple(buf))
                    lane_rows[ch] = []

                emitted = processor.push_slice(raw_slice)
                if len(emitted) != len(pending_batches):
                    raise RuntimeError(
                        f"Slice buffer mismatch on {csv_path}: "
                        f"emitted={len(emitted)}, batches={len(pending_batches)}"
                    )

                for completed, slice_rows in zip(emitted, pending_batches, strict=True):
                    if completed.is_valid_fruit:
                        extracted.append(
                            _ExtractedRawTransit(
                                campaign_id=campaign_id,
                                true_grade_id=entry.grade_id,
                                batch_mode=entry.batch_mode,
                                completed=completed,
                                raw_rows=slice_rows,
                            )
                        )

        remaining_batches = [
            tuple(lane_rows[ch])
            for ch in sorted(lane_rows)
            if lane_rows[ch]
        ]
        flushed = processor.flush_all()
        if len(flushed) != len(remaining_batches):
            raise RuntimeError(
                f"Flush buffer mismatch on {csv_path}: "
                f"flushed={len(flushed)}, batches={len(remaining_batches)}"
            )
        for completed, slice_rows in zip(flushed, remaining_batches, strict=True):
            if completed.is_valid_fruit:
                extracted.append(
                    _ExtractedRawTransit(
                        campaign_id=campaign_id,
                        true_grade_id=entry.grade_id,
                        batch_mode=entry.batch_mode,
                        completed=completed,
                        raw_rows=slice_rows,
                    )
                )

    return extracted


def _sample_representative_transits(
    all_transits: Sequence[_ExtractedRawTransit],
    *,
    max_per_grade: int = MAX_SAMPLED_TRANSITS_PER_GRADE,
    max_total: int = MAX_SAMPLED_TRANSITS_TOTAL,
) -> list[_ExtractedRawTransit]:
    """Deterministically sample up to max_per_grade authentic raw transits across all 8 grades."""
    by_grade: dict[int, list[_ExtractedRawTransit]] = {spec.grade_id: [] for spec in GRADES}
    for item in all_transits:
        by_grade[item.true_grade_id].append(item)

    sampled: list[_ExtractedRawTransit] = []
    for spec in GRADES:
        candidates = by_grade[spec.grade_id]
        if not candidates:
            continue
        if len(candidates) <= max_per_grade:
            chosen = list(candidates)
        else:
            multi_slice = [c for c in candidates if len(c.raw_rows) >= 3]
            pool = multi_slice if len(multi_slice) >= max_per_grade else candidates
            indices: list[int] = []
            for slot in range(max_per_grade):
                idx = (slot * (len(pool) - 1)) // max(1, max_per_grade - 1)
                indices.append(idx)
            chosen = [pool[idx] for idx in indices]
        sampled.extend(chosen)

    return sampled[:max_total]


def _serialize_forest(forest: FlattenedForest, model: TrainedBatchModel) -> dict[str, Any]:
    """Convert a FlattenedForest into compact IEEE-754 float32-preserving arrays."""
    thresholds = [float(np.float32(node.threshold)) for node in forest.nodes]
    feature_indices = [int(node.feature_index) for node in forest.nodes]
    right_or_leaf = [int(node.right_or_leaf) for node in forest.nodes]
    leaf_probs = [
        [float(np.float32(prob)) for prob in leaf]
        for leaf in forest.leaf_probs
    ]
    leaf_probs_flat = [prob for leaf in leaf_probs for prob in leaf]

    return {
        "batch_mode": model.batch_mode.value,
        "model_key": model.model_spec.model_key,
        "family": model.model_spec.family,
        "feature_set_name": model.feature_set_name,
        "n_trees": forest.n_trees,
        "n_classes": forest.n_classes,
        "n_features": forest.n_features,
        "total_nodes": len(forest.nodes),
        "total_leaves": len(forest.leaf_probs),
        "rom_bytes": forest.rom_bytes,
        "class_ids": list(forest.class_ids),
        "tree_roots": list(forest.tree_roots),
        "thresholds": thresholds,
        "feature_indices": feature_indices,
        "right_or_leaf": right_or_leaf,
        "nodes": [
            [thresholds[idx], feature_indices[idx], right_or_leaf[idx]]
            for idx in range(len(forest.nodes))
        ],
        "leaf_probs": leaf_probs,
        "leaf_probs_flat": leaf_probs_flat,
    }


def export_web_digital_twin_bundle(
    repo_root: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    """Export trained preorder forests, raw transits, and 291-fruit summary to JS bundle."""
    root = resolve_repo_root(repo_root)
    target_path = (
        output_path
        if output_path is not None
        else (root / "docs" / "demo" / "plc_data.js")
    )

    models_dir = root / "models"
    std_joblib = models_dir / "model_standard.joblib"
    chr_joblib = models_dir / "model_cherry.joblib"
    if std_joblib.exists() and chr_joblib.exists():
        std_model = load_trained_model(BatchMode.STANDARD, models_dir)
        chr_model = load_trained_model(BatchMode.CHERRY, models_dir)
    else:
        df, _ = build_feature_dataset(root)
        std_model = train_batch_model(df, BatchMode.STANDARD)
        chr_model = train_batch_model(df, BatchMode.CHERRY)

    if std_model.feature_columns != chr_model.feature_columns:
        raise ValueError("STANDARD and CHERRY models must share identical feature_columns order")

    model_feature_columns = std_model.feature_columns
    model_feature_indices = [ALL_FEATURE_COLUMNS.index(col) for col in model_feature_columns]

    std_forest = flatten_estimator_preorder(std_model)
    chr_forest = flatten_estimator_preorder(chr_model)

    all_transits = _extract_campaign_transits(root)
    sampled_transits = _sample_representative_transits(all_transits)

    campaign_fruits_payload: list[dict[str, Any]] = []
    for sample_idx, item in enumerate(all_transits):
        feat_vec = [
            float(np.float32(item.completed.features[col]))
            for col in model_feature_columns
        ]
        active_forest = std_forest if item.batch_mode is BatchMode.STANDARD else chr_forest
        probs_by_grade = _predict_preorder_fp32(active_forest, feat_vec)
        campaign_fruits_payload.append(
            {
                "sample_index": sample_idx,
                "campaign_id": item.campaign_id,
                "true_grade_id": item.true_grade_id,
                "batch_mode": item.batch_mode.value,
                "transit_len": float(item.completed.transit_len),
                "valid_slices": int(item.completed.valid_slices),
                "class_probs": {
                    str(gid): round(prob, 7)
                    for gid, prob in sorted(probs_by_grade.items())
                },
            }
        )

    transits_payload: list[dict[str, Any]] = [
        {
            "transit_id": f"tr_{idx + 1:03d}",
            "campaign_id": item.campaign_id,
            "true_grade_id": item.true_grade_id,
            "true_grade_code": GRADE_BY_ID[item.true_grade_id].code,
            "true_color_label": GRADE_BY_ID[item.true_grade_id].color_label,
            "batch_mode": item.batch_mode.value,
            "channel_id": int(item.completed.channel_id),
            "nozzle_id": int(item.completed.nozzle_id),
            "transit_len": int(item.completed.transit_len),
            "valid_slices": int(item.completed.valid_slices),
            "slices": [list(row) for row in item.raw_rows],
        }
        for idx, item in enumerate(sampled_transits)
    ]

    taxonomy_payload = [
        {
            "grade_id": spec.grade_id,
            "csv_prefix": spec.csv_prefix,
            "code": spec.code,
            "name": spec.name,
            "color_label": spec.color_label,
            "swatch_hex": GRADE_SWATCH_HEX[spec.grade_id],
            "batch_mode": spec.batch_mode.value,
            "ordinal_stage": spec.ordinal_stage,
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
            "recipe_id": recipe.recipe_id,
            "name": recipe.name,
            "description": recipe.description,
            "batch_mode": recipe.batch_mode.value,
            "min_ripeness_pct": recipe.min_ripeness_pct,
            "max_ripeness_pct": recipe.max_ripeness_pct,
            "allowed_grades_mask": int(recipe.allowed_grades_mask & 0xFF),
            "allowed_grade_ids": list(recipe.allowed_grade_ids),
            "min_confidence": float(recipe.min_confidence),
            "eject_on_size_anomaly": bool(recipe.eject_on_size_anomaly),
            "standard_min_transit_len": float(recipe.standard_min_transit_len),
            "cherry_max_transit_len": float(recipe.cherry_max_transit_len),
        }
        for recipe in BUYER_PRESETS.values()
    ]

    bundle: dict[str, Any] = {
        "bundle_format": "tomato_plc_digital_twin",
        "feature_schema": {
            "epsilon": EPSILON,
            "all_feature_columns": list(ALL_FEATURE_COLUMNS),
            "model_feature_columns": list(model_feature_columns),
            "model_feature_indices": model_feature_indices,
            "feature_set_name": std_model.feature_set_name,
            "model_key": std_model.model_spec.model_key,
        },
        "memory_profile": {
            "node_struct_bytes": 8,
            "standard_rom_bytes": std_forest.rom_bytes,
            "cherry_rom_bytes": chr_forest.rom_bytes,
            "total_rom_bytes": std_forest.rom_bytes + chr_forest.rom_bytes,
            "standard_nodes": len(std_forest.nodes),
            "cherry_nodes": len(chr_forest.nodes),
            "total_nodes": len(std_forest.nodes) + len(chr_forest.nodes),
        },
        "taxonomy": taxonomy_payload,
        "presets": presets_payload,
        "forests": {
            "standard": _serialize_forest(std_forest, std_model),
            "cherry": _serialize_forest(chr_forest, chr_model),
        },
        "transits": transits_payload,
        "campaign_fruits": campaign_fruits_payload,
    }

    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(bundle, separators=(",", ":"), ensure_ascii=True)
    target_path.write_text(f"window.TG_PLC_BUNDLE = {serialized};\n", encoding="utf-8")
    return target_path
