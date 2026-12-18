"""Preorder C99 / C++17 static weight table transpiler for trained tree ensembles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tomato_grading.domain import BatchMode
from tomato_grading.features import ALL_FEATURE_COLUMNS
from tomato_grading.modeling import (
    PLC_FLOAT_BYTES,
    PLC_NODE_BYTES,
    PLC_ROOT_INDEX_BYTES,
    TrainedBatchModel,
)

BYTES_PER_NODE = PLC_NODE_BYTES
BYTES_PER_FLOAT = PLC_FLOAT_BYTES
BYTES_PER_ROOT_IDX = PLC_ROOT_INDEX_BYTES


@dataclass(frozen=True, slots=True)
class FlatTreeNode:
    """One 8-byte preorder-packed tree node."""

    threshold: float
    feature_index: int
    right_or_leaf: int


@dataclass(frozen=True, slots=True)
class FlattenedForest:
    """Contiguous Flash-friendly representation of a tree or forest."""

    n_trees: int
    n_classes: int
    n_features: int
    class_ids: tuple[int, ...]
    tree_roots: tuple[int, ...]
    nodes: tuple[FlatTreeNode, ...]
    leaf_probs: tuple[tuple[float, ...], ...]

    @property
    def rom_bytes(self) -> int:
        """Exact Flash/ROM byte footprint for nodes + leaves + roots + class IDs."""
        return (
            len(self.nodes) * BYTES_PER_NODE
            + len(self.leaf_probs) * self.n_classes * BYTES_PER_FLOAT
            + len(self.tree_roots) * BYTES_PER_ROOT_IDX
            + self.n_classes * 4
        )


@dataclass(frozen=True, slots=True)
class PlcExportSummary:
    """Audit summary returned after exporting PLC C weight tables."""

    header_path: Path
    source_path: Path
    standard_nodes: int
    standard_leaves: int
    standard_rom_bytes: int
    cherry_nodes: int
    cherry_leaves: int
    cherry_rom_bytes: int
    total_rom_bytes: int


def _fmt_f32(value: float) -> str:
    """Format a scalar as an IEEE-754 float32 C literal."""
    v32 = float(np.float32(value))
    text = repr(v32)
    if "e" not in text and "E" not in text and "." not in text:
        text += ".0"
    return f"{text}f"


def _emit_tree_preorder(
    tree_obj: Any,
    nodes: list[FlatTreeNode],
    leaf_probs: list[tuple[float, ...]],
    n_classes: int,
    node_id: int,
) -> None:
    """Recursively emit one scikit-learn decision tree in preorder layout."""
    feat_idx = int(tree_obj.feature[node_id])
    left_child = int(tree_obj.children_left[node_id])
    right_child = int(tree_obj.children_right[node_id])

    if feat_idx < 0 or left_child == right_child:
        raw_counts = np.asarray(tree_obj.value[node_id, 0, :], dtype=np.float64)
        total = float(raw_counts.sum())
        norm = (
            raw_counts / total
            if total > 0.0
            else np.full(n_classes, 1.0 / float(n_classes), dtype=np.float64)
        )
        leaf_idx = len(leaf_probs)
        leaf_probs.append(tuple(float(np.float32(v)) for v in norm))
        nodes.append(
            FlatTreeNode(
                threshold=0.0,
                feature_index=-1,
                right_or_leaf=leaf_idx,
            )
        )
        return

    cur_pos = len(nodes)
    nodes.append(FlatTreeNode(threshold=0.0, feature_index=0, right_or_leaf=0))
    _emit_tree_preorder(tree_obj, nodes, leaf_probs, n_classes, left_child)
    right_pos = len(nodes)
    _emit_tree_preorder(tree_obj, nodes, leaf_probs, n_classes, right_child)
    nodes[cur_pos] = FlatTreeNode(
        threshold=float(np.float32(tree_obj.threshold[node_id])),
        feature_index=feat_idx,
        right_or_leaf=right_pos,
    )


def flatten_estimator_preorder(trained_model: TrainedBatchModel) -> FlattenedForest:
    """Flatten a trained DecisionTree / RandomForest / ExtraTrees into preorder arrays."""
    raw_est: Any = trained_model.estimator
    trees: list[Any] = list(raw_est.estimators_) if hasattr(raw_est, "estimators_") else [raw_est]

    nodes: list[FlatTreeNode] = []
    tree_roots: list[int] = []
    leaf_probs: list[tuple[float, ...]] = []
    n_classes = len(trained_model.class_ids)

    for est in trees:
        tree_roots.append(len(nodes))
        _emit_tree_preorder(est.tree_, nodes, leaf_probs, n_classes, 0)

    if len(nodes) > 65535 or len(leaf_probs) > 65535:
        raise ValueError(
            f"Forest exceeds uint16_t index capacity: nodes={len(nodes)}, leaves={len(leaf_probs)}"
        )

    return FlattenedForest(
        n_trees=len(trees),
        n_classes=n_classes,
        n_features=len(trained_model.feature_columns),
        class_ids=trained_model.class_ids,
        tree_roots=tuple(tree_roots),
        nodes=tuple(nodes),
        leaf_probs=tuple(leaf_probs),
    )


def _format_forest_arrays(prefix: str, forest: FlattenedForest) -> str:
    """Render static const C arrays and descriptor struct for one FlattenedForest."""
    lines: list[str] = []
    lines.append(f"static const int32_t {prefix}_CLASS_IDS[{forest.n_classes}] = {{")
    lines.append("    " + ", ".join(str(cid) for cid in forest.class_ids))
    lines.append("};")
    lines.append("")

    lines.append(f"static const uint16_t {prefix}_TREE_ROOTS[{forest.n_trees}] = {{")
    for idx in range(0, len(forest.tree_roots), 12):
        chunk = ", ".join(f"{v}u" for v in forest.tree_roots[idx : idx + 12])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append("")

    lines.append(
        f"static const float {prefix}_LEAF_PROBS[{len(forest.leaf_probs) * forest.n_classes}] = {{"
    )
    for leaf in forest.leaf_probs:
        row = ", ".join(_fmt_f32(p) for p in leaf)
        lines.append(f"    {row},")
    lines.append("};")
    lines.append("")

    lines.append(f"static const tg_tree_node_t {prefix}_NODES[{len(forest.nodes)}] = {{")
    for node in forest.nodes:
        lines.append(
            f"    {{ {_fmt_f32(node.threshold)}, {node.feature_index}, {node.right_or_leaf}u }},"
        )
    lines.append("};")
    lines.append("")

    lines.append(f"const tg_forest_model_t TG_MODEL_{prefix} = {{")
    lines.append(f"    {forest.n_trees}u,")
    lines.append(f"    {forest.n_classes}u,")
    lines.append(f"    {forest.n_features}u,")
    lines.append(f"    {len(forest.nodes)}u,")
    lines.append(f"    {len(forest.leaf_probs)}u,")
    lines.append(f"    {prefix}_NODES,")
    lines.append(f"    {prefix}_TREE_ROOTS,")
    lines.append(f"    {prefix}_LEAF_PROBS,")
    lines.append(f"    {prefix}_CLASS_IDS")
    lines.append("};")
    return "\n".join(lines)


def export_plc_models(
    std_model: TrainedBatchModel,
    chr_model: TrainedBatchModel,
    plc_dir: Path,
) -> PlcExportSummary:
    """Export trained STANDARD and CHERRY ensembles to dependency-free C99/C++17 weight tables."""
    if std_model.batch_mode is not BatchMode.STANDARD:
        raise ValueError("std_model must have batch_mode == BatchMode.STANDARD")
    if chr_model.batch_mode is not BatchMode.CHERRY:
        raise ValueError("chr_model must have batch_mode == BatchMode.CHERRY")
    if std_model.feature_columns != chr_model.feature_columns:
        raise ValueError("STANDARD and CHERRY models must share identical feature_columns order")

    feature_indices = [ALL_FEATURE_COLUMNS.index(col) for col in std_model.feature_columns]
    std_forest = flatten_estimator_preorder(std_model)
    chr_forest = flatten_estimator_preorder(chr_model)

    include_dir = plc_dir / "include"
    src_dir = plc_dir / "src"
    include_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)

    header_path = include_dir / "tomato_model_weights.h"
    source_path = src_dir / "tomato_model_weights.c"

    header_content = f"""#ifndef TOMATO_MODEL_WEIGHTS_H
#define TOMATO_MODEL_WEIGHTS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define TG_NUM_ALL_FEATURES {len(ALL_FEATURE_COLUMNS)}u
#define TG_NUM_MODEL_FEATURES {len(feature_indices)}u
#define TG_STANDARD_NUM_CLASSES {std_forest.n_classes}u
#define TG_CHERRY_NUM_CLASSES {chr_forest.n_classes}u

/**
 * @brief 8-byte cache-aligned preorder tree node stored in Flash/ROM.
 *
 * When feature_index >= 0, this is an internal split node:
 *   left child is stored immediately at (node_idx + 1),
 *   right child is stored at right_or_leaf.
 * When feature_index < 0, this is a leaf node:
 *   right_or_leaf indexes into the flattened leaf_probs table.
 */
typedef struct {{
    float threshold;
    int16_t feature_index;
    uint16_t right_or_leaf;
}} tg_tree_node_t;

typedef struct {{
    uint16_t n_trees;
    uint16_t n_classes;
    uint16_t n_features;
    uint32_t total_nodes;
    uint32_t total_leaves;
    const tg_tree_node_t* nodes;
    const uint16_t* tree_roots;
    const float* leaf_probs;
    const int32_t* class_ids;
}} tg_forest_model_t;

extern const uint16_t TG_MODEL_FEATURE_INDICES[TG_NUM_MODEL_FEATURES];
extern const tg_forest_model_t TG_MODEL_STANDARD;
extern const tg_forest_model_t TG_MODEL_CHERRY;

#ifdef __cplusplus
}}
#endif

#endif /* TOMATO_MODEL_WEIGHTS_H */
"""

    feature_idx_comments = "\n".join(
        f"    {idx}u, /* {col} */"
        for idx, col in zip(feature_indices, std_model.feature_columns, strict=True)
    )
    source_content = f"""/* Auto-generated by tomato_grading.codegen — do not edit manually. */
#include "tomato_model_weights.h"

/* Feature set: {std_model.feature_set_name} | Model: {std_model.model_spec.model_key} */
const uint16_t TG_MODEL_FEATURE_INDICES[TG_NUM_MODEL_FEATURES] = {{
{feature_idx_comments}
}};

{_format_forest_arrays("STANDARD", std_forest)}

{_format_forest_arrays("CHERRY", chr_forest)}
"""

    header_path.write_text(header_content, encoding="utf-8")
    source_path.write_text(source_content, encoding="utf-8")

    return PlcExportSummary(
        header_path=header_path,
        source_path=source_path,
        standard_nodes=len(std_forest.nodes),
        standard_leaves=len(std_forest.leaf_probs),
        standard_rom_bytes=std_forest.rom_bytes,
        cherry_nodes=len(chr_forest.nodes),
        cherry_leaves=len(chr_forest.leaf_probs),
        cherry_rom_bytes=chr_forest.rom_bytes,
        total_rom_bytes=std_forest.rom_bytes + chr_forest.rom_bytes,
    )
