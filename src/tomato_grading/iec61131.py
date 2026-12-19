"""Vendor-portable IEC 61131-3 Structured Text transpiler and verification simulator."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from tomato_grading.codegen import FlattenedForest, flatten_estimator_preorder
from tomato_grading.domain import BatchMode
from tomato_grading.features import ALL_FEATURE_COLUMNS
from tomato_grading.modeling import TrainedBatchModel
from tomato_grading.recipes import SortingRecipe

ST_FILENAME = "TomatoSortingFB.st"
ST_MAX_INT16_INDEX = 32767
ST_BOUNDED_DEPTH_GUARD = 64

_ARRAY_PATTERN_CACHE: dict[str, re.Pattern[str]] = {}
_PARSED_FOREST_CACHE: dict[
    tuple[str, int, str],
    tuple[
        int,
        npt.NDArray[np.int32],
        npt.NDArray[np.float32],
        npt.NDArray[np.int32],
        npt.NDArray[np.int32],
        npt.NDArray[np.float32],
    ],
] = {}
_DEPTH_GUARD_RE = re.compile(
    r"WHILE\s+\(feat_idx\s*>=\s*0\)\s+AND\s+\(depth_steps\s*<\s*(\d+)\)\s+DO"
)


@dataclass(frozen=True, slots=True)
class IecExportSummary:
    """Audit summary returned after exporting the IEC 61131-3 Structured Text POU."""

    st_path: Path
    standard_nodes: int
    standard_leaves: int
    cherry_nodes: int
    cherry_leaves: int
    total_lines: int
    size_kb: float


@dataclass(frozen=True, slots=True)
class StSimulatedDecision:
    """Result of executing the Structured Text FB_TomatoSorter decision pipeline."""

    action: int
    eject_valve_open: bool
    reason: int
    predicted_grade_id: int
    size_anomaly: bool
    confidence: float
    ripeness_pct: float
    class_probs: tuple[float, float, float, float, float]


def _fmt_st_real(value: float) -> str:
    """Format a scalar as an IEEE-754 single-precision IEC 61131-3 REAL literal."""
    v32 = float(np.float32(value))
    text = repr(v32)
    if "e" in text or "E" in text:
        mantissa, exponent = text.lower().split("e", 1)
        if "." not in mantissa:
            mantissa += ".0"
        return f"{mantissa}E{exponent}"
    if "." not in text:
        text += ".0"
    return text


def _format_st_int_array(name: str, values: list[int] | tuple[int, ...], per_line: int = 12) -> str:
    """Render a 0-based IEC 61131-3 INT constant array declaration without trailing commas."""
    if not values:
        raise ValueError(f"IEC 61131-3 array {name} cannot be empty")
    upper = len(values) - 1
    rows: list[str] = []
    for idx in range(0, len(values), per_line):
        chunk = ", ".join(str(v) for v in values[idx : idx + per_line])
        rows.append(f"            {chunk}")
    joined = ",\n".join(rows)
    return f"        {name} : ARRAY[0..{upper}] OF INT := [\n{joined}\n        ];"


def _format_st_real_array(
    name: str,
    values: list[float] | tuple[float, ...],
    per_line: int = 6,
) -> str:
    """Render a 0-based IEC 61131-3 REAL constant array declaration without trailing commas."""
    if not values:
        raise ValueError(f"IEC 61131-3 array {name} cannot be empty")
    upper = len(values) - 1
    rows: list[str] = []
    for idx in range(0, len(values), per_line):
        chunk = ", ".join(_fmt_st_real(v) for v in values[idx : idx + per_line])
        rows.append(f"            {chunk}")
    joined = ",\n".join(rows)
    return f"        {name} : ARRAY[0..{upper}] OF REAL := [\n{joined}\n        ];"


def _validate_st_index_bounds(label: str, forest: FlattenedForest) -> None:
    """Ensure node and flattened leaf indices fit signed 16-bit IEC 61131-3 INT bounds."""
    total_leaf_entries = len(forest.leaf_probs) * forest.n_classes
    if len(forest.nodes) > ST_MAX_INT16_INDEX or total_leaf_entries > ST_MAX_INT16_INDEX:
        raise ValueError(
            f"{label} forest exceeds IEC 61131-3 INT index capacity ({ST_MAX_INT16_INDEX}): "
            f"nodes={len(forest.nodes)}, leaf_entries={total_leaf_entries}"
        )


def _format_st_forest_constants(prefix: str, forest: FlattenedForest) -> str:
    """Render all 5 flat constant arrays for one FlattenedForest."""
    thresh_vals = [node.threshold for node in forest.nodes]
    feat_vals = [node.feature_index for node in forest.nodes]
    right_or_leaf_vals = [node.right_or_leaf for node in forest.nodes]
    flat_leaf_probs = [prob for leaf in forest.leaf_probs for prob in leaf]

    blocks = [
        _format_st_int_array(f"{prefix}_TREE_ROOTS", forest.tree_roots, per_line=12),
        _format_st_real_array(f"{prefix}_NODE_THRESH", thresh_vals, per_line=6),
        _format_st_int_array(f"{prefix}_NODE_FEAT", feat_vals, per_line=12),
        _format_st_int_array(f"{prefix}_NODE_RIGHT_OR_LEAF", right_or_leaf_vals, per_line=12),
        _format_st_real_array(f"{prefix}_LEAF_PROBS", flat_leaf_probs, per_line=forest.n_classes),
    ]
    return "\n".join(blocks)


def export_iec61131_structured_text(
    std_model: TrainedBatchModel,
    chr_model: TrainedBatchModel,
    output_dir: Path,
) -> IecExportSummary:
    """
    Export trained Standard and Cherry tree ensembles to IEC 61131-3 Structured Text.

    Generates ``TomatoSortingFB.st`` compatible with CODESYS v3.5, Beckhoff TwinCAT 3,
    and Siemens TIA Portal (SCL) using zero dynamic allocation, zero pointers, and a
    bounded tree-traversal loop guard.
    """
    if std_model.batch_mode is not BatchMode.STANDARD:
        raise ValueError("std_model must have batch_mode == BatchMode.STANDARD")
    if chr_model.batch_mode is not BatchMode.CHERRY:
        raise ValueError("chr_model must have batch_mode == BatchMode.CHERRY")
    if std_model.feature_columns != chr_model.feature_columns:
        raise ValueError("STANDARD and CHERRY models must share identical feature_columns order")

    std_forest = flatten_estimator_preorder(std_model)
    chr_forest = flatten_estimator_preorder(chr_model)
    if std_forest.n_classes != 5:
        raise ValueError(f"Expected 5 Standard classes, got {std_forest.n_classes}")
    if chr_forest.n_classes != 3:
        raise ValueError(f"Expected 3 Cherry classes, got {chr_forest.n_classes}")

    _validate_st_index_bounds("Standard", std_forest)
    _validate_st_index_bounds("Cherry", chr_forest)

    feature_indices = [ALL_FEATURE_COLUMNS.index(col) for col in std_model.feature_columns]
    n_features = std_forest.n_features
    feature_map_lines = "\n".join(
        f" *   model_features[{slot:2d}] <- all_features[{raw_idx:2d}] ({col})"
        for slot, (raw_idx, col) in enumerate(
            zip(feature_indices, std_model.feature_columns, strict=True)
        )
    )

    std_constants = _format_st_forest_constants("STD", std_forest)
    chr_constants = _format_st_forest_constants("CHR", chr_forest)

    std_last_tree = std_forest.n_trees - 1
    chr_last_tree = chr_forest.n_trees - 1
    std_trees_real = _fmt_st_real(float(std_forest.n_trees))
    chr_trees_real = _fmt_st_real(float(chr_forest.n_trees))

    std_summary = (
        f"{std_model.model_spec.model_key} "
        f"({std_forest.n_trees} trees, {len(std_forest.nodes)} nodes, "
        f"{len(std_forest.leaf_probs)} leaves)"
    )
    chr_summary = (
        f"{chr_model.model_spec.model_key} "
        f"({chr_forest.n_trees} trees, {len(chr_forest.nodes)} nodes, "
        f"{len(chr_forest.leaf_probs)} leaves)"
    )

    st_content = f"""(*
 * Auto-generated by tomato_grading.iec61131 — do not edit manually.
 * Target standard : IEC 61131-3 Structured Text (CODESYS v3.5 / TwinCAT 3 / TIA Portal SCL)
 * Feature set     : {std_model.feature_set_name} ({n_features} REAL inputs)
 * Standard model  : {std_summary}
 * Cherry model    : {chr_summary}
 *
 * Input feature mapping:
{feature_map_lines}
 *)

TYPE ST_TgSortingRecipe :
STRUCT
    batch_mode : DINT;
    use_ripeness_window : BOOL;
    min_ripeness_pct : REAL;
    max_ripeness_pct : REAL;
    allowed_grades_mask : DWORD;
    min_confidence : REAL;
    eject_on_size_anomaly : BOOL;
    standard_min_transit_len : REAL;
    cherry_max_transit_len : REAL;
END_STRUCT
END_TYPE

TYPE ST_TgDecision :
STRUCT
    action : DINT;
    eject_valve_open : BOOL;
    reason : DINT;
    predicted_grade_id : DINT;
    size_anomaly : BOOL;
    confidence : REAL;
    ripeness_pct : REAL;
    class_probs : ARRAY[0..4] OF REAL;
END_STRUCT
END_TYPE

FUNCTION_BLOCK FB_TomatoSorter
VAR_INPUT
    model_features : ARRAY[0..{n_features - 1}] OF REAL;
    transit_len : REAL;
    valid_slices : UDINT;
    recipe : ST_TgSortingRecipe;
END_VAR
VAR_OUTPUT
    decision : ST_TgDecision;
END_VAR
VAR
    tree_idx : INT;
    class_idx : INT;
    node_idx : INT;
    feat_idx : INT;
    right_or_leaf : INT;
    leaf_base : INT;
    depth_steps : INT;
    n_active_classes : INT;
    best_idx : INT;
    best_grade_idx : INT;
    best_grade_id : DINT;
    thresh : REAL;
    inv_trees : REAL;
    raw_probs : ARRAY[0..4] OF REAL;
    total_prob : REAL;
    norm_p : REAL;
    best_prob : REAL;
    weighted_ripeness : REAL;
    ripeness_val : REAL;
    confidence_val : REAL;
    is_size_anomaly : BOOL;
END_VAR
VAR CONSTANT
        STD_CLASS_IDS : ARRAY[0..4] OF DINT := [0, 1, 2, 3, 4];
        CHR_CLASS_IDS : ARRAY[0..2] OF DINT := [5, 6, 7];
        GRADE_BIT_MASKS : ARRAY[0..7] OF DWORD := [
            DWORD#16#00000001, DWORD#16#00000002, DWORD#16#00000004, DWORD#16#00000008,
            DWORD#16#00000010, DWORD#16#00000020, DWORD#16#00000040, DWORD#16#00000080
        ];
{std_constants}
{chr_constants}
END_VAR

FOR class_idx := 0 TO 4 DO
    raw_probs[class_idx] := 0.0;
    decision.class_probs[class_idx] := 0.0;
END_FOR;

IF recipe.batch_mode = 0 THEN
    n_active_classes := 5;
    FOR tree_idx := 0 TO {std_last_tree} DO
        node_idx := STD_TREE_ROOTS[tree_idx];
        feat_idx := STD_NODE_FEAT[node_idx];
        depth_steps := 0;
        WHILE (feat_idx >= 0) AND (depth_steps < {ST_BOUNDED_DEPTH_GUARD}) DO
            thresh := STD_NODE_THRESH[node_idx];
            right_or_leaf := STD_NODE_RIGHT_OR_LEAF[node_idx];
            IF model_features[feat_idx] <= thresh THEN
                node_idx := node_idx + 1;
            ELSE
                node_idx := right_or_leaf;
            END_IF;
            feat_idx := STD_NODE_FEAT[node_idx];
            depth_steps := depth_steps + 1;
        END_WHILE;
        IF feat_idx < 0 THEN
            leaf_base := STD_NODE_RIGHT_OR_LEAF[node_idx] * 5;
            FOR class_idx := 0 TO 4 DO
                raw_probs[class_idx] :=
                    raw_probs[class_idx] + STD_LEAF_PROBS[leaf_base + class_idx];
            END_FOR;
        END_IF;
    END_FOR;
    inv_trees := 1.0 / {std_trees_real};
    FOR class_idx := 0 TO 4 DO
        raw_probs[class_idx] := raw_probs[class_idx] * inv_trees;
    END_FOR;
ELSE
    n_active_classes := 3;
    FOR tree_idx := 0 TO {chr_last_tree} DO
        node_idx := CHR_TREE_ROOTS[tree_idx];
        feat_idx := CHR_NODE_FEAT[node_idx];
        depth_steps := 0;
        WHILE (feat_idx >= 0) AND (depth_steps < {ST_BOUNDED_DEPTH_GUARD}) DO
            thresh := CHR_NODE_THRESH[node_idx];
            right_or_leaf := CHR_NODE_RIGHT_OR_LEAF[node_idx];
            IF model_features[feat_idx] <= thresh THEN
                node_idx := node_idx + 1;
            ELSE
                node_idx := right_or_leaf;
            END_IF;
            feat_idx := CHR_NODE_FEAT[node_idx];
            depth_steps := depth_steps + 1;
        END_WHILE;
        IF feat_idx < 0 THEN
            leaf_base := CHR_NODE_RIGHT_OR_LEAF[node_idx] * 3;
            FOR class_idx := 0 TO 2 DO
                raw_probs[class_idx] :=
                    raw_probs[class_idx] + CHR_LEAF_PROBS[leaf_base + class_idx];
            END_FOR;
        END_IF;
    END_FOR;
    inv_trees := 1.0 / {chr_trees_real};
    FOR class_idx := 0 TO 2 DO
        raw_probs[class_idx] := raw_probs[class_idx] * inv_trees;
    END_FOR;
END_IF;

total_prob := 0.0;
FOR class_idx := 0 TO n_active_classes - 1 DO
    IF raw_probs[class_idx] > 0.0 THEN
        total_prob := total_prob + raw_probs[class_idx];
    END_IF;
END_FOR;
IF total_prob <= 0.0 THEN
    total_prob := 1.0;
END_IF;

best_prob := -1.0;
best_idx := 0;
FOR class_idx := 0 TO n_active_classes - 1 DO
    IF raw_probs[class_idx] > 0.0 THEN
        norm_p := raw_probs[class_idx] / total_prob;
    ELSE
        norm_p := 0.0;
    END_IF;
    decision.class_probs[class_idx] := norm_p;
    IF norm_p > best_prob THEN
        best_prob := norm_p;
        best_idx := class_idx;
    END_IF;
END_FOR;

confidence_val := best_prob;
IF recipe.batch_mode = 0 THEN
    best_grade_idx := best_idx;
    best_grade_id := STD_CLASS_IDS[best_idx];
    weighted_ripeness := (0.0 * decision.class_probs[0])
        + (25.0 * decision.class_probs[1])
        + (50.0 * decision.class_probs[2])
        + (75.0 * decision.class_probs[3])
        + (100.0 * decision.class_probs[4]);
    IF weighted_ripeness < 0.0 THEN
        weighted_ripeness := 0.0;
    ELSIF weighted_ripeness > 100.0 THEN
        weighted_ripeness := 100.0;
    END_IF;
    ripeness_val := weighted_ripeness;
    is_size_anomaly := transit_len <= recipe.standard_min_transit_len;
ELSE
    best_grade_idx := best_idx + 5;
    best_grade_id := CHR_CLASS_IDS[best_idx];
    ripeness_val := -1.0;
    is_size_anomaly := transit_len > recipe.cherry_max_transit_len;
END_IF;

decision.predicted_grade_id := best_grade_id;
decision.size_anomaly := is_size_anomaly;
decision.confidence := confidence_val;
decision.ripeness_pct := ripeness_val;

IF (valid_slices = UDINT#0) OR (transit_len <= 0.0) THEN
    decision.action := 1;
    decision.eject_valve_open := TRUE;
    decision.reason := 1;
ELSIF is_size_anomaly AND recipe.eject_on_size_anomaly THEN
    decision.action := 1;
    decision.eject_valve_open := TRUE;
    decision.reason := 2;
ELSIF confidence_val < recipe.min_confidence THEN
    decision.action := 1;
    decision.eject_valve_open := TRUE;
    decision.reason := 3;
ELSIF (recipe.allowed_grades_mask AND GRADE_BIT_MASKS[best_grade_idx]) = DWORD#16#00000000 THEN
    decision.action := 1;
    decision.eject_valve_open := TRUE;
    decision.reason := 4;
ELSIF (recipe.batch_mode = 0)
    AND recipe.use_ripeness_window
    AND (ripeness_val < recipe.min_ripeness_pct) THEN
    decision.action := 1;
    decision.eject_valve_open := TRUE;
    decision.reason := 5;
ELSIF (recipe.batch_mode = 0)
    AND recipe.use_ripeness_window
    AND (ripeness_val > recipe.max_ripeness_pct) THEN
    decision.action := 1;
    decision.eject_valve_open := TRUE;
    decision.reason := 6;
ELSE
    decision.action := 0;
    decision.eject_valve_open := FALSE;
    decision.reason := 0;
END_IF;

END_FUNCTION_BLOCK
"""

    output_dir.mkdir(parents=True, exist_ok=True)
    st_path = output_dir / ST_FILENAME
    with st_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(st_content)

    total_lines = len(st_content.splitlines())
    size_kb = float(st_path.stat().st_size) / 1024.0

    return IecExportSummary(
        st_path=st_path,
        standard_nodes=len(std_forest.nodes),
        standard_leaves=len(std_forest.leaf_probs),
        cherry_nodes=len(chr_forest.nodes),
        cherry_leaves=len(chr_forest.leaf_probs),
        total_lines=total_lines,
        size_kb=size_kb,
    )


def _extract_st_array_tokens(st_text: str, array_name: str) -> tuple[int, list[str]]:
    """Regex-parse one `ARRAY[0..UPPER] OF <TYPE> := [ ... ];` literal from `.st` text."""
    pattern = _ARRAY_PATTERN_CACHE.get(array_name)
    if pattern is None:
        regex_str = (
            rf"\b{re.escape(array_name)}\s*:\s*ARRAY\[0\.\.(\d+)\]"
            r"\s+OF\s+(?:INT|REAL)\s*:=\s*\[(.*?)\]\s*;"
        )
        pattern = re.compile(regex_str, re.DOTALL)
        _ARRAY_PATTERN_CACHE[array_name] = pattern

    match = pattern.search(st_text)
    if match is None:
        raise ValueError(f"Missing or malformed IEC 61131-3 constant array {array_name!r}")

    upper_bound = int(match.group(1))
    body = match.group(2).strip()
    if body.endswith(","):
        raise ValueError(f"Trailing comma is invalid in IEC 61131-3 array {array_name!r}")

    tokens = [tok.strip() for tok in body.split(",") if tok.strip()]
    expected_len = upper_bound + 1
    if len(tokens) != expected_len:
        raise ValueError(
            f"Array {array_name!r} declared length {expected_len} (0..{upper_bound}), "
            f"but parsed {len(tokens)} elements"
        )
    return expected_len, tokens


def _load_parsed_st_forest(
    st_path: Path,
    batch_mode: BatchMode,
) -> tuple[
    int,
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.float32],
]:
    """Parse and cache flat constant arrays from `TomatoSortingFB.st` keyed by file mtime."""
    stat_res = st_path.stat()
    cache_key = (str(st_path.resolve()), stat_res.st_mtime_ns, batch_mode.value)
    cached = _PARSED_FOREST_CACHE.get(cache_key)
    if cached is not None:
        return cached

    st_text = st_path.read_text(encoding="utf-8")

    guard_matches = _DEPTH_GUARD_RE.findall(st_text)
    if len(guard_matches) < 2:
        raise ValueError(
            f"Expected bounded WHILE depth guard in {st_path}, found {len(guard_matches)} blocks"
        )
    depth_limit = int(guard_matches[0])

    prefix = "STD" if batch_mode is BatchMode.STANDARD else "CHR"
    n_classes = 5 if batch_mode is BatchMode.STANDARD else 3

    _, root_tokens = _extract_st_array_tokens(st_text, f"{prefix}_TREE_ROOTS")
    n_nodes, thresh_tokens = _extract_st_array_tokens(st_text, f"{prefix}_NODE_THRESH")
    n_feat, feat_tokens = _extract_st_array_tokens(st_text, f"{prefix}_NODE_FEAT")
    n_rol, rol_tokens = _extract_st_array_tokens(st_text, f"{prefix}_NODE_RIGHT_OR_LEAF")
    n_leaf_vals, leaf_tokens = _extract_st_array_tokens(st_text, f"{prefix}_LEAF_PROBS")

    if not (n_nodes == n_feat == n_rol):
        raise ValueError(
            f"Mismatched {prefix} node array lengths: "
            f"thresh={n_nodes}, feat={n_feat}, right_or_leaf={n_rol}"
        )
    if n_leaf_vals % n_classes != 0:
        raise ValueError(
            f"{prefix}_LEAF_PROBS length {n_leaf_vals} is not divisible by n_classes={n_classes}"
        )

    tree_roots = np.array([int(tok) for tok in root_tokens], dtype=np.int32)
    node_thresh = np.array([np.float32(float(tok)) for tok in thresh_tokens], dtype=np.float32)
    node_feat = np.array([int(tok) for tok in feat_tokens], dtype=np.int32)
    node_right_or_leaf = np.array([int(tok) for tok in rol_tokens], dtype=np.int32)
    leaf_probs = np.array(
        [np.float32(float(tok)) for tok in leaf_tokens],
        dtype=np.float32,
    ).reshape(-1, n_classes)

    parsed = (depth_limit, tree_roots, node_thresh, node_feat, node_right_or_leaf, leaf_probs)
    _PARSED_FOREST_CACHE[cache_key] = parsed
    return parsed


def parse_and_simulate_st_forest(
    st_path: Path,
    batch_mode: BatchMode,
    feature_matrix: npt.NDArray[np.float32],
) -> npt.NDArray[np.float64]:
    """
    Parse flat `STD_*` or `CHR_*` arrays from `TomatoSortingFB.st` and simulate FP32 inference.

    Executes the exact bounded `WHILE (feat_idx >= 0) AND (depth_steps < 64) DO` tree traversal
    in IEEE-754 float32 arithmetic to verify generated Structured Text parity against Python.
    """
    n_classes = 5 if batch_mode is BatchMode.STANDARD else 3
    (
        depth_limit,
        tree_roots,
        node_thresh,
        node_feat,
        node_right_or_leaf,
        leaf_probs,
    ) = _load_parsed_st_forest(st_path, batch_mode)

    x_arr = np.asarray(feature_matrix, dtype=np.float32)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(1, -1)
    if x_arr.ndim != 2:
        raise ValueError(f"feature_matrix must be 1D or 2D, got shape {x_arr.shape!r}")

    n_samples = x_arr.shape[0]
    inv_trees = np.float32(np.float32(1.0) / np.float32(len(tree_roots)))
    out_probs = np.zeros((n_samples, n_classes), dtype=np.float64)

    for sample_idx in range(n_samples):
        row = x_arr[sample_idx]
        raw_probs = np.zeros(n_classes, dtype=np.float32)
        for root_val in tree_roots:
            node_idx = int(root_val)
            feat_idx = int(node_feat[node_idx])
            depth_steps = 0
            while feat_idx >= 0 and depth_steps < depth_limit:
                thresh = node_thresh[node_idx]
                right_or_leaf = int(node_right_or_leaf[node_idx])
                node_idx = node_idx + 1 if row[feat_idx] <= thresh else right_or_leaf
                feat_idx = int(node_feat[node_idx])
                depth_steps += 1
            if feat_idx >= 0:
                raise RuntimeError(
                    f"Bounded loop guard ({depth_limit}) exceeded on sample {sample_idx}"
                )
            leaf_idx = int(node_right_or_leaf[node_idx])
            raw_probs = (raw_probs + leaf_probs[leaf_idx]).astype(np.float32, copy=False)

        scaled_probs = (raw_probs * inv_trees).astype(np.float32, copy=False)
        out_probs[sample_idx, :] = scaled_probs.astype(np.float64)

    return out_probs


def simulate_st_decision(
    st_path: Path,
    model_features: npt.NDArray[np.float32],
    transit_len: float,
    valid_slices: int,
    recipe: SortingRecipe,
) -> StSimulatedDecision:
    """Execute the full `FB_TomatoSorter` forest + recipe precedence logic in FP32."""
    regs = recipe.to_plc_registers()
    batch_code = int(regs["batch_mode"])
    batch_mode = BatchMode.STANDARD if batch_code == 0 else BatchMode.CHERRY
    n_active = 5 if batch_code == 0 else 3

    vec = np.asarray(model_features, dtype=np.float32).reshape(1, -1)
    raw_f64 = parse_and_simulate_st_forest(st_path, batch_mode, vec)[0]
    raw_f32 = raw_f64.astype(np.float32)

    total_prob = np.float32(0.0)
    for idx in range(n_active):
        if raw_f32[idx] > np.float32(0.0):
            total_prob = np.float32(total_prob + raw_f32[idx])
    if total_prob <= np.float32(0.0):
        total_prob = np.float32(1.0)

    class_probs_list = [0.0, 0.0, 0.0, 0.0, 0.0]
    best_prob = np.float32(-1.0)
    best_idx = 0
    for idx in range(n_active):
        norm_p = (
            np.float32(raw_f32[idx] / total_prob)
            if raw_f32[idx] > np.float32(0.0)
            else np.float32(0.0)
        )
        class_probs_list[idx] = float(norm_p)
        if norm_p > best_prob:
            best_prob = norm_p
            best_idx = idx

    confidence_val = float(best_prob)
    transit_f32 = float(np.float32(transit_len))
    std_min_f32 = float(np.float32(regs["standard_min_transit_len"]))
    chr_max_f32 = float(np.float32(regs["cherry_max_transit_len"]))

    if batch_code == 0:
        best_grade_id = best_idx
        weighted = (
            0.0 * class_probs_list[0]
            + 25.0 * class_probs_list[1]
            + 50.0 * class_probs_list[2]
            + 75.0 * class_probs_list[3]
            + 100.0 * class_probs_list[4]
        )
        ripeness_val = float(np.float32(max(0.0, min(100.0, weighted))))
        is_size_anomaly = transit_f32 <= std_min_f32
    else:
        best_grade_id = best_idx + 5
        ripeness_val = -1.0
        is_size_anomaly = transit_f32 > chr_max_f32

    allowed_mask = int(regs["allowed_grades_mask"])
    use_ripeness_window = bool(regs["use_ripeness_window"])
    eject_on_size_anomaly = bool(regs["eject_on_size_anomaly"])
    min_conf = float(np.float32(regs["min_confidence"]))
    min_ripe = float(np.float32(regs["min_ripeness_pct"]))
    max_ripe = float(np.float32(regs["max_ripeness_pct"]))

    if valid_slices <= 0 or transit_f32 <= 0.0:
        action, eject_open, reason = 1, True, 1
    elif is_size_anomaly and eject_on_size_anomaly:
        action, eject_open, reason = 1, True, 2
    elif confidence_val < min_conf:
        action, eject_open, reason = 1, True, 3
    elif (allowed_mask & (1 << best_grade_id)) == 0:
        action, eject_open, reason = 1, True, 4
    elif batch_code == 0 and use_ripeness_window and ripeness_val < min_ripe:
        action, eject_open, reason = 1, True, 5
    elif batch_code == 0 and use_ripeness_window and ripeness_val > max_ripe:
        action, eject_open, reason = 1, True, 6
    else:
        action, eject_open, reason = 0, False, 0

    return StSimulatedDecision(
        action=action,
        eject_valve_open=eject_open,
        reason=reason,
        predicted_grade_id=best_grade_id,
        size_anomaly=is_size_anomaly,
        confidence=confidence_val,
        ripeness_pct=ripeness_val,
        class_probs=(
            class_probs_list[0],
            class_probs_list[1],
            class_probs_list[2],
            class_probs_list[3],
            class_probs_list[4],
        ),
    )
