"""Scientific ML validation, cross-campaign domain-shift audit, and ablation benchmark."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from tomato_grading.domain import GRADE_BY_ID, BatchMode, compute_ripeness_pct, grade_ids_for_batch
from tomato_grading.features import FEATURE_SETS, get_feature_columns
from tomato_grading.modeling import (
    BYTES_PER_PLC_TREE_NODE,
    CANDIDATE_MODELS,
    DEFAULT_FEATURE_SET,
    DEFAULT_MODEL_KEY,
    build_estimator,
    count_estimator_nodes,
    get_model_spec,
)
from tomato_grading.recipes import BUYER_PRESETS, evaluate_sorting_decision


@dataclass(frozen=True, slots=True)
class BatchCVMetrics:
    """Stratified out-of-fold validation metrics for one batch mode."""

    batch_mode: BatchMode
    feature_set_name: str
    model_key: str
    n_samples: int
    n_splits: int
    class_ids: tuple[int, ...]
    accuracy_pct: float
    fold_accuracies_pct: tuple[float, ...]
    macro_f1_pct: float
    per_grade_f1_pct: dict[int, float]
    confusion_matrix: list[list[int]]
    adjacent_accuracy_pct: float | None
    quadratic_weighted_kappa: float | None
    ripeness_mae_pct: float | None
    ripeness_rmse_pct: float | None
    recipe_sorting_accuracy_pct: dict[str, float]
    total_tree_nodes: int
    estimated_flash_kb: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return {
            "batch_mode": self.batch_mode.value,
            "feature_set_name": self.feature_set_name,
            "model_key": self.model_key,
            "n_samples": self.n_samples,
            "n_splits": self.n_splits,
            "class_ids": list(self.class_ids),
            "accuracy_pct": round(self.accuracy_pct, 3),
            "fold_accuracies_pct": [round(v, 3) for v in self.fold_accuracies_pct],
            "macro_f1_pct": round(self.macro_f1_pct, 3),
            "per_grade_f1_pct": {str(k): round(v, 3) for k, v in self.per_grade_f1_pct.items()},
            "confusion_matrix": self.confusion_matrix,
            "adjacent_accuracy_pct": (
                round(self.adjacent_accuracy_pct, 3)
                if self.adjacent_accuracy_pct is not None
                else None
            ),
            "quadratic_weighted_kappa": (
                round(self.quadratic_weighted_kappa, 4)
                if self.quadratic_weighted_kappa is not None
                else None
            ),
            "ripeness_mae_pct": (
                round(self.ripeness_mae_pct, 3) if self.ripeness_mae_pct is not None else None
            ),
            "ripeness_rmse_pct": (
                round(self.ripeness_rmse_pct, 3) if self.ripeness_rmse_pct is not None else None
            ),
            "recipe_sorting_accuracy_pct": {
                k: round(v, 3) for k, v in self.recipe_sorting_accuracy_pct.items()
            },
            "total_tree_nodes": self.total_tree_nodes,
            "estimated_flash_kb": round(self.estimated_flash_kb, 3),
        }


def evaluate_batch_cv(
    df: pd.DataFrame,
    batch_mode: BatchMode,
    *,
    feature_set_name: str = DEFAULT_FEATURE_SET,
    model_key: str = DEFAULT_MODEL_KEY,
    n_splits: int = 5,
    random_state: int = 42,
) -> BatchCVMetrics:
    """Run StratifiedKFold cross-validation and compute optical + recipe sorting metrics."""
    spec = get_model_spec(model_key)
    feature_cols = get_feature_columns(feature_set_name)

    sub = df[df["batch_mode"] == batch_mode.value].reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No samples found for batch_mode={batch_mode.value!r}")

    class_ids = grade_ids_for_batch(batch_mode)
    x_arr = sub[list(feature_cols)].to_numpy(dtype=np.float32)
    y_arr = sub["grade_id"].to_numpy(dtype=np.int64)

    min_class_count = int(pd.Series(y_arr).value_counts().min())
    effective_splits = max(2, min(n_splits, min_class_count))
    skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)

    oof_proba = np.zeros((len(sub), len(class_ids)), dtype=np.float64)
    fold_accs: list[float] = []

    for train_idx, test_idx in skf.split(x_arr, y_arr):
        est = build_estimator(spec, random_state=random_state)
        est.fit(x_arr[train_idx], y_arr[train_idx])
        fold_proba = np.asarray(est.predict_proba(x_arr[test_idx]), dtype=np.float64)
        oof_proba[test_idx] = fold_proba
        fold_pred = np.array(
            [class_ids[int(i)] for i in np.argmax(fold_proba, axis=1)],
            dtype=np.int64,
        )
        fold_accs.append(float(accuracy_score(y_arr[test_idx], fold_pred) * 100.0))

    y_pred = np.array([class_ids[int(i)] for i in np.argmax(oof_proba, axis=1)], dtype=np.int64)

    acc_pct = float(accuracy_score(y_arr, y_pred) * 100.0)
    macro_f1 = float(f1_score(y_arr, y_pred, labels=list(class_ids), average="macro") * 100.0)
    per_class_f1_arr = f1_score(y_arr, y_pred, labels=list(class_ids), average=None)
    per_grade_f1 = {
        gid: float(score * 100.0)
        for gid, score in zip(class_ids, per_class_f1_arr, strict=True)
    }
    cm = confusion_matrix(y_arr, y_pred, labels=list(class_ids)).tolist()

    adjacent_acc: float | None = None
    qwk: float | None = None
    ripeness_mae: float | None = None
    ripeness_rmse: float | None = None

    if batch_mode is BatchMode.STANDARD:
        adjacent_acc = float(np.mean(np.abs(y_arr - y_pred) <= 1) * 100.0)
        qwk = float(cohen_kappa_score(y_arr, y_pred, weights="quadratic"))
        true_rip = np.array(
            [float(GRADE_BY_ID[int(g)].ripeness_anchor_pct or 0.0) for g in y_arr],
            dtype=np.float64,
        )
        pred_rip = np.array(
            [
                float(
                    compute_ripeness_pct(
                        {gid: float(p) for gid, p in zip(class_ids, row, strict=True)},
                        BatchMode.STANDARD,
                    )
                    or 0.0
                )
                for row in oof_proba
            ],
            dtype=np.float64,
        )
        errors = pred_rip - true_rip
        ripeness_mae = float(np.mean(np.abs(errors)))
        ripeness_rmse = float(np.sqrt(np.mean(errors**2)))

    # Operational KEEP/EJECT accuracy across all buyer presets for this batch mode
    nominal_transit = 24.0 if batch_mode is BatchMode.STANDARD else 8.0
    recipe_accs: dict[str, float] = {}
    for recipe_id, recipe in BUYER_PRESETS.items():
        if recipe.batch_mode is not batch_mode:
            continue
        eval_recipe = replace(recipe, eject_on_size_anomaly=False)
        matches = 0
        for row_idx, true_gid in enumerate(y_arr):
            true_probs = {gid: (1.0 if gid == int(true_gid) else 0.0) for gid in class_ids}
            pred_probs = {
                gid: float(p) for gid, p in zip(class_ids, oof_proba[row_idx], strict=True)
            }
            true_dec = evaluate_sorting_decision(
                batch_mode, true_probs, nominal_transit, 5, eval_recipe
            )
            pred_dec = evaluate_sorting_decision(
                batch_mode, pred_probs, nominal_transit, 5, eval_recipe
            )
            if true_dec.action is pred_dec.action:
                matches += 1
        recipe_accs[recipe_id] = float(matches) / float(len(y_arr)) * 100.0

    # Fit full model on this batch to measure exact Flash footprint
    full_est = build_estimator(spec, random_state=random_state)
    full_est.fit(x_arr, y_arr)
    total_nodes = count_estimator_nodes(full_est)
    flash_kb = float(total_nodes * BYTES_PER_PLC_TREE_NODE) / 1024.0

    return BatchCVMetrics(
        batch_mode=batch_mode,
        feature_set_name=feature_set_name,
        model_key=model_key,
        n_samples=len(sub),
        n_splits=effective_splits,
        class_ids=class_ids,
        accuracy_pct=acc_pct,
        fold_accuracies_pct=tuple(fold_accs),
        macro_f1_pct=macro_f1,
        per_grade_f1_pct=per_grade_f1,
        confusion_matrix=cm,
        adjacent_accuracy_pct=adjacent_acc,
        quadratic_weighted_kappa=qwk,
        ripeness_mae_pct=ripeness_mae,
        ripeness_rmse_pct=ripeness_rmse,
        recipe_sorting_accuracy_pct=recipe_accs,
        total_tree_nodes=total_nodes,
        estimated_flash_kb=flash_kb,
    )


@dataclass(frozen=True, slots=True)
class CrossCampaignShiftResult:
    """Domain-shift audit across Day 1 and Day 2 on shared grades (0=Green, 4=Full Red)."""

    feature_set_name: str
    model_key: str
    shared_grade_ids: tuple[int, ...]
    day1_samples: int
    day2_samples: int
    day1_to_day2_accuracy_pct: float
    day2_to_day1_accuracy_pct: float
    mean_cross_campaign_accuracy_pct: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize domain-shift audit to a JSON-compatible dictionary."""
        return {
            "feature_set_name": self.feature_set_name,
            "model_key": self.model_key,
            "shared_grade_ids": list(self.shared_grade_ids),
            "day1_samples": self.day1_samples,
            "day2_samples": self.day2_samples,
            "day1_to_day2_accuracy_pct": round(self.day1_to_day2_accuracy_pct, 3),
            "day2_to_day1_accuracy_pct": round(self.day2_to_day1_accuracy_pct, 3),
            "mean_cross_campaign_accuracy_pct": round(self.mean_cross_campaign_accuracy_pct, 3),
        }


def evaluate_cross_campaign_domain_shift(
    df: pd.DataFrame,
    *,
    feature_set_name: str = DEFAULT_FEATURE_SET,
    model_key: str = DEFAULT_MODEL_KEY,
    random_state: int = 42,
) -> CrossCampaignShiftResult:
    """Train on Campaign Day 1 and test on Campaign Day 2 (and vice versa) on shared classes."""
    spec = get_model_spec(model_key)
    feature_cols = get_feature_columns(feature_set_name)

    shared_grades = (0, 4)
    sub = df[df["grade_id"].isin(shared_grades)].reset_index(drop=True)
    day1_mask = (sub["campaign_id"] == "campaign_2026_07_09_day1").to_numpy()
    day2_mask = (sub["campaign_id"] == "campaign_2026_07_10_day2").to_numpy()

    if not np.any(day1_mask) or not np.any(day2_mask):
        raise ValueError("Both Day 1 and Day 2 campaigns must be present for domain-shift audit")

    x_arr = sub[list(feature_cols)].to_numpy(dtype=np.float32)
    y_arr = sub["grade_id"].to_numpy(dtype=np.int64)

    est_1to2 = build_estimator(spec, random_state=random_state)
    est_1to2.fit(x_arr[day1_mask], y_arr[day1_mask])
    pred_day2 = est_1to2.predict(x_arr[day2_mask])
    acc_1to2 = float(accuracy_score(y_arr[day2_mask], pred_day2) * 100.0)

    est_2to1 = build_estimator(spec, random_state=random_state)
    est_2to1.fit(x_arr[day2_mask], y_arr[day2_mask])
    pred_day1 = est_2to1.predict(x_arr[day1_mask])
    acc_2to1 = float(accuracy_score(y_arr[day1_mask], pred_day1) * 100.0)

    return CrossCampaignShiftResult(
        feature_set_name=feature_set_name,
        model_key=model_key,
        shared_grade_ids=shared_grades,
        day1_samples=int(np.sum(day1_mask)),
        day2_samples=int(np.sum(day2_mask)),
        day1_to_day2_accuracy_pct=acc_1to2,
        day2_to_day1_accuracy_pct=acc_2to1,
        mean_cross_campaign_accuracy_pct=0.5 * (acc_1to2 + acc_2to1),
    )


@dataclass(frozen=True, slots=True)
class AblationEntry:
    """Single row of the feature-set × model ablation benchmark."""

    feature_set_name: str
    model_key: str
    standard_cv: BatchCVMetrics
    cherry_cv: BatchCVMetrics
    cross_campaign: CrossCampaignShiftResult
    combined_flash_kb: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize ablation entry to JSON-compatible dictionary."""
        return {
            "feature_set_name": self.feature_set_name,
            "model_key": self.model_key,
            "combined_flash_kb": round(self.combined_flash_kb, 3),
            "standard_cv": self.standard_cv.to_dict(),
            "cherry_cv": self.cherry_cv.to_dict(),
            "cross_campaign": self.cross_campaign.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class AblationBenchmarkReport:
    """Complete ablation comparison across all feature sets and candidate models."""

    entries: tuple[AblationEntry, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize full benchmark report to JSON-compatible dictionary."""
        return {"entries": [entry.to_dict() for entry in self.entries]}


def run_ablation_benchmark(
    df: pd.DataFrame,
    *,
    random_state: int = 42,
) -> AblationBenchmarkReport:
    """Evaluate every (feature_set, candidate_model) pair across Standard, Cherry, and Day 1<->2."""
    entries: list[AblationEntry] = []
    for feature_set_name in FEATURE_SETS:
        for model_key in CANDIDATE_MODELS:
            std_cv = evaluate_batch_cv(
                df,
                BatchMode.STANDARD,
                feature_set_name=feature_set_name,
                model_key=model_key,
                random_state=random_state,
            )
            chr_cv = evaluate_batch_cv(
                df,
                BatchMode.CHERRY,
                feature_set_name=feature_set_name,
                model_key=model_key,
                random_state=random_state,
            )
            shift = evaluate_cross_campaign_domain_shift(
                df,
                feature_set_name=feature_set_name,
                model_key=model_key,
                random_state=random_state,
            )
            entries.append(
                AblationEntry(
                    feature_set_name=feature_set_name,
                    model_key=model_key,
                    standard_cv=std_cv,
                    cherry_cv=chr_cv,
                    cross_campaign=shift,
                    combined_flash_kb=std_cv.estimated_flash_kb + chr_cv.estimated_flash_kb,
                )
            )
    return AblationBenchmarkReport(entries=tuple(entries))
