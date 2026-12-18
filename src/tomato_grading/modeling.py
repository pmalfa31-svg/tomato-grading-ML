"""FP32-aligned ML model registry, training pipeline, and artifact persistence."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from tomato_grading.domain import BatchMode, grade_ids_for_batch
from tomato_grading.features import get_feature_columns

PLC_NODE_BYTES = 8
PLC_FLOAT_BYTES = 4
PLC_ROOT_INDEX_BYTES = 2
DEFAULT_FEATURE_SET = "invariant_spectral"
DEFAULT_MODEL_KEY = "et_35_d7"

ModelFamily = Literal["decision_tree", "random_forest", "extra_trees"]


class TreeEnsembleEstimator(Protocol):
    """Structural protocol satisfied by scikit-learn tree and ensemble classifiers."""

    classes_: Any
    feature_importances_: Any

    def fit(self, x: Any, y: Any) -> Any:
        """Fit classifier on feature matrix and target labels."""

    def predict(self, x: Any) -> Any:
        """Predict class labels for samples."""

    def predict_proba(self, x: Any) -> Any:
        """Predict class probabilities for samples."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Declarative specification for a PLC-exportable tree or ensemble classifier."""

    model_key: str
    family: ModelFamily
    n_estimators: int
    max_depth: int
    min_samples_leaf: int
    description: str


CANDIDATE_MODELS: dict[str, ModelSpec] = {
    "dt_d6": ModelSpec(
        model_key="dt_d6",
        family="decision_tree",
        n_estimators=1,
        max_depth=6,
        min_samples_leaf=1,
        description="Ultra-compact single Decision Tree baseline (depth 6).",
    ),
    "rf_35_d6": ModelSpec(
        model_key="rf_35_d6",
        family="random_forest",
        n_estimators=35,
        max_depth=6,
        min_samples_leaf=1,
        description="Random Forest baseline (35 trees, max depth 6).",
    ),
    "rf_50_d7_leaf2": ModelSpec(
        model_key="rf_50_d7_leaf2",
        family="random_forest",
        n_estimators=50,
        max_depth=7,
        min_samples_leaf=2,
        description="Regularized Random Forest (50 trees, max depth 7, min_leaf 2).",
    ),
    "et_35_d7": ModelSpec(
        model_key="et_35_d7",
        family="extra_trees",
        n_estimators=35,
        max_depth=7,
        min_samples_leaf=1,
        description="Pareto champion Extra Trees (35 trees, max depth 7).",
    ),
    "et_50_d7": ModelSpec(
        model_key="et_50_d7",
        family="extra_trees",
        n_estimators=50,
        max_depth=7,
        min_samples_leaf=1,
        description="Higher-capacity Extra Trees (50 trees, max depth 7).",
    ),
}


def get_model_spec(model_key: str) -> ModelSpec:
    """Return a registered ModelSpec by key."""
    if model_key not in CANDIDATE_MODELS:
        available = ", ".join(sorted(CANDIDATE_MODELS))
        raise KeyError(f"Unknown model_key {model_key!r}. Available: {available}")
    return CANDIDATE_MODELS[model_key]


def build_estimator(spec: ModelSpec, random_state: int = 42) -> TreeEnsembleEstimator:
    """Instantiate an untrained scikit-learn tree or ensemble from ModelSpec."""
    if spec.family == "decision_tree":
        return cast(
            TreeEnsembleEstimator,
            DecisionTreeClassifier(
                max_depth=spec.max_depth,
                min_samples_leaf=spec.min_samples_leaf,
                class_weight="balanced",
                random_state=random_state,
            ),
        )
    if spec.family == "random_forest":
        return cast(
            TreeEnsembleEstimator,
            RandomForestClassifier(
                n_estimators=spec.n_estimators,
                max_depth=spec.max_depth,
                min_samples_leaf=spec.min_samples_leaf,
                class_weight="balanced",
                random_state=random_state,
            ),
        )
    return cast(
        TreeEnsembleEstimator,
        ExtraTreesClassifier(
            n_estimators=spec.n_estimators,
            max_depth=spec.max_depth,
            min_samples_leaf=spec.min_samples_leaf,
            class_weight="balanced",
            random_state=random_state,
        ),
    )


def count_estimator_nodes(estimator: TreeEnsembleEstimator) -> int:
    """Count total decision + leaf nodes across a tree or ensemble."""
    raw: Any = estimator
    if hasattr(raw, "estimators_"):
        return int(sum(int(tree.tree_.node_count) for tree in raw.estimators_))
    return int(raw.tree_.node_count)


def estimate_plc_rom_bytes(estimator: TreeEnsembleEstimator) -> int:
    """Compute exact C/C++17 Flash/ROM bytes matching FlattenedForest.rom_bytes."""
    raw: Any = estimator
    trees: list[Any] = list(raw.estimators_) if hasattr(raw, "estimators_") else [raw]
    n_classes = len(raw.classes_)
    total_nodes = sum(int(t.tree_.node_count) for t in trees)
    total_leaves = sum(int((t.tree_.children_left == -1).sum()) for t in trees)
    return (
        total_nodes * PLC_NODE_BYTES
        + total_leaves * n_classes * PLC_FLOAT_BYTES
        + len(trees) * PLC_ROOT_INDEX_BYTES
        + n_classes * 4
    )


@dataclass(frozen=True, slots=True)
class TrainedBatchModel:
    """Trained per-batch classifier paired with FP32 schema & Flash footprint metadata."""

    batch_mode: BatchMode
    model_spec: ModelSpec
    feature_set_name: str
    feature_columns: tuple[str, ...]
    class_ids: tuple[int, ...]
    estimator: TreeEnsembleEstimator
    n_samples: int
    total_tree_nodes: int
    estimated_flash_kb: float
    feature_importances: dict[str, float]
    trained_at_utc: str

    def predict_batch_proba(
        self,
        df_or_array: pd.DataFrame | npt.NDArray[np.floating[Any]],
    ) -> npt.NDArray[np.float64]:
        """Predict class probabilities with FP32 input alignment matching the C/C++ runtime."""
        if isinstance(df_or_array, pd.DataFrame):
            missing = [col for col in self.feature_columns if col not in df_or_array.columns]
            if missing:
                raise ValueError(f"Missing feature columns for prediction: {missing}")
            x_arr = df_or_array[list(self.feature_columns)].to_numpy(dtype=np.float32)
        else:
            x_arr = np.asarray(df_or_array, dtype=np.float32)
            if x_arr.ndim == 1:
                x_arr = x_arr.reshape(1, -1)
            if x_arr.shape[1] != len(self.feature_columns):
                raise ValueError(
                    f"Expected {len(self.feature_columns)} features, got {x_arr.shape[1]}"
                )
        return np.asarray(self.estimator.predict_proba(x_arr), dtype=np.float64)

    def predict_single_proba(
        self,
        feature_values: Mapping[str, float] | Sequence[float],
    ) -> dict[int, float]:
        """Predict `{grade_id: probability}` for a single scanned fruit."""
        if isinstance(feature_values, Mapping):
            missing = [col for col in self.feature_columns if col not in feature_values]
            if missing:
                raise ValueError(f"Missing feature keys: {missing}")
            vec = np.array(
                [float(feature_values[col]) for col in self.feature_columns],
                dtype=np.float32,
            ).reshape(1, -1)
        else:
            if len(feature_values) != len(self.feature_columns):
                raise ValueError(
                    f"Expected {len(self.feature_columns)} feature values, "
                    f"got {len(feature_values)}"
                )
            vec = np.array([float(v) for v in feature_values], dtype=np.float32).reshape(1, -1)

        probs = np.asarray(self.estimator.predict_proba(vec), dtype=np.float64)[0]
        return {gid: float(prob) for gid, prob in zip(self.class_ids, probs, strict=True)}

    def to_metadata_dict(self) -> dict[str, Any]:
        """Serialize non-binary model provenance and Flash budget metadata."""
        return {
            "batch_mode": self.batch_mode.value,
            "model_key": self.model_spec.model_key,
            "family": self.model_spec.family,
            "n_estimators": self.model_spec.n_estimators,
            "max_depth": self.model_spec.max_depth,
            "min_samples_leaf": self.model_spec.min_samples_leaf,
            "feature_set_name": self.feature_set_name,
            "feature_columns": list(self.feature_columns),
            "class_ids": list(self.class_ids),
            "n_samples": self.n_samples,
            "total_tree_nodes": self.total_tree_nodes,
            "estimated_flash_kb": round(self.estimated_flash_kb, 3),
            "feature_importances": {
                k: round(v, 6) for k, v in self.feature_importances.items()
            },
            "trained_at_utc": self.trained_at_utc,
        }


def train_batch_model(
    df: pd.DataFrame,
    batch_mode: BatchMode,
    *,
    feature_set_name: str = DEFAULT_FEATURE_SET,
    model_key: str = DEFAULT_MODEL_KEY,
    random_state: int = 42,
) -> TrainedBatchModel:
    """Filter dataset by batch_mode and train an FP32-aligned tree or ensemble."""
    spec = get_model_spec(model_key)
    feature_cols = get_feature_columns(feature_set_name)

    sub = df[df["batch_mode"] == batch_mode.value].reset_index(drop=True)
    if sub.empty:
        raise ValueError(f"No samples found for batch_mode={batch_mode.value!r}")

    expected_classes = grade_ids_for_batch(batch_mode)
    observed_classes = tuple(sorted(int(c) for c in sub["grade_id"].unique()))
    if observed_classes != expected_classes:
        raise ValueError(
            f"Expected classes {expected_classes} for {batch_mode.value!r}, "
            f"found {observed_classes}"
        )

    x_arr = sub[list(feature_cols)].to_numpy(dtype=np.float32)
    y_arr = sub["grade_id"].to_numpy(dtype=np.int64)

    estimator = build_estimator(spec, random_state=random_state)
    estimator.fit(x_arr, y_arr)

    class_ids = tuple(int(c) for c in estimator.classes_)
    total_nodes = count_estimator_nodes(estimator)
    flash_kb = float(estimate_plc_rom_bytes(estimator)) / 1024.0

    raw_importances = np.asarray(estimator.feature_importances_, dtype=np.float64)
    importance_pairs = sorted(
        zip(feature_cols, (float(v) for v in raw_importances), strict=True),
        key=lambda item: item[1],
        reverse=True,
    )

    return TrainedBatchModel(
        batch_mode=batch_mode,
        model_spec=spec,
        feature_set_name=feature_set_name,
        feature_columns=feature_cols,
        class_ids=class_ids,
        estimator=estimator,
        n_samples=len(sub),
        total_tree_nodes=total_nodes,
        estimated_flash_kb=flash_kb,
        feature_importances=dict(importance_pairs),
        trained_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def save_model_bundle(
    models: Mapping[BatchMode, TrainedBatchModel],
    manifest_metrics: Mapping[str, Any],
    model_dir: Path,
) -> Path:
    """Persist trained STANDARD & CHERRY models plus models_manifest.json."""
    model_dir.mkdir(parents=True, exist_ok=True)
    model_entries: dict[str, Any] = {}

    for batch_mode in (BatchMode.STANDARD, BatchMode.CHERRY):
        if batch_mode not in models:
            raise ValueError(f"Missing trained model for batch_mode={batch_mode.value!r}")
        trained = models[batch_mode]
        artifact_name = f"model_{batch_mode.value}.joblib"
        joblib.dump(trained, model_dir / artifact_name)
        meta = trained.to_metadata_dict()
        meta["artifact_file"] = artifact_name
        model_entries[batch_mode.value] = meta

    manifest_payload = {
        "schema_version": "1.0.0",
        "models": model_entries,
        "evaluation": dict(manifest_metrics),
    }
    manifest_path = model_dir / "models_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def load_trained_model(batch_mode: BatchMode, model_dir: Path) -> TrainedBatchModel:
    """Load a persisted TrainedBatchModel artifact from disk."""
    artifact_path = model_dir / f"model_{batch_mode.value}.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Missing trained model artifact: {artifact_path}")
    loaded = joblib.load(artifact_path)
    if not isinstance(loaded, TrainedBatchModel):
        raise TypeError(f"Unexpected artifact type in {artifact_path}: {type(loaded)!r}")
    return loaded
