"""Classifiers compared in the study."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tomato_grading.data import BANDS

RATIOS = ("red_share", "green_share", "red_green", "ir1_red", "ir1_ir2", "ir3_ir2")
RATIO_FEATURES = tuple(f"{name}_{stat}" for name in RATIOS for stat in ("mean", "sd"))
INTENSITY_FEATURES = tuple(f"{band}_mean" for band in BANDS)
GEOMETRY_FEATURES = ("n_readings", "n_lanes", "max_transit_length")


class ThresholdRule(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Ordinal rule on one feature: cut points halfway between consecutive grade means."""

    def fit(self, x: Any, y: Any) -> ThresholdRule:
        """Estimate the grade means and the cut points between them."""
        values = np.asarray(x, dtype=float).reshape(len(y), -1)
        if values.shape[1] != 1:
            raise ValueError("ThresholdRule needs exactly one feature")
        labels = np.asarray(y)
        self.classes_ = np.unique(labels)
        self.means_ = np.array([values[labels == c, 0].mean() for c in self.classes_])
        if np.any(np.diff(self.means_) <= 0):
            raise ValueError("grade means must increase with the grade")
        self.thresholds_ = (self.means_[1:] + self.means_[:-1]) / 2.0
        return self

    def predict(self, x: Any) -> Any:
        """Return the grade whose interval contains each value."""
        values = np.asarray(x, dtype=float).reshape(len(x), -1)[:, 0]
        return self.classes_[np.searchsorted(self.thresholds_, values, side="right")]


@dataclass(frozen=True)
class Model:
    """A named classifier with the features it uses."""

    key: str
    label: str
    features: tuple[str, ...]
    build: Callable[[], Any]


def _forest() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)


def _lda() -> Any:
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return make_pipeline(StandardScaler(), lda)


MODELS: tuple[Model, ...] = (
    Model("rule", "Redness index, 4 thresholds", ("redness",), ThresholdRule),
    Model("lda_ratios", "LDA, 12 band-ratio features", RATIO_FEATURES, _lda),
    Model("rf_ratios", "Random forest, 12 band-ratio features", RATIO_FEATURES, _forest),
    Model("rf_intensity", "Random forest, 6 raw intensities", INTENSITY_FEATURES, _forest),
    Model("rf_geometry", "Control: random forest, size only", GEOMETRY_FEATURES, _forest),
    Model(
        "majority",
        "Control: most frequent grade",
        ("redness",),
        lambda: DummyClassifier(strategy="most_frequent"),
    ),
)
MODEL_BY_KEY = {model.key: model for model in MODELS}
