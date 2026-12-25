"""Classifiers compared in the study."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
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


class OrdinalRegression(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Proportional-odds logistic regression with a fixed ridge penalty on the weights.

    One linear score is shared by all grades, and ordered cut points divide it.
    """

    def __init__(self, penalty: float = 1.0) -> None:
        self.penalty = penalty

    def _loss(self, p: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        """Return the penalised negative log-likelihood and its gradient."""
        n, d = x.shape
        weights, steps = p[:d], np.exp(p[d + 1 :])
        cuts = p[d] + np.concatenate([[0.0], np.cumsum(steps)])
        last = len(cuts)
        score = x @ weights
        upper = np.where(y < last, expit(cuts[np.minimum(y, last - 1)] - score), 1.0)
        lower = np.where(y > 0, expit(cuts[np.maximum(y - 1, 0)] - score), 0.0)
        probability = np.maximum(upper - lower, 1e-12)
        d_upper, d_lower = upper * (1 - upper) / probability, lower * (1 - lower) / probability
        loss = -np.log(probability).sum() + 0.5 * self.penalty * weights @ weights
        by_cut = np.zeros(last)
        for cut in range(last):
            by_cut[cut] = d_lower[y == cut + 1].sum() - d_upper[y == cut].sum()
        gradient = np.concatenate(
            [
                x.T @ (d_upper - d_lower) + self.penalty * weights,
                [by_cut.sum()],
                steps * np.array([by_cut[i:].sum() for i in range(1, last)]),
            ]
        )
        return float(loss), gradient

    def fit(self, x: Any, y: Any) -> OrdinalRegression:
        """Estimate the weights and the cut points by penalised maximum likelihood."""
        values = np.asarray(x, dtype=float)
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        d, cuts = values.shape[1], len(self.classes_) - 1
        start = np.concatenate([np.zeros(d), [-1.0], np.zeros(cuts - 1)])
        found = minimize(self._loss, start, args=(values, codes), jac=True, method="L-BFGS-B",
                         options={"maxiter": 2000})
        self.weights_ = found.x[:d]
        self.cuts_ = found.x[d] + np.concatenate([[0.0], np.cumsum(np.exp(found.x[d + 1 :]))])
        return self

    def predict(self, x: Any) -> Any:
        """Return the most probable grade."""
        score = np.asarray(x, dtype=float) @ self.weights_
        below = expit(self.cuts_[None, :] - score[:, None])
        edges = np.hstack([np.zeros((len(score), 1)), below, np.ones((len(score), 1))])
        return self.classes_[np.diff(edges, axis=1).argmax(axis=1)]


@dataclass(frozen=True)
class Model:
    """A named classifier with the features it uses."""

    key: str
    label: str
    features: tuple[str, ...]
    build: Callable[[], Any]


def _forest() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, random_state=0)


def _lda() -> Any:
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return make_pipeline(StandardScaler(), lda)


def _ordinal() -> Any:
    return make_pipeline(StandardScaler(), OrdinalRegression())


def _network() -> Any:
    network = MLPClassifier((16,), solver="lbfgs", alpha=1.0, max_iter=5000, random_state=0)
    return make_pipeline(StandardScaler(), network)


MODELS: tuple[Model, ...] = (
    Model("rule", "Redness index, 4 thresholds", ("redness",), ThresholdRule),
    Model("ordinal_index", "Ordinal regression, redness index", ("redness",), _ordinal),
    Model("ordinal_ratios", "Ordinal regression, 12 band-ratio features", RATIO_FEATURES, _ordinal),
    Model("lda_ratios", "LDA, 12 band-ratio features", RATIO_FEATURES, _lda),
    Model("rf_ratios", "Random forest, 12 band-ratio features", RATIO_FEATURES, _forest),
    Model("network", "Neural network, 12 band-ratio features", RATIO_FEATURES, _network),
    Model("rf_intensity", "Random forest, 6 raw intensities", INTENSITY_FEATURES, _forest),
    Model("rf_geometry", "Control: random forest, size only", GEOMETRY_FEATURES, _forest),
    Model(
        "majority",
        "Control: most frequent grade",
        ("redness",),
        lambda: DummyClassifier(strategy="most_frequent"),
    ),
)
CONTROLS = ("rf_geometry", "majority")
MODEL_BY_KEY = {model.key: model for model in MODELS}
