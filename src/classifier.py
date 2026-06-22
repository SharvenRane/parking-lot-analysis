"""Occupancy classifier.

A thin wrapper around scikit-learn logistic regression that consumes the per
stall feature vectors from :mod:`features` and predicts occupied vs empty. It
standardizes features first because the raw features live on different scales
(an intensity fraction versus a gradient magnitude). The wrapper exposes the
small surface the rest of the pipeline needs: fit on lots, predict per stall,
and predict per stall probabilities.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .features import N_FEATURES, lot_feature_matrix
from .synthetic import LotSample


class OccupancyClassifier:
    """Standardize features then classify each stall as occupied or empty."""

    def __init__(self, asphalt_level: float = 0.30, C: float = 1.0, seed: int = 0):
        self.asphalt_level = asphalt_level
        self.scaler = StandardScaler()
        self.model = LogisticRegression(C=C, max_iter=1000, random_state=seed)
        self._fitted = False

    # ---- data assembly -------------------------------------------------
    def _features_for(self, sample: LotSample) -> np.ndarray:
        return lot_feature_matrix(sample.image, sample.stalls, self.asphalt_level)

    def build_xy(self, samples: Sequence[LotSample]):
        """Turn a list of labelled lots into a feature matrix and label vector."""
        feats: List[np.ndarray] = []
        labels: List[np.ndarray] = []
        for s in samples:
            feats.append(self._features_for(s))
            labels.append(np.asarray(s.occupancy, dtype=int))
        if not feats:
            return np.zeros((0, N_FEATURES)), np.zeros((0,), dtype=int)
        return np.vstack(feats), np.concatenate(labels)

    # ---- training ------------------------------------------------------
    def fit(self, samples: Sequence[LotSample]) -> "OccupancyClassifier":
        x, y = self.build_xy(samples)
        if x.shape[0] == 0:
            raise ValueError("no training stalls provided")
        if len(np.unique(y)) < 2:
            raise ValueError("training data must contain both occupied and empty stalls")
        xs = self.scaler.fit_transform(x)
        self.model.fit(xs, y)
        self._fitted = True
        return self

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("classifier is not fitted yet, call fit() first")

    # ---- inference -----------------------------------------------------
    def predict_features(self, x: np.ndarray) -> np.ndarray:
        self._check_fitted()
        xs = self.scaler.transform(x)
        return self.model.predict(xs).astype(int)

    def predict_proba_features(self, x: np.ndarray) -> np.ndarray:
        self._check_fitted()
        xs = self.scaler.transform(x)
        return self.model.predict_proba(xs)[:, 1]

    def predict_lot(self, sample: LotSample) -> np.ndarray:
        """Per stall occupancy prediction for one lot, shape (n_stalls,)."""
        return self.predict_features(self._features_for(sample))

    def predict_proba_lot(self, sample: LotSample) -> np.ndarray:
        """Per stall occupied probability for one lot, shape (n_stalls,)."""
        return self.predict_proba_features(self._features_for(sample))
