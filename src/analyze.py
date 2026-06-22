"""Top level lot analysis.

This ties the pieces together: given a trained classifier and a rendered lot it
returns a structured result with the per stall labels, the per stall
probabilities, and the total occupancy count, which is the number a parking app
actually shows ("17 of 24 spaces taken").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .classifier import OccupancyClassifier
from .stalls import Stall
from .synthetic import LotSample


@dataclass
class OccupancyResult:
    """Outcome of analyzing one lot."""

    stalls: List[Stall]
    predicted: np.ndarray        # (n,) int 0/1
    probabilities: np.ndarray    # (n,) float in [0, 1]

    @property
    def count(self) -> int:
        """Predicted number of occupied stalls."""
        return int(self.predicted.sum())

    @property
    def total(self) -> int:
        return len(self.stalls)

    @property
    def free(self) -> int:
        return self.total - self.count

    def occupied_indices(self) -> List[int]:
        return [int(i) for i in np.nonzero(self.predicted)[0]]


def analyze_lot(classifier: OccupancyClassifier, sample: LotSample) -> OccupancyResult:
    """Run a trained classifier over every stall in a lot."""
    proba = classifier.predict_proba_lot(sample)
    pred = (proba >= 0.5).astype(int)
    return OccupancyResult(
        stalls=list(sample.stalls),
        predicted=pred,
        probabilities=proba,
    )
