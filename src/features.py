"""Per stall feature extraction.

Given the lot image and a stall rectangle we crop the stall and turn it into a
small fixed length feature vector. An empty stall is mostly flat asphalt, while
an occupied stall has a brighter blob with internal structure (the windshield
edge and the car body boundary). The features below capture exactly that:
overall brightness relative to the asphalt, how much of the stall is bright,
and how much edge energy and intensity spread there is inside the crop.

These are deliberately classical features so the model trains in milliseconds
on CPU and the whole pipeline runs offline. The architecture is the same one a
deep model would use: crop per stall, featurize, classify.
"""

from __future__ import annotations

import numpy as np

from .stalls import Stall


N_FEATURES = 8


def crop_stall(image: np.ndarray, stall: Stall) -> np.ndarray:
    """Return the pixels of one stall, with the painted border trimmed off.

    The outer one pixel ring of a stall is the painted line, which is bright in
    both occupied and empty stalls, so trimming it keeps the features focused on
    the stall interior.
    """
    h, w = image.shape
    s = stall.clip(w, h)
    x0, y0, x1, y1 = s.x, s.y, s.x1, s.y1
    if x1 - x0 > 4:
        x0 += 2
        x1 -= 2
    if y1 - y0 > 4:
        y0 += 2
        y1 -= 2
    return image[y0:y1, x0:x1]


def _gradient_energy(crop: np.ndarray) -> float:
    if crop.shape[0] < 2 or crop.shape[1] < 2:
        return 0.0
    gy = np.diff(crop, axis=0)
    gx = np.diff(crop, axis=1)
    return float(np.sqrt(gy[:, :-1] ** 2 + gx[:-1, :] ** 2).mean())


def stall_features(
    image: np.ndarray,
    stall: Stall,
    asphalt_level: float = 0.30,
) -> np.ndarray:
    """Compute a fixed length feature vector for one stall.

    asphalt_level is the expected bare asphalt intensity and is used as a
    reference point so the features describe how far the stall departs from
    empty asphalt rather than its absolute brightness.
    """
    crop = crop_stall(image, stall).astype(np.float64)
    if crop.size == 0:
        return np.zeros(N_FEATURES, dtype=np.float64)

    flat = crop.ravel()
    mean = float(flat.mean())
    std = float(flat.std())
    p90 = float(np.percentile(flat, 90))
    p10 = float(np.percentile(flat, 10))

    bright_frac = float((flat > (asphalt_level + 0.12)).mean())
    above_asphalt = float(mean - asphalt_level)
    grad = _gradient_energy(crop)
    spread = float(p90 - p10)

    feats = np.array(
        [
            mean,
            std,
            above_asphalt,
            bright_frac,
            grad,
            spread,
            p90,
            p10,
        ],
        dtype=np.float64,
    )
    return feats


def lot_feature_matrix(image: np.ndarray, stalls, asphalt_level: float = 0.30) -> np.ndarray:
    """Stack per stall features for every stall in a lot into an (n, N_FEATURES) array."""
    rows = [stall_features(image, s, asphalt_level=asphalt_level) for s in stalls]
    if not rows:
        return np.zeros((0, N_FEATURES), dtype=np.float64)
    return np.vstack(rows)
