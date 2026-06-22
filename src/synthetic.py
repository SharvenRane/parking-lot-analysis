"""Synthetic overhead parking lot renderer.

Each sample is a single channel grayscale image of an asphalt lot with painted
stall lines. Some stalls hold a car, drawn as a brighter rounded blob with a
windshield highlight and a faint shadow, the rest stay as bare asphalt. The
renderer returns the image together with the stall geometry and a ground truth
occupancy label per stall, which is everything a supervised classifier needs.

The point of the synthetic generator is that tests can ask for a lot with a
known occupancy pattern and check that the analyzer recovers it, with no data
download and no manual labelling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .stalls import Stall, stall_grid


# pixel intensity ranges, all in [0, 1]
ASPHALT_MEAN = 0.30
LINE_VALUE = 0.85
CAR_BODY_RANGE = (0.45, 0.95)


@dataclass
class LotSample:
    """A rendered lot plus its labels."""

    image: np.ndarray            # (H, W) float32 in [0, 1]
    stalls: List[Stall]
    occupancy: np.ndarray        # (n_stalls,) int, 1 occupied 0 empty

    @property
    def count(self) -> int:
        """Number of occupied stalls (the ground truth occupancy count)."""
        return int(self.occupancy.sum())


def _draw_car(
    img: np.ndarray,
    stall: Stall,
    rng: np.random.Generator,
    contrast: float = 1.0,
) -> None:
    """Paint a car shaped blob inside a stall, in place."""
    h, w = img.shape
    inset_x = max(1, int(round(stall.w * 0.18)))
    inset_y = max(1, int(round(stall.h * 0.12)))
    x0 = stall.x + inset_x
    x1 = stall.x1 - inset_x
    y0 = stall.y + inset_y
    y1 = stall.y1 - inset_y
    if x1 <= x0 or y1 <= y0:
        return

    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    rx = (x1 - x0) / 2.0
    ry = (y1 - y0) / 2.0

    base = rng.uniform(*CAR_BODY_RANGE)
    body = ASPHALT_MEAN + (base - ASPHALT_MEAN) * contrast

    ys = np.arange(y0, y1)
    xs = np.arange(x0, x1)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    # superellipse gives a rounded rectangle, the usual top down car footprint
    norm = (np.abs(gx - cx) / rx) ** 4 + (np.abs(gy - cy) / ry) ** 4
    mask = norm <= 1.0

    region = img[y0:y1, x0:x1]
    region[mask] = body

    # windshield: a brighter band across the upper third of the body
    wind_y0 = int(round(y0 + (y1 - y0) * 0.20))
    wind_y1 = int(round(y0 + (y1 - y0) * 0.42))
    wind = np.clip(body + 0.18 * contrast, 0.0, 1.0)
    sub = img[wind_y0:wind_y1, x0:x1]
    sub_mask = mask[(wind_y0 - y0):(wind_y1 - y0), :]
    sub[sub_mask] = wind

    img[y0:y1, x0:x1] = region


def render_lot(
    rows: int = 3,
    cols: int = 6,
    occupancy: Optional[Sequence[int]] = None,
    fill: float = 0.5,
    noise: float = 0.02,
    contrast: float = 1.0,
    seed: Optional[int] = None,
    stall_kwargs: Optional[dict] = None,
) -> LotSample:
    """Render one synthetic lot.

    occupancy, if given, is an explicit 0/1 label per stall and overrides
    ``fill``. Otherwise each stall is occupied independently with probability
    ``fill``. ``noise`` is the standard deviation of additive sensor noise and
    ``contrast`` scales how far cars sit above the asphalt, so a low contrast
    makes a deliberately harder lot.
    """
    rng = np.random.default_rng(seed)
    stalls, (h, w) = stall_grid(rows, cols, **(stall_kwargs or {}))
    n = len(stalls)

    if occupancy is not None:
        occ = np.asarray(occupancy, dtype=int)
        if occ.shape != (n,):
            raise ValueError(f"occupancy must have length {n}, got {occ.shape}")
        if not np.isin(occ, (0, 1)).all():
            raise ValueError("occupancy entries must be 0 or 1")
    else:
        occ = (rng.random(n) < fill).astype(int)

    # asphalt base with gentle large scale shading so it is not perfectly flat
    img = np.full((h, w), ASPHALT_MEAN, dtype=np.float32)
    yy = np.linspace(-1, 1, h)[:, None]
    xx = np.linspace(-1, 1, w)[None, :]
    img += (0.03 * xx + 0.02 * yy).astype(np.float32)

    # painted stall lines on the left and right edge of every stall
    for s in stalls:
        for lx in (s.x, s.x1 - 1):
            if 0 <= lx < w:
                img[s.y:s.y1, lx] = LINE_VALUE
        top = max(0, s.y - 1)
        img[top, s.x:s.x1] = LINE_VALUE

    # cars
    for s, o in zip(stalls, occ):
        if o:
            _draw_car(img, s, rng, contrast=contrast)

    if noise > 0:
        img = img + rng.normal(0.0, noise, size=img.shape).astype(np.float32)

    np.clip(img, 0.0, 1.0, out=img)
    return LotSample(image=img.astype(np.float32), stalls=stalls, occupancy=occ)


def make_dataset(
    n_lots: int,
    rows: int = 3,
    cols: int = 6,
    fill: float = 0.5,
    noise: float = 0.02,
    contrast: float = 1.0,
    seed: int = 0,
    stall_kwargs: Optional[dict] = None,
) -> List[LotSample]:
    """Render a list of independent lots for training or evaluation."""
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_lots):
        sub_seed = int(rng.integers(0, 2**31 - 1))
        samples.append(
            render_lot(
                rows=rows,
                cols=cols,
                fill=fill,
                noise=noise,
                contrast=contrast,
                seed=sub_seed,
                stall_kwargs=stall_kwargs,
            )
        )
    return samples
