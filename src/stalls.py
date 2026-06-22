"""Stall geometry for a marked parking lot.

A stall is an axis aligned rectangle on the overhead image, given by the
pixel coordinates of its top left corner plus a width and height. Real lots
have painted stall markings, so in this project the stall layout is known
ahead of time and the task is to decide which marked stalls hold a car.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple


@dataclass(frozen=True)
class Stall:
    """One marked parking stall as a rectangle in image pixels."""

    index: int
    x: int
    y: int
    w: int
    h: int

    @property
    def x1(self) -> int:
        return self.x + self.w

    @property
    def y1(self) -> int:
        return self.y + self.h

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    def clip(self, width: int, height: int) -> "Stall":
        """Return a copy clamped to lie inside an image of the given size."""
        x = max(0, min(self.x, width - 1))
        y = max(0, min(self.y, height - 1))
        w = max(1, min(self.w, width - x))
        h = max(1, min(self.h, height - y))
        return Stall(self.index, x, y, w, h)


def stall_grid(
    rows: int,
    cols: int,
    stall_w: int = 24,
    stall_h: int = 40,
    margin: int = 8,
    gap_x: int = 6,
    gap_y: int = 20,
) -> Tuple[List[Stall], Tuple[int, int]]:
    """Build a regular grid of stalls and report the image size it needs.

    Stalls are laid out in ``rows`` bands of ``cols`` stalls each. Between the
    bands there is a wider driving lane (``gap_y``) and between neighbouring
    stalls in a band there is a thin painted line (``gap_x``). The returned
    image size has just enough room for every stall plus the outer margin.
    """
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be positive")

    stalls: List[Stall] = []
    idx = 0
    for r in range(rows):
        for c in range(cols):
            x = margin + c * (stall_w + gap_x)
            y = margin + r * (stall_h + gap_y)
            stalls.append(Stall(idx, x, y, stall_w, stall_h))
            idx += 1

    width = margin * 2 + cols * stall_w + (cols - 1) * gap_x
    height = margin * 2 + rows * stall_h + (rows - 1) * gap_y
    return stalls, (height, width)
