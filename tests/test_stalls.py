import numpy as np
import pytest

from src.stalls import Stall, stall_grid


def test_grid_has_expected_number_of_stalls():
    stalls, size = stall_grid(3, 6)
    assert len(stalls) == 18
    assert [s.index for s in stalls] == list(range(18))


def test_grid_image_size_contains_all_stalls():
    stalls, (h, w) = stall_grid(4, 5)
    for s in stalls:
        assert s.x >= 0 and s.y >= 0
        assert s.x1 <= w
        assert s.y1 <= h


def test_stalls_do_not_overlap():
    stalls, _ = stall_grid(3, 4)
    for i, a in enumerate(stalls):
        for b in stalls[i + 1 :]:
            separated = (
                a.x1 <= b.x or b.x1 <= a.x or a.y1 <= b.y or b.y1 <= a.y
            )
            assert separated, f"stalls {a.index} and {b.index} overlap"


def test_stall_center_and_clip():
    s = Stall(0, 10, 20, 4, 6)
    assert s.center == (12.0, 23.0)
    clipped = Stall(0, 100, 100, 50, 50).clip(40, 30)
    assert clipped.x1 <= 40 and clipped.y1 <= 30
    assert clipped.w >= 1 and clipped.h >= 1


def test_grid_rejects_bad_shape():
    with pytest.raises(ValueError):
        stall_grid(0, 3)
