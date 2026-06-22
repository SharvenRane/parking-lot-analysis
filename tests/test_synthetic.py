import numpy as np
import pytest

from src.features import crop_stall
from src.synthetic import render_lot, make_dataset


def test_render_shapes_and_labels():
    sample = render_lot(rows=3, cols=6, fill=0.5, seed=1)
    assert sample.image.ndim == 2
    assert sample.image.dtype == np.float32
    assert sample.occupancy.shape == (18,)
    assert sample.image.min() >= 0.0 and sample.image.max() <= 1.0


def test_explicit_occupancy_is_respected():
    occ = [0, 1] * 9
    sample = render_lot(rows=3, cols=6, occupancy=occ, seed=2)
    assert sample.occupancy.tolist() == occ
    assert sample.count == 9


def test_occupied_stalls_are_brighter_than_empty():
    # A clean lot with no noise: occupied stall interiors must be brighter
    # on average than empty ones. This is the signal the classifier learns.
    occ = [1, 0, 1, 0, 1, 0]
    sample = render_lot(rows=1, cols=6, occupancy=occ, noise=0.0, seed=3)
    means = [float(crop_stall(sample.image, s).mean()) for s in sample.stalls]
    occupied_mean = np.mean([means[i] for i in range(6) if occ[i] == 1])
    empty_mean = np.mean([means[i] for i in range(6) if occ[i] == 0])
    assert occupied_mean > empty_mean + 0.05


def test_wrong_length_occupancy_raises():
    with pytest.raises(ValueError):
        render_lot(rows=2, cols=2, occupancy=[1, 0, 1])


def test_make_dataset_is_deterministic_under_seed():
    a = make_dataset(3, seed=7)
    b = make_dataset(3, seed=7)
    for sa, sb in zip(a, b):
        assert np.array_equal(sa.image, sb.image)
        assert np.array_equal(sa.occupancy, sb.occupancy)
