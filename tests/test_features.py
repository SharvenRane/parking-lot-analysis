import numpy as np

from src.features import N_FEATURES, stall_features, lot_feature_matrix, crop_stall
from src.synthetic import render_lot


def test_feature_vector_length():
    sample = render_lot(rows=1, cols=3, occupancy=[1, 0, 1], seed=1)
    f = stall_features(sample.image, sample.stalls[0])
    assert f.shape == (N_FEATURES,)
    assert np.isfinite(f).all()


def test_feature_matrix_shape():
    sample = render_lot(rows=2, cols=4, seed=2)
    m = lot_feature_matrix(sample.image, sample.stalls)
    assert m.shape == (8, N_FEATURES)


def test_above_asphalt_feature_separates_classes():
    # Feature index 2 is mean-minus-asphalt. On a clean lot it should be larger
    # for occupied stalls than for empty ones.
    occ = [1, 0, 1, 0]
    sample = render_lot(rows=1, cols=4, occupancy=occ, noise=0.0, seed=5)
    m = lot_feature_matrix(sample.image, sample.stalls)
    occ_vals = m[[0, 2], 2]
    empty_vals = m[[1, 3], 2]
    assert occ_vals.min() > empty_vals.max()


def test_crop_trims_painted_border():
    sample = render_lot(rows=1, cols=2, occupancy=[0, 0], noise=0.0, seed=4)
    s = sample.stalls[0]
    crop = crop_stall(sample.image, s)
    assert crop.shape[0] < s.h and crop.shape[1] < s.w
