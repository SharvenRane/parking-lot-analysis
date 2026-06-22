import numpy as np

from src.analyze import analyze_lot
from src.classifier import OccupancyClassifier
from src.synthetic import make_dataset, render_lot


def _trained():
    clf = OccupancyClassifier()
    clf.fit(make_dataset(40, fill=0.5, noise=0.03, seed=0))
    return clf


def test_count_matches_ground_truth_on_clear_lot():
    # On a clean, low noise lot the predicted occupancy count must equal the
    # ground truth count exactly, and each stall label must be right.
    clf = _trained()
    occ = [1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1]
    sample = render_lot(rows=2, cols=6, occupancy=occ, noise=0.0, seed=11)

    result = analyze_lot(clf, sample)
    assert result.count == sample.count
    assert result.predicted.tolist() == sample.occupancy.tolist()


def test_result_bookkeeping():
    clf = _trained()
    sample = render_lot(rows=2, cols=6, occupancy=[1, 0] * 6, noise=0.0, seed=12)
    result = analyze_lot(clf, sample)
    assert result.total == 12
    assert result.count + result.free == result.total
    assert result.occupied_indices() == [0, 2, 4, 6, 8, 10]


def test_full_lot_and_empty_lot_counts():
    clf = _trained()
    full = render_lot(rows=2, cols=4, occupancy=[1] * 8, noise=0.0, seed=13)
    empty = render_lot(rows=2, cols=4, occupancy=[0] * 8, noise=0.0, seed=14)
    assert analyze_lot(clf, full).count == 8
    assert analyze_lot(clf, empty).count == 0
