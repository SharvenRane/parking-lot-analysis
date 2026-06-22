import numpy as np
import pytest

from src.classifier import OccupancyClassifier
from src.synthetic import make_dataset, render_lot


def _train_classifier(seed=0):
    train = make_dataset(40, fill=0.5, noise=0.03, seed=seed)
    clf = OccupancyClassifier()
    clf.fit(train)
    return clf


def test_per_stall_accuracy_beats_chance():
    # Train on one set of lots, evaluate per stall accuracy on held out lots.
    # The empty/occupied prior is roughly balanced, so chance is about 0.5.
    # A working classifier must clear chance by a wide margin.
    clf = _train_classifier(seed=0)
    test = make_dataset(30, fill=0.5, noise=0.03, seed=999)

    x, y = clf.build_xy(test)
    pred = clf.predict_features(x)
    acc = float((pred == y).mean())

    # majority class share, the rate a trivial constant predictor would hit
    majority = max(y.mean(), 1.0 - y.mean())
    assert acc > 0.85
    assert acc > majority + 0.10


def test_probabilities_are_in_unit_interval():
    clf = _train_classifier(seed=1)
    test = make_dataset(5, seed=321)
    for sample in test:
        p = clf.predict_proba_lot(sample)
        assert p.shape == (len(sample.stalls),)
        assert (p >= 0.0).all() and (p <= 1.0).all()


def test_occupied_stalls_get_higher_probability_than_empty():
    clf = _train_classifier(seed=2)
    sample = render_lot(rows=3, cols=6, occupancy=[1, 0] * 9, noise=0.02, seed=77)
    p = clf.predict_proba_lot(sample)
    occ = sample.occupancy.astype(bool)
    assert p[occ].mean() > p[~occ].mean() + 0.3


def test_predict_before_fit_raises():
    clf = OccupancyClassifier()
    sample = render_lot(seed=0)
    with pytest.raises(RuntimeError):
        clf.predict_lot(sample)


def test_fit_requires_both_classes():
    clf = OccupancyClassifier()
    all_empty = make_dataset(2, fill=0.0, seed=0)
    with pytest.raises(ValueError):
        clf.fit(all_empty)
