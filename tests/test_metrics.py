import numpy as np

from foveamap.grid import FoveatedGrid
from foveamap.metrics import (
    binary_iou,
    confusion_matrix,
    grid_accuracy,
    iou_per_class,
)


def test_confusion_and_iou():
    true = np.array([0, 0, 1, 1, 2, -1])
    pred = np.array([0, 1, 1, 1, 2, 2])
    cm = confusion_matrix(true, pred, n_classes=3)
    assert cm.sum() == 5
    ious = iou_per_class(cm)
    # class 0: TP=1, union=2 -> 0.5
    assert np.isclose(ious[0], 0.5)
    # class 1: TP=2, union=3 -> 2/3
    assert np.isclose(ious[1], 2 / 3)
    assert np.isclose(ious[2], 1.0)


def test_binary_iou():
    true = np.array([True, True, False, False])
    pred = np.array([True, False, True, False])
    assert np.isclose(binary_iou(true, pred), 1 / 3)
    assert binary_iou(np.zeros(3, bool), np.zeros(3, bool)) == 0.0


def test_grid_accuracy_identical_and_mismatch():
    pts = np.array([[1.0, 1.0, 0.1], [1.5, 1.5, 0.1]], dtype=np.float32)
    cls = np.array([0, 1], np.int64)
    g = FoveatedGrid.from_points(pts, cls)
    same = grid_accuracy(g, g, "inner")
    assert same["accuracy"] == 1.0
    assert same["drivable_iou"] == 1.0
    other = FoveatedGrid.from_points(pts, np.array([0, 4], np.int64))
    mixed = grid_accuracy(g, other, "inner")
    assert 0.0 <= mixed["accuracy"] <= 1.0
    assert 0.0 <= mixed["drivable_iou"] <= 1.0
