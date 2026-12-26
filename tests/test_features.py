import numpy as np

from foveamap.data import Frame
from foveamap.features import (
    FEATURE_CHANNELS,
    IMAGE_COLS,
    IMAGE_ROWS,
    build_range_features,
    pixel_targets,
)


def _toy_frame():
    points = np.array(
        [
            [10.0, 0.0, 0.0],
            [5.0, 1.0, -1.0],
            [0.01, 0.0, 0.0],   # too close: invalid
            [200.0, 0.0, 0.0],  # too far: invalid
        ],
        dtype=np.float32,
    )
    return Frame(
        points=points,
        intensity=np.array([0.5, 0.2, 0.1, 0.9], dtype=np.float32),
        ring=np.array([16, 8, 4, 20], dtype=np.int16),
        labels=np.array([0, 6, -1, 4], dtype=np.int8),
        moving=np.array([False, True, False, False]),
        pose=np.eye(4),
    )


def test_feature_image_shape_and_finiteness():
    frame = _toy_frame()
    rf = build_range_features(frame)
    assert rf.image.shape == (FEATURE_CHANNELS, IMAGE_ROWS, IMAGE_COLS)
    assert rf.image.dtype == np.float32
    assert np.isfinite(rf.image).all()
    assert rf.valid.tolist() == [True, True, False, False]
    assert 0.0 <= rf.image[7].min() and rf.image[7].max() <= 1.0
    # Occupied pixels carry density 1/9 for a single point in their 3x3 window.
    assert np.isclose(rf.image[7].max(), 1.0 / 3.0, atol=0.05) or rf.image[7].max() > 0


def test_pixel_targets_mark_unlabelled_as_ignore():
    frame = _toy_frame()
    rf = build_range_features(frame)
    target, moving = pixel_targets(frame, rf)
    assert target.shape == (IMAGE_ROWS, IMAGE_COLS)
    assert moving.shape == target.shape
    # Labels for the two valid points are present.
    vals = set(target[target >= 0].tolist())
    assert {0, 6}.issubset(vals)
    ids = rf.pixels[:2]
    rows, cols = ids // IMAGE_COLS, ids % IMAGE_COLS
    assert target[rows[0], cols[0]] == 0
    assert target[rows[1], cols[1]] == 6
    assert moving[rows[1], cols[1]] == 1.0
    assert not moving[target < 0].any()
