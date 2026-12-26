from pathlib import Path

import numpy as np

from foveamap.data import (
    CLASS_NAMES,
    NUM_CLASSES,
    Drive,
    Frame,
    drive_stats,
    load_drive,
    make_synthetic_drive,
    save_drive,
)


def test_frame_normalises_shapes():
    frame = Frame(
        points=np.zeros((3, 3), dtype=np.float64),
        intensity=np.zeros(3),
        ring=np.zeros(3),
        labels=np.zeros(3),
        moving=np.zeros(3),
        pose=np.eye(4),
    )
    assert frame.points.dtype == np.float32
    assert frame.labels.dtype == np.int8
    assert frame.moving.dtype == bool
    assert len(frame) == 3


def test_synthetic_drive_roundtrip(tmp_path: Path):
    drive = make_synthetic_drive(n_frames=5, seed=3)
    assert len(drive) == 5
    assert all(len(f) > 100 for f in drive.frames)
    assert all(f.labels.min() >= 0 and f.labels.max() < NUM_CLASSES for f in drive.frames)
    out = tmp_path / "drive.npz"
    save_drive(out, drive)
    loaded = load_drive(out)
    assert loaded.name == drive.name
    assert loaded.hz == drive.hz
    assert len(loaded) == len(drive)
    for a, b in zip(drive.frames, loaded.frames):
        np.testing.assert_allclose(a.points, b.points)
        np.testing.assert_array_equal(a.labels, b.labels)
        np.testing.assert_array_equal(a.ring, b.ring)
        np.testing.assert_allclose(a.pose, b.pose)
    stats = drive_stats(loaded)
    assert stats["frames"] == 5
    assert set(stats["class_points"]) == set(CLASS_NAMES)
    assert stats["points"] == sum(len(f) for f in loaded)
