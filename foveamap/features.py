"""Range-image feature construction used by the segmentation network."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Frame

IMAGE_ROWS = 32
IMAGE_COLS = 1024
FEATURE_CHANNELS = 8
MAX_RANGE = 120.0


@dataclass
class RangeFeatures:
    image: np.ndarray          # (8, rows, cols) float32
    pixels: np.ndarray         # (N,) flat pixel index for every point
    valid: np.ndarray          # (N,) point passed the range check
    rows: int
    cols: int

    @property
    def shape(self):
        return self.image.shape


def _box_sum(array: np.ndarray) -> np.ndarray:
    """3x3 sliding-window sum with zero padding (NumPy only)."""
    padded = np.pad(array, ((1, 1), (1, 1)), mode="constant")
    out = np.zeros_like(array, dtype=np.float32)
    h, w = array.shape
    for dy in range(3):
        for dx in range(3):
            out += padded[dy : dy + h, dx : dx + w]
    return out


def pixel_indices(points: np.ndarray, ring: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Map points to flat row-major pixel ids from azimuth and ring."""
    az = np.arctan2(points[:, 1], points[:, 0])
    col = np.floor((az + np.pi) / (2.0 * np.pi) * cols).astype(np.int64)
    col = np.clip(col, 0, cols - 1)
    row = np.clip(np.asarray(ring, dtype=np.int64), 0, rows - 1)
    return row * cols + col


def build_range_features(
    frame: Frame,
    rows: int = IMAGE_ROWS,
    cols: int = IMAGE_COLS,
) -> RangeFeatures:
    """Build the 8-channel range image and per-point pixel ids."""
    pts = frame.points
    n = len(pts)
    r = np.linalg.norm(pts, axis=1)
    valid = (r > 0.1) & (r < MAX_RANGE)
    pixels = pixel_indices(pts, frame.ring, rows, cols)

    # Write farther points first so the nearest return wins each pixel.
    pts_valid = np.nonzero(valid)[0]
    order = pts_valid[np.argsort(-r[pts_valid], kind="stable")]
    flat_pix = pixels[order]

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    channels = np.zeros((n, FEATURE_CHANNELS), dtype=np.float32)
    channels[:, 0] = np.clip(r / 100.0, 0.0, 1.0)
    channels[:, 1] = np.clip(x / 100.0, -1.0, 1.0)
    channels[:, 2] = np.clip(y / 100.0, -1.0, 1.0)
    channels[:, 3] = np.clip(z / 10.0, -2.0, 1.0)
    channels[:, 4] = np.clip(frame.intensity, 0.0, 1.0)
    channels[:, 5] = 1.0

    img = np.zeros((FEATURE_CHANNELS, rows, cols), dtype=np.float32)
    flat = img.reshape(FEATURE_CHANNELS, -1)
    for c in range(FEATURE_CHANNELS):
        flat[c, flat_pix] = channels[order, c]

    occupied = flat[5].reshape(rows, cols)
    z_metric = flat[3].reshape(rows, cols) * 10.0
    neighborhood = np.maximum(_box_sum(occupied), 1.0)
    local_mean_z = _box_sum(z_metric * occupied) / neighborhood
    residual = (z_metric - local_mean_z) * occupied / 2.0
    density = _box_sum(occupied) / 9.0
    img[6] = np.clip(residual, -1.0, 1.0)
    img[7] = np.clip(density, 0.0, 1.0)
    return RangeFeatures(image=img, pixels=pixels.astype(np.int32), valid=valid, rows=rows, cols=cols)


def pixel_targets(
    frame: Frame,
    features: RangeFeatures,
) -> tuple[np.ndarray, np.ndarray]:
    """Create pixel-aligned class and moving targets (-1 = ignore)."""
    rows, cols = features.rows, features.cols
    target = np.full(rows * cols, -1, dtype=np.int8)
    moving = np.zeros(rows * cols, dtype=np.float32)
    valid = features.valid
    idx = np.nonzero(valid)[0]
    r = np.linalg.norm(frame.points[idx], axis=1)
    # Same far-to-near ordering as the feature image.
    order = idx[np.argsort(-r, kind="stable")]
    flat_pix = features.pixels[order]
    target[flat_pix] = frame.labels[order]
    moving[flat_pix] = frame.moving[order].astype(np.float32)
    target = target.reshape(rows, cols)
    moving = moving.reshape(rows, cols)
    # Unlabelled nearest returns mask the whole pixel.
    moving[target < 0] = 0.0
    return target, moving
