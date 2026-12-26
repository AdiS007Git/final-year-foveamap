"""Drive data structures, compact NPZ storage and synthetic data generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

NUM_CLASSES = 8
CLASS_NAMES = [
    "Drivable surface",
    "Sidewalk / flat",
    "Terrain",
    "Vegetation",
    "Manmade / static",
    "Barrier / cone",
    "Vehicle",
    "Person",
]
# High-contrast palette used by the dashboard and evaluation plots.
CLASS_COLORS = [
    "#4C78A8",
    "#9ECAE9",
    "#A0784A",
    "#59A14F",
    "#9B8AA6",
    "#F28E2B",
    "#E15759",
    "#F2CF5B",
]
CLASS_RGB = np.array(
    [[int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16)] for c in CLASS_COLORS],
    dtype=np.uint8,
)


@dataclass
class Frame:
    """One LiDAR sweep stored in the vehicle frame."""

    points: np.ndarray
    intensity: np.ndarray
    ring: np.ndarray
    labels: np.ndarray
    moving: np.ndarray
    pose: np.ndarray
    timestamp: float = 0.0

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float32).reshape(-1, 3)
        n = len(self.points)
        self.intensity = np.asarray(self.intensity, dtype=np.float32).reshape(n)
        self.ring = np.asarray(self.ring, dtype=np.int16).reshape(n)
        self.labels = np.asarray(self.labels, dtype=np.int8).reshape(n)
        self.moving = np.asarray(self.moving, dtype=bool).reshape(n)
        self.pose = np.asarray(self.pose, dtype=np.float64).reshape(4, 4)
        self.timestamp = float(self.timestamp)
        if not np.all(np.isfinite(self.points)):
            raise ValueError("point coordinates must be finite")

    def __len__(self) -> int:
        return len(self.points)

    def copy(self) -> "Frame":
        return Frame(
            points=self.points.copy(),
            intensity=self.intensity.copy(),
            ring=self.ring.copy(),
            labels=self.labels.copy(),
            moving=self.moving.copy(),
            pose=self.pose.copy(),
            timestamp=self.timestamp,
        )


@dataclass
class Drive:
    """A sequence of frames from one driving scene."""

    frames: list[Frame]
    name: str = "drive"
    hz: float = 2.0

    def __len__(self) -> int:
        return len(self.frames)

    def __iter__(self):
        return iter(self.frames)


def save_drive(path: str | Path, drive: Drive) -> None:
    """Write a drive to a single compressed NPZ file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not drive.frames:
        raise ValueError("cannot save an empty drive")
    lengths = [len(f) for f in drive.frames]
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    np.savez_compressed(
        path,
        points=np.concatenate([f.points for f in drive.frames], axis=0),
        intensity=np.concatenate([f.intensity for f in drive.frames]),
        ring=np.concatenate([f.ring for f in drive.frames]),
        labels=np.concatenate([f.labels for f in drive.frames]),
        moving=np.concatenate([f.moving for f in drive.frames]),
        poses=np.stack([f.pose for f in drive.frames]),
        timestamps=np.array([f.timestamp for f in drive.frames], dtype=np.float64),
        offsets=offsets,
        hz=np.array(drive.hz, dtype=np.float32),
        name=np.array(drive.name),
    )


def load_drive(path: str | Path) -> Drive:
    """Load a drive from an NPZ file created by :func:`save_drive`."""
    with np.load(path, allow_pickle=False) as z:
        points = z["points"]
        intensity = z["intensity"]
        ring = z["ring"]
        labels = z["labels"]
        moving = z["moving"]
        poses = z["poses"]
        stamps = z["timestamps"]
        offsets = z["offsets"]
        hz = float(z["hz"])
        name = str(z["name"]) if "name" in z.files else Path(path).stem
    frames = []
    for i in range(len(offsets) - 1):
        a, b = int(offsets[i]), int(offsets[i + 1])
        frames.append(
            Frame(
                points=points[a:b],
                intensity=intensity[a:b],
                ring=ring[a:b],
                labels=labels[a:b],
                moving=moving[a:b],
                pose=poses[i],
                timestamp=float(stamps[i]),
            )
        )
    return Drive(frames=frames, name=name, hz=hz)


def drive_stats(drive: Drive) -> dict:
    """Small summary used by reports and dashboards."""
    n_points = sum(len(f) for f in drive.frames)
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    moving = 0
    for f in drive.frames:
        valid = f.labels >= 0
        moving += int(f.moving[valid].sum())
        for c in range(NUM_CLASSES):
            counts[c] += int((f.labels == c).sum())
    return {
        "name": drive.name,
        "frames": len(drive),
        "points": n_points,
        "moving_points": moving,
        "class_points": {CLASS_NAMES[i]: int(counts[i]) for i in range(NUM_CLASSES)},
        "hz": drive.hz,
    }


def make_synthetic_drive(
    n_frames: int = 36,
    seed: int = 7,
    hz: float = 2.0,
) -> Drive:
    """Generate a small synthetic driving scene for demos and tests.

    The scene contains a straight road, raised sidewalks, terrain, roadside
    buildings, moving vehicles and a pedestrian. Ground returns are produced
    by intersecting LiDAR rays with the ground plane; box obstacles contribute
    surface points.
    """
    rng = np.random.default_rng(seed)
    n_rows, n_cols = 32, 360
    elevations = np.deg2rad(np.linspace(-17.0, 10.0, n_rows))
    azimuths = np.linspace(-np.pi, np.pi, n_cols, endpoint=False)
    el_grid, az_grid = np.meshgrid(elevations, azimuths, indexing="ij")
    sensor_h = 1.7
    frames: list[Frame] = []

    def box_points(center, size, label, moving, count=260):
        cx, cy, cz = center
        sx, sy, sz = size
        pts = np.empty((count, 3), dtype=np.float32)
        for j in range(count):
            face = j % 6
            p = rng.uniform(-0.5, 0.5, 3)
            if face == 0:
                p[0] = 0.5
            elif face == 1:
                p[0] = -0.5
            elif face == 2:
                p[1] = 0.5
            elif face == 3:
                p[1] = -0.5
            elif face == 4:
                p[2] = 0.5
            else:
                p[2] = -0.5
            pts[j] = (cx + p[0] * sx, cy + p[1] * sy, max(0.02, cz + p[2] * sz))
        return pts, np.full(count, label, dtype=np.int8), np.full(count, moving, dtype=bool)

    for i in range(n_frames):
        t = i / hz
        # Ground returns: downward rays hit z=0.
        sin_el = np.sin(el_grid)
        hit = sin_el < -0.025
        r = np.full_like(el_grid, np.nan, dtype=np.float64)
        r[hit] = sensor_h / -sin_el[hit]
        max_range = 70.0
        hit &= r < max_range
        r = np.clip(r, 0.5, max_range)
        x = r * np.cos(el_grid) * np.cos(az_grid)
        y = r * np.cos(el_grid) * np.sin(az_grid)
        z = np.zeros_like(x)
        # Only keep a subsample of the dense ray grid.
        sel = rng.random(x.shape) < 0.34
        sel &= hit
        gx, gy = x[sel], y[sel]
        gz = np.abs(rng.normal(0.0, 0.025, gx.shape))
        abs_y = np.abs(gy)
        labels = np.where(abs_y <= 5.0, 0, np.where(abs_y <= 7.6, 1, 2)).astype(np.int8)
        # Small height lift for the sidewalk tier.
        gz = gz + np.where(labels == 1, 0.14, 0.0)
        far = abs_y > 11.0
        labels[far] = 2
        ground_pts = np.stack([gx, gy, gz], axis=1)
        ground_int = rng.uniform(0.05, 0.7, len(ground_pts)).astype(np.float32)

        # Static roadside buildings.
        structures = [
            ((18.0, 15.0, 3.0), (12.0, 6.0, 6.0), 4, False, 520),
            ((30.0, -15.0, 2.5), (10.0, 5.0, 5.0), 4, False, 480),
            ((47.0, 14.0, 2.8), (14.0, 6.0, 5.6), 4, False, 420),
        ]
        # Moving vehicles and a pedestrian.
        structures += [
            ((12.0 + 1.9 * t, -2.4, 0.8), (4.3, 1.8, 1.5), 6, True, 420),
            ((27.0 + 1.5 * t, 2.5, 0.75), (4.0, 1.8, 1.4), 6, True, 380),
            ((8.5 + 0.7 * t, 6.1, 0.9), (0.6, 0.6, 1.8), 7, True, 220),
        ]
        parts = [(ground_pts, labels, np.zeros(len(ground_pts), dtype=bool), ground_int)]
        for center, size, cls, mov, count in structures:
            pts, lab, mv = box_points(center, size, cls, mov, count)
            # Only keep returns inside the sensor range.
            dist = np.linalg.norm(pts, axis=1)
            ok = dist < 70.0
            if not ok.any():
                continue
            pts, lab, mv = pts[ok], lab[ok], mv[ok]
            inten = rng.uniform(0.1, 0.9, len(pts)).astype(np.float32)
            parts.append((pts, lab, mv, inten))
        pts = np.concatenate([p[0] for p in parts], axis=0).astype(np.float32)
        lab = np.concatenate([p[1] for p in parts], axis=0).astype(np.int8)
        mov = np.concatenate([p[2] for p in parts], axis=0).astype(bool)
        inten = np.concatenate([p[3] for p in parts], axis=0).astype(np.float32)

        # Derive a sensor ring id from elevation.
        r3 = np.linalg.norm(pts, axis=1)
        elev = np.arcsin(np.clip(pts[:, 2] / np.maximum(r3, 1e-6), -1.0, 1.0))
        ring = np.clip(
            ((elev - np.deg2rad(-18.0)) / np.deg2rad(29.0) * (n_rows - 1)),
            0,
            n_rows - 1,
        ).astype(np.int16)
        pose = np.eye(4, dtype=np.float64)
        pose[0, 3] = 0.9 * t
        frames.append(
            Frame(
                points=pts,
                intensity=inten,
                ring=ring,
                labels=lab,
                moving=mov,
                pose=pose,
                timestamp=t,
            )
        )
    return Drive(frames=frames, name="synthetic_street", hz=hz)


def iter_class_points(drive: Iterable[Frame]):
    """Yield (class_id, points, moving) per class over a drive."""
    for frame in drive:
        for c in range(NUM_CLASSES):
            mask = frame.labels == c
            if mask.any():
                yield c, frame.points[mask], frame.moving[mask]
