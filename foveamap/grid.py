"""Two-tier foveated 2.5D semantic grid built with NumPy."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import NUM_CLASSES


@dataclass(frozen=True)
class GridConfig:
    inner_extent: float = 10.0
    inner_res: float = 0.05
    outer_extent: float = 100.0
    outer_res: float = 0.50
    n_classes: int = NUM_CLASSES

    @property
    def inner_size(self) -> int:
        return int(round(2.0 * self.inner_extent / self.inner_res))

    @property
    def outer_size(self) -> int:
        return int(round(2.0 * self.outer_extent / self.outer_res))


CELL_BYTES = 1 + 4 * 4  # cls + height + moving + confidence + count


@dataclass
class TierGrid:
    extent: float
    res: float
    size: int
    n_classes: int
    cls: np.ndarray = field(init=False)
    height: np.ndarray = field(init=False)
    moving: np.ndarray = field(init=False)
    confidence: np.ndarray = field(init=False)
    count: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        n = self.size * self.size
        self.cls = np.full(n, -1, dtype=np.int8)
        self.height = np.zeros(n, dtype=np.float32)
        self.moving = np.zeros(n, dtype=np.float32)
        self.confidence = np.zeros(n, dtype=np.float32)
        self.count = np.zeros(n, dtype=np.int32)

    @property
    def occupied(self) -> np.ndarray:
        return self.count > 0

    def reshape(self, array: np.ndarray) -> np.ndarray:
        return array.reshape(self.size, self.size)


def _fill_tier(
    tier: TierGrid,
    points: np.ndarray,
    class_ids: np.ndarray,
    moving_prob: np.ndarray,
    confidence: np.ndarray,
    mask: np.ndarray,
) -> None:
    if not mask.any():
        return
    x = points[mask, 0]
    y = points[mask, 1]
    z = points[mask, 2]
    cls = class_ids[mask].astype(np.int64)
    mov = moving_prob[mask].astype(np.float64)
    conf = confidence[mask].astype(np.float64)

    ix = np.floor((x + tier.extent) / tier.res).astype(np.int64)
    iy = np.floor((y + tier.extent) / tier.res).astype(np.int64)
    inside = (ix >= 0) & (ix < tier.size) & (iy >= 0) & (iy < tier.size)
    if not inside.any():
        return
    ix, iy = ix[inside], iy[inside]
    z, cls, mov, conf = z[inside], cls[inside], mov[inside], conf[inside]
    idx = iy * tier.size + ix
    n_cells = tier.size * tier.size

    counts = np.bincount(idx, minlength=n_cells).astype(np.int32)
    occupied = counts > 0
    if not occupied.any():
        return

    # Majority class vote per cell.
    votes = np.bincount(
        idx * tier.n_classes + cls,
        minlength=n_cells * tier.n_classes,
    ).reshape(n_cells, tier.n_classes)
    majority = votes.argmax(axis=1).astype(np.int8)

    safe = np.maximum(counts, 1)
    z_sum = np.bincount(idx, weights=z, minlength=n_cells)
    mov_sum = np.bincount(idx, weights=mov, minlength=n_cells)
    conf_sum = np.bincount(idx, weights=conf, minlength=n_cells)

    tier.cls.fill(-1)
    tier.cls[occupied] = majority[occupied]
    tier.count[:] = counts
    tier.height[:] = (z_sum / safe).astype(np.float32)
    tier.moving[:] = (mov_sum / safe).astype(np.float32)
    tier.confidence[:] = (conf_sum / safe).astype(np.float32)


class FoveatedGrid:
    """Two-level world grid: 50 cm over +/-100 m and 5 cm over +/-10 m."""

    def __init__(self, config: GridConfig | None = None) -> None:
        self.config = config or GridConfig()
        self.outer = TierGrid(
            extent=self.config.outer_extent,
            res=self.config.outer_res,
            size=self.config.outer_size,
            n_classes=self.config.n_classes,
        )
        self.inner = TierGrid(
            extent=self.config.inner_extent,
            res=self.config.inner_res,
            size=self.config.inner_size,
            n_classes=self.config.n_classes,
        )

    @classmethod
    def from_points(
        cls,
        points: np.ndarray,
        class_ids: np.ndarray,
        moving_prob: np.ndarray | None = None,
        confidence: np.ndarray | None = None,
        config: GridConfig | None = None,
    ) -> "FoveatedGrid":
        points = np.asarray(points, dtype=np.float32)
        class_ids = np.asarray(class_ids, dtype=np.int64).reshape(-1)
        n = len(points)
        if len(class_ids) != n:
            raise ValueError("points and class_ids must have the same length")
        if moving_prob is None:
            moving_prob = np.zeros(n, dtype=np.float32)
        if confidence is None:
            confidence = np.ones(n, dtype=np.float32)
        moving_prob = np.asarray(moving_prob, dtype=np.float32).reshape(n)
        confidence = np.asarray(confidence, dtype=np.float32).reshape(n)
        valid = (class_ids >= 0) & (class_ids < (config or GridConfig()).n_classes)

        grid = cls(config)
        abs_xy = np.maximum(np.abs(points[:, 0]), np.abs(points[:, 1]))
        grid.outer_mask = valid & (abs_xy <= grid.outer.extent)
        # Slight tolerance keeps points exactly on the inner border inside.
        grid.inner_mask = valid & (abs_xy <= grid.inner.extent - 1e-6)
        _fill_tier(grid.outer, points, class_ids, moving_prob, confidence, grid.outer_mask)
        _fill_tier(grid.inner, points, class_ids, moving_prob, confidence, grid.inner_mask)
        return grid

    @property
    def foveated_cells(self) -> int:
        return self.outer.size * self.outer.size + self.inner.size * self.inner.size

    @property
    def uniform_cells(self) -> int:
        side = int(round(2.0 * self.config.outer_extent / self.config.inner_res))
        return side * side

    @property
    def cell_reduction_factor(self) -> float:
        return self.uniform_cells / self.foveated_cells

    @property
    def memory_bytes(self) -> int:
        return self.foveated_cells * CELL_BYTES

    @property
    def uniform_memory_bytes(self) -> int:
        return self.uniform_cells * CELL_BYTES

    def tier(self, name: str) -> TierGrid:
        if name == "inner":
            return self.inner
        if name == "outer":
            return self.outer
        raise KeyError(name)
