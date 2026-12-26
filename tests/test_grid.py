import numpy as np

from foveamap.grid import GridConfig, FoveatedGrid
from foveamap.render import render_grid


def test_grid_config_and_memory_ratio():
    cfg = GridConfig()
    assert cfg.inner_size == 400
    assert cfg.outer_size == 400
    grid = FoveatedGrid(cfg)
    assert grid.foveated_cells == 320_000
    assert grid.uniform_cells == 16_000_000
    assert grid.cell_reduction_factor == 50.0
    assert grid.memory_bytes == 5_440_000
    assert grid.uniform_memory_bytes == 272_000_000


def test_grid_bins_points_by_tier():
    cfg = GridConfig()
    # Two class-0 points and one class-6 point in the same 5 cm cell,
    # plus one farmost point that belongs only to the outer tier.
    pts = np.array(
        [
            [0.01, 0.01, 0.0],
            [0.02, 0.02, 1.0],
            [0.00, 0.00, 2.0],
            [40.0, -20.0, 0.5],
        ],
        dtype=np.float32,
    )
    cls = np.array([0, 0, 6, 3], dtype=np.int64)
    mov = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
    conf = np.array([1.0, 1.0, 1.0, 0.5], dtype=np.float32)
    grid = FoveatedGrid.from_points(pts, cls, mov, conf, cfg)
    inner = grid.inner
    occupied = inner.occupied
    assert occupied.sum() == 1
    idx = int(np.nonzero(occupied)[0][0])
    assert inner.cls[idx] == 0
    assert inner.count[idx] == 3
    assert np.isclose(inner.height[idx], 1.0)
    assert np.isclose(inner.moving[idx], 1.0 / 3.0)
    # Outer grid holds all four points, including the far one.
    assert grid.outer.occupied.sum() == 2
    assert grid.outer.count.sum() == 4


def test_render_grid_size_and_background():
    pts = np.array([[1.0, 1.0, 0.2], [30.0, 0.0, 1.0]], dtype=np.float32)
    cls = np.array([0, 4], dtype=np.int64)
    grid = FoveatedGrid.from_points(pts, cls)
    for variant in ("pred_semantic", "pred_height"):
        img = render_grid(grid, variant, panel_px=64)
        assert img.size == (64 * 2 + 8, 64)
        # The gap column is background.
        assert img.getpixel((64, 10)) == (10, 15, 26, 255)
