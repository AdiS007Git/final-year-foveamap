"""Palette-based rasterisation of foveated grids for the replay dashboard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .data import CLASS_RGB
from .grid import FoveatedGrid, TierGrid

BACKGROUND = (10, 15, 26, 255)
GAP_PX = 8
PANEL_PX = 400


def _tier_semantic(tier: TierGrid) -> np.ndarray:
    """Return an RGBA image (size, size, 4) for one grid tier."""
    size = tier.size
    cls = tier.cls.reshape(size, size)
    count = tier.count.reshape(size, size)
    conf = np.clip(tier.confidence.reshape(size, size), 0.0, 1.0)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    occupied = count > 0
    safe_cls = np.clip(cls, 0, len(CLASS_RGB) - 1)
    rgb = CLASS_RGB[safe_cls]
    # Brighten confident cells slightly and dim uncertain ones.
    scale = 0.72 + 0.28 * conf
    rgba[..., :3] = np.clip(rgb * scale[..., None], 0, 255).astype(np.uint8)
    rgba[..., 3] = np.where(occupied, 255, 0)
    return rgba


def _interp_palette(t: np.ndarray) -> np.ndarray:
    stops = np.array(
        [
            [13, 27, 42],
            [27, 73, 101],
            [98, 182, 203],
            [244, 211, 94],
            [238, 150, 75],
        ],
        dtype=np.float32,
    )
    t = np.clip(t, 0.0, 1.0) * (len(stops) - 1)
    lo = np.floor(t).astype(np.int64)
    hi = np.minimum(lo + 1, len(stops) - 1)
    frac = (t - lo)[..., None]
    return (stops[lo] * (1.0 - frac) + stops[hi] * frac).astype(np.uint8)


def _tier_height(tier: TierGrid, vmin: float = -1.0, vmax: float = 5.0) -> np.ndarray:
    size = tier.size
    h = tier.height.reshape(size, size)
    count = tier.count.reshape(size, size)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    occupied = count > 0
    norm = (h - vmin) / max(vmax - vmin, 1e-6)
    rgba[..., :3] = _interp_palette(norm)
    rgba[..., 3] = np.where(occupied, 255, 0)
    return rgba


def render_grid(grid: FoveatedGrid, variant: str, panel_px: int = PANEL_PX) -> Image.Image:
    """Render a two-panel frame: overview (+/-100 m) and near-field (+/-10 m)."""
    height_mode = variant.endswith("_height")
    if height_mode:
        left = _tier_height(grid.outer)
        right = _tier_height(grid.inner)
    else:
        left = _tier_semantic(grid.outer)
        right = _tier_semantic(grid.inner)

    def to_image(arr: np.ndarray) -> Image.Image:
        img = Image.fromarray(arr)
        if img.size != (panel_px, panel_px):
            img = img.resize((panel_px, panel_px), resample=Image.Resampling.NEAREST)
        return img

    total_w = panel_px * 2 + GAP_PX
    canvas = Image.new("RGBA", (total_w, panel_px), BACKGROUND)
    canvas.alpha_composite(to_image(left), (0, 0))
    canvas.alpha_composite(to_image(right), (panel_px + GAP_PX, 0))
    return canvas


def save_frame_variants(
    pred: FoveatedGrid,
    truth: FoveatedGrid,
    out_dir: str | Path,
    frame_index: int,
    variants: tuple[str, ...] = (
        "pred_semantic",
        "gt_semantic",
        "pred_height",
        "gt_height",
    ),
    panel_px: int = PANEL_PX,
) -> list[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for variant in variants:
        grid = truth if variant.startswith("gt_") else pred
        img = render_grid(grid, variant, panel_px=panel_px)
        path = out_dir / f"frame_{frame_index:03d}_{variant}.png"
        img.save(path, optimize=True)
        paths.append(str(path))
    return paths
