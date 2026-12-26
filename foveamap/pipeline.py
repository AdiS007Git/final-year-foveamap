"""End-to-end frame processing pipeline with per-stage timing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .data import Frame
from .features import IMAGE_COLS, IMAGE_ROWS, RangeFeatures, build_range_features
from .grid import FoveatedGrid, GridConfig
from .model import FoveaNet, load_model, point_probabilities


@dataclass
class FramePrediction:
    features: RangeFeatures
    class_probs: np.ndarray
    moving_prob: np.ndarray
    class_ids: np.ndarray
    confidence: np.ndarray
    grid: FoveatedGrid | None
    timings_ms: dict[str, float]


class FoveaPipeline:
    """Turns a LiDAR sweep into point labels and a foveated semantic grid."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cpu",
        rows: int = IMAGE_ROWS,
        cols: int = IMAGE_COLS,
        threads: int | None = None,
        grid_config: GridConfig | None = None,
    ) -> None:
        self.device = torch.device(device)
        if threads is not None:
            torch.set_num_threads(int(threads))
        self.model: FoveaNet = load_model(checkpoint, self.device)
        self.rows = rows
        self.cols = cols
        self.grid_config = grid_config or GridConfig()

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def predict_frame(self, frame: Frame, build_grid: bool = True) -> FramePrediction:
        t0 = time.perf_counter()
        features = build_range_features(frame, self.rows, self.cols)
        t1 = time.perf_counter()
        img = torch.from_numpy(features.image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(img)
            class_probs, moving_prob = point_probabilities(
                logits, features.pixels, features.valid
            )
        self._sync()
        t2 = time.perf_counter()

        class_ids = np.where(
            features.valid,
            class_probs.argmax(axis=1).astype(np.int64),
            -1,
        )
        confidence = np.where(
            features.valid,
            class_probs.max(axis=1).astype(np.float32),
            0.0,
        )
        grid = None
        if build_grid:
            grid = FoveatedGrid.from_points(
                frame.points,
                class_ids,
                moving_prob,
                confidence,
                self.grid_config,
            )
        t3 = time.perf_counter()
        return FramePrediction(
            features=features,
            class_probs=class_probs,
            moving_prob=moving_prob,
            class_ids=class_ids.astype(np.int64),
            confidence=confidence,
            grid=grid,
            timings_ms={
                "features": (t1 - t0) * 1000.0,
                "inference": (t2 - t1) * 1000.0,
                "grid": (t3 - t2) * 1000.0,
                "total": (t3 - t0) * 1000.0,
            },
        )


def truth_grid(frame: Frame, config: GridConfig | None = None) -> FoveatedGrid:
    """Build a ground-truth grid from labelled points."""
    labels = frame.labels.astype(np.int64)
    class_ids = np.where(labels >= 0, labels, -1)
    moving = frame.moving.astype(np.float32)
    return FoveatedGrid.from_points(
        frame.points,
        class_ids,
        moving,
        np.ones(len(frame.points), dtype=np.float32),
        config,
    )
