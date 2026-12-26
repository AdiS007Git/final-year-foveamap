from pathlib import Path

import numpy as np
import torch

from foveamap.data import make_synthetic_drive
from foveamap.model import FoveaNet, save_checkpoint
from foveamap.pipeline import FoveaPipeline, truth_grid


def test_pipeline_smoke(tmp_path: Path):
    torch.manual_seed(0)
    ckpt = tmp_path / "tiny.pt"
    save_checkpoint(ckpt, FoveaNet(), epoch=1)
    drive = make_synthetic_drive(n_frames=2, seed=11)
    pipe = FoveaPipeline(ckpt, threads=2)
    frame = drive.frames[0]
    pred = pipe.predict_frame(frame, build_grid=True)
    n = len(frame)
    assert pred.class_ids.shape == (n,)
    assert pred.moving_prob.shape == (n,)
    assert pred.confidence.shape == (n,)
    assert set(np.unique(pred.class_ids)).issubset(set(range(8)) | {-1})
    assert pred.grid is not None
    assert pred.grid.inner.occupied.any()
    assert all(k in pred.timings_ms for k in ("features", "inference", "grid", "total"))
    gt = truth_grid(frame)
    assert gt.outer.occupied.any()
    assert gt.inner.occupied.any()
