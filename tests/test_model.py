from pathlib import Path

import numpy as np
import torch

from foveamap.features import FEATURE_CHANNELS, IMAGE_COLS, IMAGE_ROWS
from foveamap.model import FoveaNet, estimate_params, load_model, point_probabilities, save_checkpoint


def test_model_output_shape_and_probabilities():
    torch.manual_seed(0)
    model = FoveaNet().eval()
    assert estimate_params(model) > 50_000
    x = torch.zeros(1, FEATURE_CHANNELS, IMAGE_ROWS, IMAGE_COLS)
    with torch.inference_mode():
        logits = model(x)
    assert logits.shape == (1, 9, IMAGE_ROWS, IMAGE_COLS)
    pixels = np.array([0, 7, IMAGE_COLS + 5], dtype=np.int32)
    valid = np.array([True, True, True])
    probs, moving = point_probabilities(logits, pixels, valid)
    assert probs.shape == (3, 8)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert moving.shape == (3,)
    assert ((moving >= 0) & (moving <= 1)).all()


def test_checkpoint_roundtrip(tmp_path: Path):
    torch.manual_seed(1)
    model = FoveaNet()
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, epoch=2, metrics={"pixel_miou": 0.5})
    loaded = load_model(path, "cpu")
    for a, b in zip(model.parameters(), loaded.parameters()):
        assert torch.allclose(a.detach(), b.detach())
    assert not loaded.training
