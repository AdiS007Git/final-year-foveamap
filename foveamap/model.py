"""Compact range-image network for point-wise semantic and motion prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import FEATURE_CHANNELS, IMAGE_ROWS, IMAGE_COLS


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = 4 if out_ch % 4 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FoveaNet(nn.Module):
    """Lightweight encoder-decoder that labels every range-image pixel.

    Output channels: 8 semantic classes followed by one moving logit.
    """

    def __init__(
        self,
        in_channels: int = FEATURE_CHANNELS,
        n_classes: int = 8,
        widths: tuple[int, int, int] = (16, 32, 64),
    ) -> None:
        super().__init__()
        w1, w2, w3 = widths
        self.stem = ConvBlock(in_channels, w1)
        self.down1 = nn.Conv2d(w1, w2, 3, stride=2, padding=1)
        self.block1 = ConvBlock(w2, w2)
        self.down2 = nn.Conv2d(w2, w3, 3, stride=2, padding=1)
        self.block2 = ConvBlock(w3, w3)
        self.up1 = nn.Conv2d(w3 + w2, w2, 3, padding=1)
        self.block3 = ConvBlock(w2, w2)
        self.up2 = nn.Conv2d(w2 + w1, w1, 3, padding=1)
        self.block4 = ConvBlock(w1, w1)
        self.head = nn.Conv2d(w1, n_classes + 1, 1)
        self.n_classes = n_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.stem(x)
        s2 = self.block1(self.down1(s1))
        b = self.block2(self.down2(s2))
        u1 = F.interpolate(b, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.block3(self.up1(torch.cat([u1, s2], dim=1)))
        u2 = F.interpolate(u1, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.block4(self.up2(torch.cat([u2, s1], dim=1)))
        return self.head(u2)


def save_checkpoint(
    path: str | Path,
    model: FoveaNet,
    epoch: int,
    metrics: dict | None = None,
    extra: dict | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": {
            "in_channels": FEATURE_CHANNELS,
            "n_classes": model.n_classes,
            "widths": [16, 32, 64],
            "rows": IMAGE_ROWS,
            "cols": IMAGE_COLS,
        },
        "epoch": int(epoch),
        "metrics": metrics or {},
        "extra": extra or {},
    }
    torch.save(payload, path)


def load_model(path: str | Path, device: str | torch.device = "cpu") -> FoveaNet:
    device = torch.device(device)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = payload.get("config", {})
    model = FoveaNet(
        in_channels=int(cfg.get("in_channels", FEATURE_CHANNELS)),
        n_classes=int(cfg.get("n_classes", 8)),
        widths=tuple(cfg.get("widths", (16, 32, 64))),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model


def estimate_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def point_probabilities(
    logits: torch.Tensor,
    pixels: np.ndarray,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read per-point class probabilities and moving probabilities from pixel logits.

    logits: (1, n_classes + 1, H, W) tensor.
    pixels: (N,) flat pixel index for each point.
    """
    if logits.shape[0] != 1:
        raise ValueError("point_probabilities expects a single-frame batch")
    flat_logits = logits[0].reshape(logits.shape[1], -1)
    idx = torch.as_tensor(pixels, dtype=torch.long, device=logits.device)
    selected = flat_logits[:, idx]                      # (C+1, N)
    probs = torch.softmax(selected[:-1], dim=0).T      # (N, C)
    moving = torch.sigmoid(selected[-1])
    out_probs = probs.detach().cpu().numpy().astype(np.float32)
    out_moving = moving.detach().cpu().numpy().astype(np.float32)
    if valid is not None:
        out_probs = np.where(valid[:, None], out_probs, 0.0).astype(np.float32)
        out_moving = np.where(valid, out_moving, 0.0).astype(np.float32)
    return out_probs, out_moving
