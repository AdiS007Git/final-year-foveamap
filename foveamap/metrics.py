"""Point-wise and grid-wise evaluation metrics."""

from __future__ import annotations

import numpy as np

from .data import CLASS_NAMES, NUM_CLASSES, Frame
from .grid import FoveatedGrid

BAND_EDGES = [0.0, 10.0, 25.0, 50.0, 100.0]
BAND_LABELS = ["0-10 m", "10-25 m", "25-50 m", "50-100 m"]


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int = NUM_CLASSES,
    ignore: int = -1,
) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    keep = (y_true != ignore) & (y_true >= 0) & (y_true < n_classes)
    y_true = y_true[keep]
    y_pred = np.clip(y_pred[keep], 0, n_classes - 1)
    cm = np.bincount(
        y_true * n_classes + y_pred,
        minlength=n_classes * n_classes,
    ).reshape(n_classes, n_classes)
    return cm.astype(np.int64)


def iou_per_class(cm: np.ndarray) -> np.ndarray:
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(axis=0) + cm.sum(axis=1) - tp
    out = np.full(len(cm), np.nan, dtype=np.float64)
    present = union > 0
    out[present] = tp[present] / union[present]
    return out


def mean_iou(intersections: float, union: float) -> float:
    if union <= 0:
        return 0.0
    return float(intersections / union)


def binary_iou(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=bool).reshape(-1)
    tp = np.logical_and(y_true, y_pred).sum()
    fp = np.logical_and(~y_true, y_pred).sum()
    fn = np.logical_and(y_true, ~y_pred).sum()
    denom = tp + fp + fn
    return float(tp / denom) if denom else 0.0


def _valid_mask(frame: Frame) -> np.ndarray:
    return (frame.labels >= 0) & (frame.labels < NUM_CLASSES)


def per_frame_metrics(
    frame: Frame,
    pred_classes: np.ndarray,
    pred_moving_prob: np.ndarray,
) -> dict:
    valid = _valid_mask(frame)
    if not valid.any():
        return {
            "points": int(len(frame.points)),
            "valid_points": 0,
            "accuracy": 0.0,
            "miou": 0.0,
            "moving_iou": 0.0,
            "mean_confidence": 0.0,
        }
    cm = confusion_matrix(frame.labels[valid], pred_classes[valid])
    ious = iou_per_class(cm)
    return {
        "points": int(len(frame.points)),
        "valid_points": int(valid.sum()),
        "accuracy": float(np.trace(cm) / cm.sum()),
        "miou": float(np.nanmean(ious)),
        "moving_iou": binary_iou(frame.moving[valid], pred_moving_prob[valid] > 0.5),
        "pred_moving": int((pred_moving_prob[valid] > 0.5).sum()),
        "true_moving": int(frame.moving[valid].sum()),
    }


def evaluate_predictions(
    frames: list[Frame],
    frame_predictions: list[dict],
) -> dict:
    """Aggregate point-level accuracy, mIoU, moving IoU and distance bands."""
    if len(frames) != len(frame_predictions):
        raise ValueError("frames and predictions must have the same length")
    cm_total = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    moving_true_all = []
    moving_pred_all = []
    band_cms = [np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64) for _ in BAND_LABELS]
    band_points = [0 for _ in BAND_LABELS]
    points_total = 0
    valid_total = 0

    for frame, pred in zip(frames, frame_predictions):
        pred_cls = np.asarray(pred["class_ids"], dtype=np.int64)
        pred_move = np.asarray(pred["moving_prob"], dtype=np.float32) > 0.5
        valid = _valid_mask(frame)
        points_total += len(frame.points)
        valid_total += int(valid.sum())
        y = frame.labels[valid]
        p = pred_cls[valid]
        cm_total += confusion_matrix(y, p)
        moving_true_all.append(frame.moving[valid])
        moving_pred_all.append(pred_move[valid])

        planar = np.hypot(frame.points[:, 0], frame.points[:, 1])
        for b in range(len(BAND_LABELS)):
            lo, hi = BAND_EDGES[b], BAND_EDGES[b + 1]
            bm = valid & (planar >= lo) & (planar < hi)
            band_points[b] += int(bm.sum())
            if bm.any():
                band_cms[b] += confusion_matrix(frame.labels[bm], pred_cls[bm])

    ious = iou_per_class(cm_total)
    moving_true = np.concatenate(moving_true_all) if moving_true_all else np.array([], bool)
    moving_pred = np.concatenate(moving_pred_all) if moving_pred_all else np.array([], bool)
    by_class = {
        CLASS_NAMES[i]: (None if np.isnan(ious[i]) else round(float(ious[i]), 4))
        for i in range(NUM_CLASSES)
    }
    band_miou = []
    for cm in band_cms:
        vals = iou_per_class(cm)
        band_miou.append(round(float(np.nanmean(vals)), 4) if np.isfinite(vals).any() else 0.0)
    return {
        "frames": len(frames),
        "points": int(points_total),
        "valid_points": int(valid_total),
        "accuracy": round(float(np.trace(cm_total) / max(cm_total.sum(), 1)), 4),
        "point_miou": round(float(np.nanmean(ious)), 4),
        "iou_by_class": by_class,
        "moving_iou": round(binary_iou(moving_true, moving_pred), 4),
        "point_miou_by_band": band_miou,
        "points_by_band": band_points,
        "band_labels": BAND_LABELS,
    }


def grid_accuracy(pred: FoveatedGrid, truth: FoveatedGrid, tier: str = "inner") -> dict:
    """Compare predicted and ground-truth class grids over occupied cells."""
    p = pred.tier(tier)
    g = truth.tier(tier)
    mask = (p.count > 0) & (g.count > 0)
    if not mask.any():
        return {"cells": 0, "accuracy": 0.0, "drivable_iou": 0.0}
    pc = p.cls[mask]
    gc = g.cls[mask]
    return {
        "cells": int(mask.sum()),
        "accuracy": round(float((pc == gc).mean()), 4),
        "drivable_iou": round(binary_iou(gc == 0, pc == 0), 4),
    }
