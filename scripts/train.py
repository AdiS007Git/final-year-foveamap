"""Train the FoveaNet range-image segmenter from scratch."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foveamap.data import CLASS_NAMES, NUM_CLASSES, load_drive
from foveamap.features import build_range_features, pixel_targets
from foveamap.metrics import confusion_matrix, iou_per_class
from foveamap.model import FoveaNet, estimate_params, save_checkpoint


def load_frames(directory: Path, limit: int | None = None):
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz drives found in {directory}")
    frames = []
    for path in paths:
        drive = load_drive(path)
        frames.extend(drive.frames)
    if limit is not None:
        frames = frames[:limit]
    return frames


def precompute(frames):
    feats, targets, moving = [], [], []
    for frame in frames:
        rf = build_range_features(frame)
        target, mov = pixel_targets(frame, rf)
        feats.append(rf.image.astype(np.float16))
        targets.append(target)
        moving.append(mov.astype(np.float16))
    return (
        np.stack(feats, axis=0),
        np.stack(targets, axis=0),
        np.stack(moving, axis=0),
    )


def class_weights(targets: np.ndarray) -> np.ndarray:
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for c in range(NUM_CLASSES):
        counts[c] = int((targets == c).sum())
    counts = np.maximum(counts, 1.0)
    freq = counts / counts.sum()
    weights = (freq.mean() / freq) ** 0.35
    weights = np.clip(weights, 0.4, 4.0)
    weights = weights / weights.mean()
    return weights.astype(np.float32)


@torch.inference_mode()
def validate(model, feats, targets, moving, device, batch_size=4):
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    n = len(feats)
    total_loss = 0.0
    tp = fp = fn = 0
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    for start in range(0, n, batch_size):
        idx = np.arange(start, min(start + batch_size, n))
        x = torch.from_numpy(feats[idx].astype(np.float32)).to(device)
        y = torch.from_numpy(targets[idx].astype(np.int64)).to(device)
        out = model(x)
        loss = ce(out[:, :NUM_CLASSES], y)
        total_loss += float(loss.item()) * len(idx)
        pred = out[:, :NUM_CLASSES].argmax(dim=1).cpu().numpy()
        y_np = targets[idx]
        valid = y_np >= 0
        cm += confusion_matrix(y_np[valid], pred[valid])
        if valid.any():
            mv_pred = torch.sigmoid(out[:, NUM_CLASSES][valid]).cpu().numpy() > 0.5
            mv_true = moving[idx][valid] > 0.5
            tp += int(np.logical_and(mv_true, mv_pred).sum())
            fp += int(np.logical_and(~mv_true, mv_pred).sum())
            fn += int(np.logical_and(mv_true, ~mv_pred).sum())
    ious = iou_per_class(cm)
    miou = float(np.nanmean(ious)) if np.isfinite(ious).any() else 0.0
    denom = tp + fp + fn
    moving_iou = float(tp / denom) if denom else 0.0
    return {
        "loss": total_loss / max(n, 1),
        "pixel_miou": miou,
        "pixel_accuracy": float(np.trace(cm) / max(cm.sum(), 1)),
        "pixel_moving_iou": moving_iou,
        "iou_by_class": {
            CLASS_NAMES[i]: (None if np.isnan(ious[i]) else round(float(ious[i]), 4))
            for i in range(NUM_CLASSES)
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-dir", required=True, type=Path)
    ap.add_argument("--val-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("checkpoints/foveamap_nuscenes.pt"))
    ap.add_argument("--history", type=Path, default=Path("results/training_history.json"))
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--init", type=Path, default=None, help="optional checkpoint to initialize from")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-train-frames", type=int, default=None)
    ap.add_argument("--max-val-frames", type=int, default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    print(f"loading training frames from {args.train_dir}")
    train_frames = load_frames(args.train_dir, args.max_train_frames)
    val_frames = load_frames(args.val_dir, args.max_val_frames) if args.val_dir else []
    print(
        f"train frames={len(train_frames)} val frames={len(val_frames)} "
        f"threads={args.threads}"
    )
    t_prep = time.perf_counter()
    tr_feats, tr_targets, tr_moving = precompute(train_frames)
    va_feats = va_targets = va_moving = None
    if val_frames:
        va_feats, va_targets, va_moving = precompute(val_frames)
    print(f"precomputed features in {time.perf_counter() - t_prep:.1f}s")

    weights = class_weights(tr_targets)
    print("class weights:", {CLASS_NAMES[i]: round(float(weights[i]), 3) for i in range(NUM_CLASSES)})
    model = FoveaNet().to(device)
    if args.init is not None:
        payload = torch.load(args.init, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["state_dict"])
        print(f"initialized weights from {args.init}")
    print(f"model parameters: {estimate_params(model):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n_train = len(tr_feats)
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs * steps_per_epoch), eta_min=args.lr * 0.05
    )
    ce_loss = nn.CrossEntropyLoss(
        weight=torch.from_numpy(weights).to(device),
        ignore_index=-1,
    )
    bce_loss = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([args.pos_weight], dtype=torch.float32, device=device)
    )
    history = {
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "pos_weight": args.pos_weight,
            "init": str(args.init).replace("\\", "/") if args.init else None,
            "seed": args.seed,
            "threads": args.threads,
            "train_frames": len(train_frames),
            "val_frames": len(val_frames),
            "parameters": estimate_params(model),
            "class_weights": {CLASS_NAMES[i]: float(weights[i]) for i in range(NUM_CLASSES)},
        },
        "epochs": [],
    }
    best_score = float("-inf")
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n_train)
        running = 0.0
        t0 = time.perf_counter()
        for step, start in enumerate(range(0, n_train, args.batch_size)):
            idx = order[start : start + args.batch_size]
            x = torch.from_numpy(tr_feats[idx].astype(np.float32)).to(device)
            y = torch.from_numpy(tr_targets[idx].astype(np.int64)).to(device)
            m = torch.from_numpy(tr_moving[idx].astype(np.float32)).to(device)
            out = model(x)
            loss_sem = ce_loss(out[:, :NUM_CLASSES], y)
            valid = y >= 0
            loss_mov = bce_loss(out[:, NUM_CLASSES][valid], m[valid]) if valid.any() else out.sum() * 0.0
            loss = loss_sem + 0.4 * loss_mov
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            running += float(loss.item())
        train_loss = running / max(steps_per_epoch, 1)
        entry = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "seconds": round(time.perf_counter() - t0, 2),
            "lr": round(float(scheduler.get_last_lr()[0]), 6),
        }
        if val_frames:
            val = validate(model, va_feats, va_targets, va_moving, device, args.batch_size)
            entry["val"] = val
            score = val["pixel_miou"] + 0.1 * val.get("pixel_moving_iou", 0.0)
            if score > best_score:
                best_score = score
                save_checkpoint(
                    args.out,
                    model,
                    epoch,
                    metrics=val,
                    extra={"trained_on": str(args.train_dir), "val_dir": str(args.val_dir)},
                )
                entry["saved_best"] = True
        else:
            save_checkpoint(args.out, model, epoch, metrics={"train_loss": train_loss})
        history["epochs"].append(entry)
        msg = f"epoch {epoch:02d}/{args.epochs} loss={train_loss:.4f} time={entry['seconds']}s"
        if "val" in entry:
            msg += f" val_miou={entry['val']['pixel_miou']:.4f} acc={entry['val']['pixel_accuracy']:.4f}"
        print(msg)

    if not args.out.exists():
        save_checkpoint(args.out, model, args.epochs, metrics={"train_loss": history["epochs"][-1]["train_loss"]})
    best_entry = next(
        (e for e in reversed(history["epochs"]) if e.get("saved_best")),
        history["epochs"][-1],
    )
    history["best_epoch"] = best_entry["epoch"]
    history["best_val_pixel_miou"] = (
        round(best_entry.get("val", {}).get("pixel_miou", 0.0), 4)
        if val_frames
        else None
    )
    history["total_seconds"] = round(time.perf_counter() - started, 2)
    history["checkpoint"] = str(args.out).replace("\\", "/")
    args.history.parent.mkdir(parents=True, exist_ok=True)
    args.history.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    print(f"saved checkpoint {args.out} and history {args.history}")


if __name__ == "__main__":
    main()
