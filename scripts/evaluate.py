"""Evaluate a trained checkpoint on a directory of validation drives."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foveamap.data import CLASS_NAMES, NUM_CLASSES, load_drive
from foveamap.metrics import evaluate_predictions, per_frame_metrics
from foveamap.model import estimate_params
from foveamap.pipeline import FoveaPipeline


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--val-dir", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/evaluation.json"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    paths = sorted(args.val_dir.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no .npz drives found in {args.val_dir}")
    frames = []
    for p in paths:
        frames.extend(load_drive(p).frames)
    if args.limit is not None:
        frames = frames[: args.limit]
    pipe = FoveaPipeline(args.checkpoint, threads=args.threads)
    t0 = time.perf_counter()
    predictions = []
    per_frame = []
    for frame in frames:
        pred = pipe.predict_frame(frame, build_grid=False)
        predictions.append(
            {"class_ids": pred.class_ids, "moving_prob": pred.moving_prob}
        )
        per_frame.append(per_frame_metrics(frame, pred.class_ids, pred.moving_prob))
    elapsed = time.perf_counter() - t0
    summary = evaluate_predictions(frames, predictions)
    result = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint": str(args.checkpoint).replace("\\", "/"),
        "params": estimate_params(pipe.model),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "threads": args.threads,
        },
        "seconds": round(elapsed, 2),
        "class_names": CLASS_NAMES,
        "summary": summary,
        "per_frame": per_frame,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"frames={summary['frames']} points={summary['points']} "
        f"miou={summary['point_miou']:.4f} accuracy={summary['accuracy']:.4f} "
        f"moving_iou={summary['moving_iou']:.4f}"
    )
    print("class IoU:", summary["iou_by_class"])
    print("bands:", dict(zip(summary["band_labels"], summary["point_miou_by_band"])))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
