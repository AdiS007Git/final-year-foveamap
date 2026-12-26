"""Benchmark the pipeline on one scene and build dashboard replay data."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foveamap.data import CLASS_COLORS, CLASS_NAMES, load_drive
from foveamap.grid import GridConfig
from foveamap.metrics import evaluate_predictions, grid_accuracy, per_frame_metrics
from foveamap.model import estimate_params
from foveamap.pipeline import FoveaPipeline, truth_grid
from foveamap.render import save_frame_variants


def percentile(values, q):
    return float(np.percentile(values, q)) if len(values) else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    ap.add_argument("--site-data", type=Path, default=Path("site/data"))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--panel-px", type=int, default=400)
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    drive = load_drive(args.scene)
    frames = drive.frames
    pipe = FoveaPipeline(args.checkpoint, threads=args.threads)
    # Warm up once without timing.
    pipe.predict_frame(frames[0], build_grid=True)

    totals, stage_rows = [], []
    for run in range(args.runs):
        for i, frame in enumerate(frames):
            pred = pipe.predict_frame(frame, build_grid=True)
            if run == 0:
                totals.append(pred.timings_ms["total"])
                stage_rows.append(pred.timings_ms)
    totals_arr = np.asarray(totals, dtype=np.float64)
    total_mean = float(totals_arr.mean())
    timing = {
        "runs": args.runs,
        "frames_per_run": len(frames),
        "median_ms": round(float(np.median(totals_arr)), 2),
        "mean_ms": round(total_mean, 2),
        "p95_ms": round(percentile(totals_arr, 95), 2),
        "p99_ms": round(percentile(totals_arr, 99), 2),
        "fps": round(1000.0 / total_mean, 2) if total_mean > 0 else 0.0,
    }
    for key in ("features", "inference", "grid"):
        timing[f"{key}_median_ms"] = round(
            float(np.median([row[key] for row in stage_rows])), 2
        )

    # Accuracy pass and dashboard replay generation.
    if not args.no_render:
        frames_dir = args.site_data / "frames"
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
    predictions, frame_entries = [], []
    inner_grid_acc, outer_grid_acc = [], []
    inner_drv, outer_drv = [], []
    for i, frame in enumerate(frames):
        pred = pipe.predict_frame(frame, build_grid=True)
        predictions.append(
            {"class_ids": pred.class_ids, "moving_prob": pred.moving_prob}
        )
        truth = truth_grid(frame, pipe.grid_config)
        gi = grid_accuracy(pred.grid, truth, "inner")
        go = grid_accuracy(pred.grid, truth, "outer")
        inner_grid_acc.append(gi["accuracy"])
        outer_grid_acc.append(go["accuracy"])
        inner_drv.append(gi["drivable_iou"])
        outer_drv.append(go["drivable_iou"])
        m = per_frame_metrics(frame, pred.class_ids, pred.moving_prob)
        entry = {
            "index": i,
            "stem": f"frames/frame_{i:03d}",
            "points": m["points"],
            "valid_points": m["valid_points"],
            "accuracy": round(m["accuracy"], 4),
            "miou": round(m["miou"], 4),
            "moving_iou": round(m["moving_iou"], 4),
            "true_moving": m.get("true_moving", 0),
            "pred_moving": m.get("pred_moving", 0),
            "latency_ms": round(pred.timings_ms["total"], 2),
            "grid_drivable_iou": round(gi["drivable_iou"], 4),
        }
        frame_entries.append(entry)
        if not args.no_render:
            save_frame_variants(
                pred.grid,
                truth,
                args.site_data / "frames",
                i,
                panel_px=args.panel_px,
            )

    summary = evaluate_predictions(frames, predictions)
    cfg = GridConfig()
    grid_info = {
        "inner_res_m": cfg.inner_res,
        "inner_extent_m": cfg.inner_extent,
        "outer_res_m": cfg.outer_res,
        "outer_extent_m": cfg.outer_extent,
        "foveated_cells": cfg.inner_size**2 + cfg.outer_size**2,
        "uniform_cells": int(round(2 * cfg.outer_extent / cfg.inner_res)) ** 2,
        "cell_reduction_factor": round(
            (2 * cfg.outer_extent / cfg.inner_res) ** 2
            / (cfg.inner_size**2 + cfg.outer_size**2),
            2,
        ),
        "inner_mean_accuracy": round(float(np.mean(inner_grid_acc)), 4),
        "outer_mean_accuracy": round(float(np.mean(outer_grid_acc)), 4),
        "inner_mean_drivable_iou": round(float(np.mean(inner_drv)), 4),
        "outer_mean_drivable_iou": round(float(np.mean(outer_drv)), 4),
    }
    benchmark = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "nuScenes-mini validation",
        "scene": drive.name,
        "frames": len(frames),
        "checkpoint": str(args.checkpoint).replace("\\", "/"),
        "params": estimate_params(pipe.model),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "threads": args.threads,
            "cpu": platform.processor() or platform.machine(),
        },
        "timing": timing,
        "grid": grid_info,
        "accuracy": summary,
        "per_frame": frame_entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")

    if not args.no_render:
        dashboard = {
            "title": "FoveaMap",
            "subtitle": "Foveated 2.5D LiDAR semantic mapping replay",
            "dataset": benchmark["dataset"],
            "scene": drive.name,
            "hz": drive.hz,
            "n_frames": len(frames),
            "classes": [
                {"id": i, "name": CLASS_NAMES[i], "color": CLASS_COLORS[i]}
                for i in range(len(CLASS_NAMES))
            ],
            "variants": [
                {"id": "pred_semantic", "label": "Prediction", "layer": "Semantic"},
                {"id": "gt_semantic", "label": "Ground truth", "layer": "Semantic"},
                {"id": "pred_height", "label": "Prediction", "layer": "Elevation"},
                {"id": "gt_height", "label": "Ground truth", "layer": "Elevation"},
            ],
            "panels": {"left": "Overview +/-100 m", "right": "Near-field +/-10 m"},
            "summary": {
                "point_miou": summary["point_miou"],
                "accuracy": summary["accuracy"],
                "moving_iou": summary["moving_iou"],
                "iou_by_class": summary["iou_by_class"],
                "point_miou_by_band": summary["point_miou_by_band"],
                "band_labels": summary["band_labels"],
                "timing": timing,
                "grid": grid_info,
            },
            "frames": frame_entries,
        }
        args.site_data.mkdir(parents=True, exist_ok=True)
        (args.site_data / "dashboard.json").write_text(
            json.dumps(dashboard, indent=2) + "\n", encoding="utf-8"
        )

    print(
        f"scene={drive.name} frames={len(frames)} p50={timing['median_ms']} ms "
        f"p95={timing['p95_ms']} ms fps={timing['fps']}"
    )
    print(
        f"miou={summary['point_miou']:.4f} accuracy={summary['accuracy']:.4f} "
        f"moving_iou={summary['moving_iou']:.4f}"
    )
    print(f"grid inner drivable_iou={grid_info['inner_mean_drivable_iou']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
