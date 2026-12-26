# FoveaMap — Final-Year Project Report

**Author:** Aditya Sangle  
**Date:** 2026-12-26  
**License:** MIT (see [`LICENSE`](LICENSE))

## Abstract

This project implements **FoveaMap**, a real-time foveated 2.5D semantic mapping system for LiDAR point clouds. The system combines a lightweight range-image segmentation network with a two-tier nested grid that keeps 5 cm cells within ±10 m of the vehicle and 50 cm cells out to ±100 m. The result is a compact semantic map with full near-field detail and a 50× reduction in cell count compared with a uniform 5 cm grid over the same ±100 m area. The complete pipeline — synthetic data generation, real-data import, training, evaluation, benchmarking, PNG rendering and an interactive replay dashboard — is implemented in Python, PyTorch, NumPy, Pillow and vanilla web technologies. On a 4-vCPU CPU-only machine the trained model is evaluated on nuScenes-mini validation scenes and benchmarked on the 40-frame `scene-0103` sequence. The dashboard adds smooth playback, frame crossfades, coalesced pan/zoom rendering and accessibility support.

## 1. Introduction and objectives

LiDAR-based perception for autonomous driving needs both wide-area awareness and fine detail near the vehicle. A uniform high-resolution 2.5D grid over a 200 m × 200 m area at 5 cm resolution requires 16 million cells, which is expensive to allocate, update and transmit. Most of that resolution is also wasted far from the vehicle.

The project objectives were:

1. Design a compact **foveated 2.5D grid** with two nested resolutions and quantify its memory/cell advantage.
2. Build a supervised **range-image semantic segmentation** model that predicts eight object classes and a moving-object flag for every LiDAR return.
3. Implement an **end-to-end CPU pipeline**: range-image features → neural inference → per-point probabilities → foveated grid → metrics.
4. Evaluate on **real nuScenes-mini data** and measure latency/throughput on CPU.
5. Build an **interactive static replay dashboard** that visualises predictions and ground truth with smooth interaction.

## 2. Background and related concepts

### 2.1 Range images

A 3D LiDAR point cloud can be represented as a 2D spherical image with rows indexed by laser ring and columns indexed by azimuth. This representation preserves the sensor's angular sampling pattern, enables standard 2D convolutions, and keeps inference fast on CPU. Because multiple returns can fall in one pixel, a nearest-range z-buffer is used during feature construction.

### 2.2 Foveated 2.5D mapping

A 2.5D map stores a height value and semantic attributes per ground-plane cell. The foveated variant nests two grid resolutions:

- **Inner tier:** ±10 m at 5 cm resolution → 400 × 400 = 160,000 cells.
- **Outer tier:** ±100 m at 50 cm resolution → 400 × 400 = 160,000 cells.

The combined representation has 320,000 cells. A uniform 5 cm grid over ±100 m would require 4,000 × 4,000 = 16,000,000 cells, giving a **50× cell reduction**. In this implementation each cell stores class id (1 byte), height (4 bytes), moving probability (4 bytes), confidence (4 bytes) and count (4 bytes): 17 bytes per cell, or 5.44 MB for the foveated grid versus 272 MB for the uniform grid.

### 2.3 Datasets

The evaluation uses **nuScenes-mini** with lidarseg labels. It contains 10 scenes; 8 scenes (323 frames) are used for training and 2 scenes (81 frames) for validation. The `scene-0103` sequence (40 frames) is used for the CPU benchmark and dashboard replay. Raw data and caches are not committed to Git; dataset licenses remain in force.

## 3. System design

### 3.1 Data layer (`foveamap/data.py`)

A `Frame` holds points `(N, 3)`, intensity, ring id, semantic labels, moving flags, a 4×4 pose and a timestamp. A `Drive` is a sequence of frames. Drives are stored as single compressed NPZ files containing concatenated arrays, per-frame offsets, poses, timestamps and metadata. The module also provides `make_synthetic_drive`, which ray-casts a ground plane and samples box obstacles (buildings, vehicles, pedestrian) to create reproducible test/demo drives.

### 3.2 Feature layer (`foveamap/features.py`)

Points are mapped to pixels using ring id and azimuth. Eight channels are built per pixel:

| Channel | Feature |
| --- | --- |
| 0 | range / 100 m |
| 1 | x / 100 m |
| 2 | y / 100 m |
| 3 | z / 10 m |
| 4 | intensity |
| 5 | occupancy mask |
| 6 | local height residual from a 3×3 window |
| 7 | local occupancy density from a 3×3 window |

Targets are pixel-aligned labels and moving flags; unlabelled pixels carry label `-1` and are ignored by the loss.

### 3.3 Network (`foveamap/model.py`)

`FoveaNet` is a compact encoder-decoder:

- stem: 8 → 16 channels
- downsampling stages: 16 → 32 → 64 channels
- upsampling stages with skip concatenation: 64+32 → 32, then 32+16 → 16
- head: 16 → 9 output channels (8 semantic classes + 1 moving logit)

Convolution blocks use two 3×3 convolutions with GroupNorm and GELU. The model has 177,193 parameters. The semantic head is trained with class-weighted cross-entropy (ignore index -1) and the moving logit with binary cross-entropy weighted by 0.4. Checkpoints store model state, configuration and training metrics, and are loaded with `weights_only=True`.

### 3.4 Pipeline (`foveamap/pipeline.py`)

`FoveaPipeline` runs features → network inference → per-point probability lookup → foveated grid construction, with per-stage timings in milliseconds. Point probabilities are read from the pixel logits at each point's range-image pixel. `truth_grid` builds the corresponding ground-truth foveated grid from dataset labels.

### 3.5 Foveated grid (`foveamap/grid.py`)

`FoveatedGrid.from_points` projects points into the outer and inner tiers. For each tier it computes cell counts with `np.bincount`, majority class votes from class-indexed counts, and mean height, moving probability and confidence from weighted `bincount` sums. The outer tier receives all valid points within ±100 m; the inner tier receives points within ±10 m.

### 3.6 Metrics (`foveamap/metrics.py`)

Metrics include point-level confusion matrix, per-class IoU, mean IoU over present classes, overall accuracy, moving-object IoU, distance-band mIoU for 0–10, 10–25, 25–50 and 50–100 m, and cell-level accuracy and drivable IoU between predicted and ground-truth grids.

### 3.7 Renderer and dashboard (`foveamap/render.py`, `dashboard/`)

Each replay frame is rendered as a two-panel PNG: overview (±100 m outer grid) on the left and near-field (±10 m inner grid) on the right. Two render modes (semantic palette and elevation colour map) and two sources (prediction and ground truth) produce four variants per frame.

The dashboard is a static HTML/CSS/JS application with:

- animation-frame-coalesced pan/zoom rendering
- `requestAnimationFrame` playback with elapsed-time accumulation
- 150 ms ease-out crossfades on frame or variant changes via an offscreen canvas
- async image decoding and preloading progress
- segmented controls for prediction/ground truth and semantic/elevation
- per-frame metrics, summary metric cards and distance-band bars
- cached legend updates and restrained hover/active transitions
- `prefers-reduced-motion` support

## 4. Training setup

**Dataset and splits.** nuScenes-mini with 8-class remapped lidarseg labels. The training split uses 8 scenes (323 frames from `mini_train`); validation uses 2 scenes (`scene-0103`, `scene-0916`, 81 frames). Input caches and converted NPZ drives are kept outside Git. Each frame provides about 33k LiDAR returns.

**Features and targets.** Every frame is converted to a `32 × 1024` range image with 8 channels (range, x, y, z, intensity, occupancy, local height residual, local occupancy density). Pixels with no point carry label `-1` and are ignored by the semantic loss. Occupancy and local residuals use 3 × 3 neighbourhoods; feature tensors are cached as float16 to reduce memory during CPU training.

**Model and optimisation.**

| Setting | Stage 1 (from scratch) | Stage 2 (fine-tune) |
| --- | --- | --- |
| Epochs | 10 | 4 |
| Batch size | 8 | 8 |
| Optimiser | AdamW (weight decay 1e-4) | AdamW (weight decay 1e-4) |
| Learning rate | 2e-3, cosine annealing to 1e-4 | 7e-4, cosine annealing to 3.5e-5 |
| Initialisation | random | stage-1 checkpoint |
| Semantic loss | class-weighted cross-entropy | class-weighted cross-entropy |
| Moving loss | BCE, weight 0.4 | BCE (positive weight 8), weight 0.4 |
| Gradient clipping | 5.0 | 5.0 |
| Random seed | 42 | 42 |
| CPU threads | 4 | 4 |

Semantic class weights are computed from training pixel frequencies by the power law `(mean_freq / freq) ** 0.35`, clipped to `[0.4, 4.0]` and normalised to mean 1. The moving-object head is weighted by 0.4 relative to the semantic loss. Stage 2 increased the moving-object positive weight to 8 and selected checkpoints using `pixel_miou + 0.1 * pixel_moving_iou` to address the strong class imbalance.

The model was trained on CPU only (4 threads, no GPU) using the 177,193-parameter `FoveaNet`. Stage 1 took 526.1 s and stage 2 took 222.15 s; the final checkpoint corresponds to stage-2 epoch 4 with validation pixel mIoU 40.99%. Full epoch-by-epoch logs are in [`results/training_history.json`](results/training_history.json).

## 5. Evaluation and benchmark results

All measurements were taken on **2026-12-26** with Python 3.12.5 and PyTorch 2.16.0+cpu on a 4-thread CPU-only machine.

### 5.1 Validation split (81 frames, 2,112,730 points)

| Metric | Score |
| --- | ---: |
| Point accuracy | 76.34% |
| Point mIoU | 40.59% |
| Moving-object IoU | 11.10% |
| Valid labelled points | 2,092,100 |

**Per-class IoU (validation):**

| Class | IoU |
| --- | ---: |
| Drivable surface | 83.99% |
| Sidewalk / flat | 30.65% |
| Terrain | 47.80% |
| Vegetation | 47.54% |
| Manmade / static | 56.38% |
| Barrier / cone | 0.02% |
| Vehicle | 56.88% |
| Person | 1.44% |

**Distance-band point mIoU (validation):**

| Range | Points | mIoU |
| --- | ---: | ---: |
| 0–10 m | 1,128,841 | 39.94% |
| 10–25 m | 636,492 | 36.17% |
| 25–50 m | 251,581 | 23.98% |
| 50–100 m | 74,990 | 13.53% |

### 5.2 CPU benchmark on `scene-0103` (40 frames, 3 timed runs)

| Stage | Median | Notes |
| --- | ---: | --- |
| Range-image features | 11.62 ms | 32 × 1024 × 8 channels |
| FoveaNet inference | 71.07 ms | single-frame forward pass |
| Foveated grid construction | 46.54 ms | two tiers, 320,000 cells |
| End-to-end | 129.42 ms | mean 126.78 ms, p95 137.62 ms, p99 140.18 ms |
| Throughput | 7.89 FPS | 1 / mean end-to-end latency |

On the benchmark scene, point accuracy is 81.71%, point mIoU 35.97% and moving IoU 16.53%. The most common classes score well (drivable surface 89.34%, manmade/static 66.90%, vehicle 54.86%, sidewalk/flat 46.19%), while rare classes remain challenging (barrier/cone 0.04%, person 0.18%, terrain 4.16%).

### 5.3 Foveated grid results

| Property | Value |
| --- | ---: |
| Inner tier | 5 cm over ±10 m → 400 × 400 = 160,000 cells |
| Outer tier | 50 cm over ±100 m → 400 × 400 = 160,000 cells |
| Total foveated cells | 320,000 |
| Equivalent uniform 5 cm cells over ±100 m | 16,000,000 |
| Cell reduction | 50× |
| Foveated memory at 17 bytes/cell | 5.44 MB |
| Uniform memory at 17 bytes/cell | 272 MB |
| Inner tier mean cell accuracy / drivable IoU | 86.49% / 92.06% |
| Outer tier mean cell accuracy / drivable IoU | 71.85% / 79.68% |

The foveated layout preserves 5 cm resolution in the near field and keeps 50 cm overview context across the full ±100 m window, with grid accuracy highest in the inner tier.

### 5.4 Discussion

The final model performs strongest on geometry with distinct local structure — drivable surface, manmade/static structures, vehicles, vegetation and terrain — and weakest on rare small classes (barrier/cone, person) for which there are few training pixels. The validation split has only two scenes, so class-level variance is high; `scene-0103` results differ from aggregate validation results. The moving-object head is intentionally simple (one extra output channel) and reaches a modest IoU, with stage 2 improving it from near-zero to a usable starting point. Benchmark latency is dominated by network inference (about 55% of end-to-end time) followed by grid construction (about 36%) and range-image feature building (about 9%).

## 6. Dashboard validation

The dashboard JavaScript is syntax-checked with `node --check`, built with `scripts/build_site.py`, and served locally with `scripts/serve.py`. Manual interaction checks cover playback, scrubbing, layer/source switching, pan, zoom, reset and reduced-motion behaviour.

## 7. Limitations and future work

- **CPU-only training:** the final evaluation model is trained on CPU with a compact architecture. Accuracy is below what a larger GPU-trained network could achieve, particularly for rare classes and small objects.
- **Range-image projection:** the nearest-return z-buffer discards secondary returns in the same pixel. Multi-return feature channels could improve thin structures.
- **Temporal fusion:** each frame's grid is built independently. Accumulating occupancy across frames and adding object tracking would improve stability.
- **Static replay:** the dashboard replays pre-rendered frames; live streaming from the pipeline is future work.
- **Distance-band accuracy:** performance drops with distance due to sparser returns and smaller object support; larger context or multi-scale features could help.
- **Future work:** GPU training with augmentation, temporal grid fusion, object tracking, ROS 2 integration, model export/quantisation, and a live dashboard server.

## 8. License

This project is released under the MIT License. Copyright (c) 2026 Aditya Sangle.
