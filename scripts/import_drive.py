"""Convert sensor-frame drive pickles into FoveaMap's compact NPZ format.

Input: a pickle containing a list of frame dictionaries with keys
``pts`` (N, 3), ``inten`` (N,), ``ring`` (N,), ``label`` (N,), ``moving`` (N,)
and ``pose`` (4, 4). Label ids 0, 1, 3, 4, 5, 6, 7, 8 are remapped to the
eight contiguous classes used by this project; all other ids become -1.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foveamap.data import Drive, Frame, save_drive

SOURCE_TO_CLASS = {
    0: 0,  # drivable surface
    1: 1,  # sidewalk / flat
    3: 2,  # terrain
    4: 3,  # vegetation
    5: 4,  # manmade / static
    6: 5,  # barrier / cone
    7: 6,  # vehicle
    8: 7,  # person
}


def _remap_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    mapped = np.full(labels.shape, -1, dtype=np.int8)
    for src, dst in SOURCE_TO_CLASS.items():
        mapped[labels == src] = dst
    return mapped


def convert(source: Path, name: str, hz: float) -> Drive:
    with source.open("rb") as fh:
        raw_frames = pickle.load(fh)
    if not isinstance(raw_frames, list) or not raw_frames:
        raise ValueError(f"{source}: expected a non-empty list of frame dicts")
    frames: list[Frame] = []
    for idx, item in enumerate(raw_frames):
        stamp = float(idx) / hz
        meta = item.get("meta") or {}
        if isinstance(meta, dict) and "timestamp" in meta:
            try:
                stamp = float(meta["timestamp"]) * 1e-6
            except (TypeError, ValueError):
                pass
        labels = _remap_labels(item["label"])
        moving = np.asarray(item["moving"], dtype=bool).reshape(-1)
        # Ignore motion flags on unlabelled points.
        moving = moving & (labels >= 0)
        frames.append(
            Frame(
                points=np.asarray(item["pts"], dtype=np.float32),
                intensity=np.asarray(item["inten"], dtype=np.float32),
                ring=np.asarray(item["ring"], dtype=np.int16),
                labels=labels,
                moving=moving,
                pose=np.asarray(item.get("pose", np.eye(4)), dtype=np.float64),
                timestamp=stamp,
            )
        )
    # Store timestamps relative to the first frame.
    if frames and frames[0].timestamp > 1_000_000:
        t0 = frames[0].timestamp
        for f in frames:
            f.timestamp -= t0
    return Drive(frames=frames, name=name, hz=hz)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", default=None)
    ap.add_argument("--hz", type=float, default=2.0)
    args = ap.parse_args()
    drive = convert(args.source, args.name or args.source.stem, args.hz)
    save_drive(args.out, drive)
    print(f"wrote {args.out} ({len(drive)} frames, {sum(len(f) for f in drive)} points)")


if __name__ == "__main__":
    main()
