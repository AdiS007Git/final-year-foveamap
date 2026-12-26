"""Generate a synthetic drive for demos or quick tests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from foveamap.data import drive_stats, make_synthetic_drive, save_drive


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic/synthetic_street.npz"))
    ap.add_argument("--frames", type=int, default=36)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hz", type=float, default=2.0)
    args = ap.parse_args()
    drive = make_synthetic_drive(args.frames, args.seed, args.hz)
    save_drive(args.out, drive)
    print(drive_stats(drive))


if __name__ == "__main__":
    main()
