"""Assemble the static replay dashboard into site/."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "site")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "style.css", "app.js"):
        src = ROOT / "dashboard" / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, out / name)
    data = out / "data" / "dashboard.json"
    if not data.exists():
        raise FileNotFoundError(
            f"dashboard data missing at {data}; run scripts/benchmark.py first"
        )
    print(f"built {out / 'index.html'}")
    print(f"data: {data}")


if __name__ == "__main__":
    main()
