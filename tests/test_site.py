import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dashboard_data():
    data_path = ROOT / "site" / "data" / "dashboard.json"
    if not data_path.exists():
        pytest.skip("dashboard assets not built")
    return json.loads(data_path.read_text(encoding="utf-8"))


def test_dashboard_assets_exist_for_every_frame_and_variant(dashboard_data):
    site = ROOT / "site"
    for name in ("index.html", "app.js", "style.css"):
        assert (site / name).is_file(), name
    frames = dashboard_data["frames"]
    assert len(frames) == dashboard_data["n_frames"] > 0
    variants = [v["id"] for v in dashboard_data["variants"]]
    assert variants == [
        "pred_semantic",
        "gt_semantic",
        "pred_height",
        "gt_height",
    ]
    for frame in frames:
        for variant in variants:
            image = site / "data" / f"{frame['stem']}_{variant}.png"
            assert image.is_file(), image
            assert image.stat().st_size > 0


def test_dashboard_resolves_frame_images_under_data_directory():
    js = (ROOT / "site" / "app.js").read_text(encoding="utf-8")
    # Frame stems are relative to site/data (e.g. "frames/frame_000"),
    # while the dashboard is served from site/.
    assert "data/${frame.stem}" in js
