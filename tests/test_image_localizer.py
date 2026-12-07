"""Image localizer on a synthetic pyramidal TIFF (no real slide, no GPU)."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import write_pyramid_tiff
from loupe.tools.image_localizer import ImageLocalizer, otsu_threshold, parse_cell

SIZE = 2048
MPP = 0.25  # -> native magnification 10 / 0.25 = 40x


@pytest.fixture(scope="module")
def slide_dir(tmp_path_factory) -> Path:
    """2048^2 white slide with a pink 'tissue' block in the top-left quadrant."""
    d = tmp_path_factory.mktemp("slides")
    rng = np.random.default_rng(0)
    img = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
    blob = rng.integers(0, 40, (900, 900, 3), dtype=np.uint8)
    img[100:1000, 100:1000] = np.array([200, 110, 170], dtype=np.uint8) + blob // 2
    write_pyramid_tiff(d / "synth.tiff", img, mpp=MPP)
    return d


@pytest.fixture
def loc(slide_dir: Path, tmp_path: Path) -> ImageLocalizer:
    return ImageLocalizer(slide_dir, tmp_path / "crops", thumb_max=512, grid_rows=4, grid_cols=4, crop_size=256)


def test_open_slide_grid_and_tissue(loc: ImageLocalizer) -> None:
    out = loc.open_slide("synth")
    assert out["level0_size"] == [SIZE, SIZE]
    g = out["grid"]
    assert (g["rows"], g["cols"]) == (4, 4) and len(g["cell_ids"]) == 16 and g["cell_ids"][0] == "A1"
    assert set(g["tissue_cells"]) == {"A1", "A2", "B1", "B2"}  # blob covers the top-left 2x2 cells
    assert "D4" not in g["tissue_cells"]
    assert Path(out["grid_overlay_path"]).exists() and Path(out["thumbnail_path"]).exists()
    assert out["native_magnification"] == pytest.approx(40, rel=0.01)


def test_crop_whole_cell(loc: ImageLocalizer) -> None:
    out = loc.get_crop("synth", "b2")
    assert out["cell_id"] == "B2"
    assert out["region_in_level0"] == {"x": 512, "y": 512, "w": 512, "h": 512}
    assert Image.open(out["path"]).size == (256, 256)
    assert out["effective_magnification"] == pytest.approx(20, rel=0.01)


def test_crop_magnification_in_bounds(loc: ImageLocalizer) -> None:
    out = loc.get_crop("synth", "A1", magnification=40)
    reg = out["region_in_level0"]
    assert reg["w"] == reg["h"] == 256  # out_size at native magnification
    assert 0 <= reg["x"] and reg["x"] + reg["w"] <= SIZE and 0 <= reg["y"] and reg["y"] + reg["h"] <= SIZE
    assert 100 <= reg["x"] + 128 <= 512  # centred on tissue inside A1
    assert Image.open(out["path"]).size == (256, 256)
    edge = loc.get_crop("synth", "D4", magnification=5)  # 2048-px field, clamped to the slide
    assert edge["region_in_level0"] == {"x": 0, "y": 0, "w": SIZE, "h": SIZE}


def test_errors_are_dicts(loc: ImageLocalizer) -> None:
    assert "outside grid" in loc.get_crop("synth", "E1")["error"]
    assert "look like" in loc.get_crop("synth", "11")["error"]
    assert "magnification must be" in loc.get_crop("synth", "A1", magnification=80)["error"]
    assert "not found" in loc.open_slide("nope")["error"]


def test_helpers() -> None:
    assert parse_cell("c5", 8, 8) == (2, 4)
    vals = np.concatenate([np.full(500, 0.1), np.full(500, 0.8)])
    assert 0.1 < otsu_threshold(vals) < 0.8
