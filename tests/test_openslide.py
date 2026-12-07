"""OpenSlide (not the PIL fallback) opens a tiny synthetic tiled pyramidal TIFF."""

from pathlib import Path

import numpy as np
import openslide

from conftest import write_pyramid_tiff


def test_openslide_opens_synthetic(tmp_path: Path) -> None:
    rgb = np.random.default_rng(0).integers(0, 255, (1024, 1024, 3), dtype=np.uint8)
    p = write_pyramid_tiff(tmp_path / "synthetic.tiff", rgb, mpp=0.5)
    slide = openslide.OpenSlide(str(p))  # raises if OpenSlide cannot read it (no silent fallback)
    assert slide.dimensions == (1024, 1024)
    assert slide.level_count == 3 and slide.level_downsamples == (1.0, 4.0, 16.0)
    assert float(slide.properties[openslide.PROPERTY_NAME_MPP_X]) == 0.5
    assert slide.read_region((0, 0), 0, (64, 64)).size == (64, 64)
    assert slide.get_thumbnail((64, 64)).size[0] <= 64
