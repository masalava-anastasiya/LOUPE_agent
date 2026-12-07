"""Tool 2: OpenSlide WSI thumbnail + grid, and crops of grid cells at a chosen magnification.

Grid cells are named like a chessboard: rows A.. (top to bottom), columns 1.. (left to right),
e.g. "C5". Tissue is detected on the thumbnail with Otsu's threshold on HSV saturation; cells
whose tissue fraction is below `tissue_min_frac` are flagged as background.

Crops:
- magnification=None (and level=None): the whole grid cell, fitted into out_size x out_size
  (aspect preserved, white padding).
- magnification=m: a square field of view of out_size px at m-x, centred on the tissue
  centroid inside the cell (falls back to the cell centre). Native magnification comes from
  the slide's objective power, else 10 / mpp.
Outputs reference images by path; images are written to <out_dir>/<slide_id>/.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from loupe.tools.calllog import CallLog

SLIDE_EXTS = (".svs", ".tif", ".tiff", ".ndpi", ".mrxs")


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold for values in [0, 1]."""
    hist, edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    p = hist.astype(float) / max(hist.sum(), 1)
    w0 = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu[-1] * w0 - mu) ** 2 / (w0 * (1 - w0))
    return float(edges[int(np.nanargmax(np.nan_to_num(between, nan=-1))) + 1])


def tissue_mask(rgb: np.ndarray, min_threshold: float = 0.05) -> np.ndarray:
    """Boolean tissue mask: saturation above Otsu (at least `min_threshold`), excluding black."""
    x = rgb.astype(float) / 255
    mx, mn = x.max(-1), x.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    thr = max(otsu_threshold(sat), min_threshold)
    return (sat > thr) & (mx > 0.15)


def cell_name(row: int, col: int) -> str:
    """(2, 4) -> 'C5'."""
    return f"{chr(ord('A') + row)}{col + 1}"


def parse_cell(cell_id: str, rows: int, cols: int) -> tuple[int, int]:
    """'C5' -> (2, 4); raises ValueError if malformed or out of range."""
    s = str(cell_id).strip().upper()
    if len(s) < 2 or not s[0].isalpha() or not s[1:].isdigit():
        raise ValueError(f"cell id '{cell_id}' must look like 'C5'")
    r, c = ord(s[0]) - ord("A"), int(s[1:]) - 1
    if not (0 <= r < rows and 0 <= c < cols):
        raise ValueError(f"cell id '{cell_id}' outside grid A1..{cell_name(rows - 1, cols - 1)}")
    return r, c


@dataclass
class _SlideState:
    slide: Any
    path: Path
    level0: tuple[int, int]
    native_mag: float | None
    mpp: float | None
    mask: np.ndarray
    tissue_frac: dict[str, float]


class ImageLocalizer:
    """Open WSIs, expose a tissue-aware grid, and cut crops at requested magnification."""

    def __init__(self, slides_dir: str | Path, out_dir: str | Path, thumb_max: int = 1024,
                 grid_rows: int = 8, grid_cols: int = 8, crop_size: int = 896,
                 tissue_min_frac: float = 0.05, slide_paths: dict[str, str | Path] | None = None,
                 call_log: CallLog | None = None) -> None:
        if not (1 <= grid_rows <= 26 and grid_cols >= 1):
            raise ValueError("grid_rows must be in 1..26 and grid_cols >= 1")
        self.slides_dir, self.out_dir = Path(slides_dir), Path(out_dir)
        self.thumb_max, self.rows, self.cols = thumb_max, grid_rows, grid_cols
        self.crop_size, self.tissue_min_frac = crop_size, tissue_min_frac
        self.slide_paths = {k: Path(v) for k, v in (slide_paths or {}).items()}
        self.log = call_log or CallLog(None)
        self._state: dict[str, _SlideState] = {}

    # ---------- public tool functions ----------
    def open_slide(self, slide_id: str) -> dict:
        """Thumbnail + grid description for a slide (errors returned as {'error': ...})."""
        t0 = time.time()
        try:
            out = self._open(slide_id)
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {e}"}
        self.log.record("open_slide", {"slide_id": slide_id}, out, time.time() - t0)
        return out

    def get_crop(self, slide_id: str, cell_id: str, magnification: float | None = None,
                 level: int | None = None, out_size: int | None = None) -> dict:
        """Crop one grid cell (see module docstring); errors returned as {'error': ...}."""
        t0 = time.time()
        inputs = {"slide_id": slide_id, "cell_id": cell_id, "magnification": magnification,
                  "level": level, "out_size": out_size}
        try:
            out = self._crop(slide_id, cell_id, magnification, level, out_size or self.crop_size)
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {e}"}
        self.log.record("get_crop", inputs, out, time.time() - t0)
        return out

    # ---------- internals ----------
    def _resolve(self, slide_id: str) -> Path:
        if slide_id in self.slide_paths:
            return self.slide_paths[slide_id]
        for ext in SLIDE_EXTS:
            hits = sorted(self.slides_dir.rglob(f"{slide_id}{ext}"))
            if hits:
                return hits[0]
        raise FileNotFoundError(f"slide '{slide_id}' not found under {self.slides_dir}")

    def _load(self, slide_id: str) -> _SlideState:
        if slide_id in self._state:
            return self._state[slide_id]
        import openslide

        path = self._resolve(slide_id)
        s = openslide.OpenSlide(str(path))
        p = s.properties
        mpp = float(p[openslide.PROPERTY_NAME_MPP_X]) if openslide.PROPERTY_NAME_MPP_X in p else None
        obj = p.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)
        native = float(obj) if obj else (10.0 / mpp if mpp else None)
        thumb = np.asarray(s.get_thumbnail((self.thumb_max, self.thumb_max)).convert("RGB"))
        mask = tissue_mask(thumb)
        th, tw = mask.shape
        frac = {cell_name(r, c): float(mask[r * th // self.rows:(r + 1) * th // self.rows,
                                            c * tw // self.cols:(c + 1) * tw // self.cols].mean())
                for r in range(self.rows) for c in range(self.cols)}
        st = _SlideState(s, path, s.dimensions, native, mpp, mask, frac)
        self._state[slide_id] = st
        out = self.out_dir / slide_id
        out.mkdir(parents=True, exist_ok=True)
        Image.fromarray(thumb).save(out / "thumbnail.png")
        self._overlay(thumb, frac).save(out / "grid_overlay.png")
        return st

    def _overlay(self, thumb: np.ndarray, frac: dict[str, float]) -> Image.Image:
        img = Image.fromarray(thumb).convert("RGB")
        d = ImageDraw.Draw(img)
        h, w = thumb.shape[:2]
        for r in range(self.rows):
            for c in range(self.cols):
                box = (c * w // self.cols, r * h // self.rows, (c + 1) * w // self.cols - 1,
                       (r + 1) * h // self.rows - 1)
                tissue = frac[cell_name(r, c)] >= self.tissue_min_frac
                d.rectangle(box, outline=(0, 160, 0) if tissue else (170, 170, 170), width=2 if tissue else 1)
                d.text((box[0] + 3, box[1] + 2), cell_name(r, c), fill=(0, 0, 0) if tissue else (150, 150, 150))
        return img

    def _open(self, slide_id: str) -> dict:
        st = self._load(slide_id)
        w, h = st.level0
        cells = [cell_name(r, c) for r in range(self.rows) for c in range(self.cols)]
        tissue = [c for c in cells if st.tissue_frac[c] >= self.tissue_min_frac]
        out = self.out_dir / slide_id
        return {
            "slide_id": slide_id, "thumbnail_path": str(out / "thumbnail.png"),
            "grid_overlay_path": str(out / "grid_overlay.png"), "level0_size": [w, h],
            "level_count": st.slide.level_count, "mpp": st.mpp,
            "native_magnification": round(st.native_mag, 2) if st.native_mag else None,
            "grid": {"rows": self.rows, "cols": self.cols, "cell_ids": cells,
                     "cell_size_level0": [w // self.cols, h // self.rows],
                     "tissue_cells": tissue,
                     "tissue_fraction": {c: round(st.tissue_frac[c], 3) for c in tissue}},
        }

    def _cell_box(self, st: _SlideState, r: int, c: int) -> tuple[int, int, int, int]:
        w, h = st.level0
        x0, y0 = c * w // self.cols, r * h // self.rows
        return x0, y0, (c + 1) * w // self.cols - x0, (r + 1) * h // self.rows - y0

    def _tissue_centre(self, st: _SlideState, r: int, c: int) -> tuple[float, float]:
        """Tissue centroid of the cell in level-0 coordinates (cell centre if no tissue)."""
        th, tw = st.mask.shape
        y0, y1, x0, x1 = r * th // self.rows, (r + 1) * th // self.rows, c * tw // self.cols, (c + 1) * tw // self.cols
        ys, xs = np.nonzero(st.mask[y0:y1, x0:x1])
        sx, sy = st.level0[0] / tw, st.level0[1] / th
        if len(xs) == 0:
            return (x0 + x1) / 2 * sx, (y0 + y1) / 2 * sy
        return (x0 + xs.mean() + 0.5) * sx, (y0 + ys.mean() + 0.5) * sy

    def _crop(self, slide_id: str, cell_id: str, magnification: float | None, level: int | None,
              out_size: int) -> dict:
        st = self._load(slide_id)
        r, c = parse_cell(cell_id, self.rows, self.cols)
        cell = cell_name(r, c)
        if not 64 <= out_size <= 4096:
            raise ValueError("out_size must be in 64..4096")
        if level is not None:
            if not 0 <= level < st.slide.level_count:
                raise ValueError(f"level must be in 0..{st.slide.level_count - 1}")
            if st.native_mag is None:
                raise ValueError("slide has no magnification metadata; use magnification=None")
            magnification = st.native_mag / st.slide.level_downsamples[level]
        if magnification is None:
            x, y, w, h = self._cell_box(st, r, c)
            label = "cell"
        else:
            if st.native_mag is None:
                raise ValueError("slide has no magnification metadata; use magnification=None")
            if not 0 < magnification <= st.native_mag * 1.001:
                raise ValueError(f"magnification must be in (0, {st.native_mag:.1f}]")
            side = int(round(out_size * st.native_mag / magnification))
            cx, cy = self._tissue_centre(st, r, c)
            W, H = st.level0
            w = h = min(side, W, H)
            x, y = int(min(max(cx - w / 2, 0), W - w)), int(min(max(cy - h / 2, 0), H - h))
            label = f"{magnification:g}x"
        img = self._read(st, x, y, w, h, out_size)
        crop_id = f"{cell}_{label}_{out_size}"
        path = self.out_dir / slide_id / f"{crop_id}.png"
        img.save(path)
        scale = max(w, h) / out_size
        eff_mag = st.native_mag / scale if st.native_mag else None
        return {"crop_id": crop_id, "slide_id": slide_id, "cell_id": cell, "path": str(path),
                "region_in_level0": {"x": x, "y": y, "w": w, "h": h}, "out_size": out_size,
                "effective_magnification": round(eff_mag, 2) if eff_mag else None,
                "effective_mpp": round(st.mpp * scale, 3) if st.mpp else None,
                "field_of_view_um": round(st.mpp * max(w, h), 1) if st.mpp else None,
                "cell_tissue_fraction": round(st.tissue_frac[cell], 3)}

    @staticmethod
    def _read(st: _SlideState, x: int, y: int, w: int, h: int, out_size: int) -> Image.Image:
        """Read region (level-0 coords) at the best pyramid level and fit it into out_size^2."""
        lvl = st.slide.get_best_level_for_downsample(max(w, h) / out_size)
        ds = st.slide.level_downsamples[lvl]
        region = st.slide.read_region((x, y), lvl, (max(1, int(w / ds)), max(1, int(h / ds))))
        bg = Image.new("RGB", region.size, (255, 255, 255))
        bg.paste(region, mask=region.split()[3])
        k = out_size / max(bg.size)
        bg = bg.resize((max(1, round(bg.width * k)), max(1, round(bg.height * k))), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (out_size, out_size), (255, 255, 255))
        canvas.paste(bg, ((out_size - bg.width) // 2, (out_size - bg.height) // 2))
        return canvas
