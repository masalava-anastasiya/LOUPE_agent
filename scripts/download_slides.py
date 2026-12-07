"""Download only the subset's slides from the remote HANCOCK zips, then verify with OpenSlide.

Each slide is streamed out of its archive with HTTP range requests (decompressed on the
fly, CRC32-checked). Already-present slides with the right size are skipped. Writes
outputs/subset/slide_report.json with per-slide size, download time, level-0 dimensions,
level count, MPP and objective power.

Usage: python scripts/download_slides.py [--config ...] [--limit N] [--workers 3]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from loupe.config import REPO_ROOT, load_config, set_seed
from loupe.data.remote_zip import ZipMember, extract_member

logger = logging.getLogger("download_slides")


def index_members(index_csv: Path, base_url: str) -> dict[str, ZipMember]:
    """Map archive member name -> ZipMember from the slide index CSV."""
    with index_csv.open() as f:
        return {r["member"]: ZipMember(f"{base_url}{r['archive']}.zip", r["member"],
                                       int(r["file_size"]), int(r["compress_size"]),
                                       int(r["compress_type"]), int(r["header_offset"]),
                                       int(r["crc"])) for r in csv.DictReader(f)}


def openslide_info(path: Path) -> dict:
    """Level-0 dimensions, level count/downsamples, MPP and objective power of a slide."""
    import openslide

    s = openslide.OpenSlide(str(path))
    p = s.properties
    info = {"vendor": p.get(openslide.PROPERTY_NAME_VENDOR),
            "level0_dims": list(s.dimensions), "level_count": s.level_count,
            "level_downsamples": [round(d, 2) for d in s.level_downsamples],
            "mpp_x": p.get(openslide.PROPERTY_NAME_MPP_X), "mpp_y": p.get(openslide.PROPERTY_NAME_MPP_Y),
            "objective_power": p.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER)}
    s.read_region((0, 0), s.level_count - 1, (64, 64))  # touch pixel data
    s.close()
    return info


def fetch_one(m: ZipMember, dest: Path) -> dict:
    """Download (if needed) and verify one slide; never raises, records errors instead."""
    rec: dict = {"member": m.name, "path": str(dest.relative_to(REPO_ROOT)), "file_size": m.file_size,
                 "compress_size": m.compress_size}
    try:
        if dest.exists() and dest.stat().st_size == m.file_size:
            rec["download_s"], rec["skipped"] = 0.0, True
        else:
            t0 = time.time()
            extract_member(m, dest)
            rec["download_s"] = round(time.time() - t0, 1)
            logger.info("downloaded %s (%.2f GB) in %.0f s", dest.name, m.file_size / 1e9, rec["download_s"])
        rec.update(openslide_info(dest))
        rec["ok"] = True
    except Exception as e:
        rec["ok"], rec["error"] = False, f"{type(e).__name__}: {e}"
        logger.error("failed %s: %s", m.name, rec["error"])
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="download only the first N slides")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--manifest", default="outputs/subset/subset_manifest.json")
    ap.add_argument("--out", default="outputs/subset/slide_report.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    set_seed(args.seed if args.seed is not None else cfg.seed)
    members = index_members(cfg.paths["outputs_dir"] / "subset" / "slide_index.csv",
                            cfg.raw["hancock"]["base_url"])
    manifest = json.loads(Path(args.manifest).read_text())
    slides = {q["slide"]["member"]: REPO_ROOT / q["slide"]["local_path"] for q in manifest["questions"]}
    todo = list(slides.items())[: args.limit]
    logger.info("%d slides, %.1f GB to fetch (compressed)", len(todo),
                sum(members[k].compress_size for k, _ in todo) / 1e9)
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        report = list(ex.map(lambda kv: fetch_one(members[kv[0]], kv[1]), todo))
    summary = {"n_slides": len(report), "n_ok": sum(r["ok"] for r in report),
               "total_gb": round(sum(r["file_size"] for r in report) / 1e9, 2),
               "total_compressed_gb": round(sum(r["compress_size"] for r in report) / 1e9, 2),
               "wall_time_s": round(time.time() - t0, 1), "workers": args.workers, "slides": report}
    Path(args.out).write_text(json.dumps(summary, indent=2))
    logger.info("done: %d/%d ok, %.1f GB in %.0f s -> %s", summary["n_ok"], summary["n_slides"],
                summary["total_gb"], summary["wall_time_s"], args.out)


if __name__ == "__main__":
    main()
