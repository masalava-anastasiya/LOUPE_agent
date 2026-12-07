"""End-to-end tool smoke test: open_slide -> 2 tissue cells -> get_crop -> analyze.

Saves the grid overlay, crops, answers and timings to outputs/smoke/. Also asks the same
question about the thumbnail, and measures slide-open time, crop time, analyzer latency
(first call includes CUDA warm-up) and peak GPU memory.

Usage: python scripts/smoke_tools.py --slide-id PrimaryTumor_HE_296 --question "..." \
       [--magnification 10] [--cells 2] [--mock] [--no-cache]
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

from loupe.config import load_config, set_seed
from loupe.tools.factory import build_analyzer, build_localizer, build_record_retriever

logger = logging.getLogger("smoke_tools")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="alias for --cells")
    ap.add_argument("--slide-id", required=True)
    ap.add_argument("--question", default="Describe the tissue. Is there invasive carcinoma? If so, what type?")
    ap.add_argument("--patient-id", default=None, help="also fetch the patient record (default: from slide id)")
    ap.add_argument("--magnification", type=float, default=10.0)
    ap.add_argument("--cells", type=int, default=2)
    ap.add_argument("--mock", action="store_true", help="use MockAnalyzer (no GPU)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out", default="outputs/smoke")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    set_seed(args.seed if args.seed is not None else cfg.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_cells = args.limit or args.cells

    loc, rr = build_localizer(cfg), build_record_retriever(cfg)
    analyzer = build_analyzer(cfg, mock=args.mock, use_cache=not args.no_cache)
    pid = args.patient_id or args.slide_id.rsplit("_", 1)[-1]
    record = rr.get_patient_record(pid, ["demographics", "pathology"])

    t0 = time.time()
    slide = loc.open_slide(args.slide_id)
    open_s = time.time() - t0
    if "error" in slide:
        raise SystemExit(f"open_slide failed: {slide['error']}")
    frac = slide["grid"]["tissue_fraction"]
    cells = sorted(frac, key=lambda c: -frac[c])[:n_cells]
    shutil.copy(slide["grid_overlay_path"], out_dir / f"{args.slide_id}_grid_overlay.png")

    peak = _reset_peak()
    results = {"slide_id": args.slide_id, "question": args.question, "record": record,
               "open_slide": slide, "open_slide_s": round(open_s, 3), "crops": []}
    thumb = analyzer.analyze(slide["thumbnail_path"], args.question)
    results["thumbnail_answer"] = thumb
    for cell in cells:
        for mag in (None, args.magnification):
            t1 = time.time()
            crop = loc.get_crop(args.slide_id, cell, magnification=mag)
            crop_s = time.time() - t1
            if "error" in crop:
                results["crops"].append({"cell": cell, "magnification": mag, **crop})
                continue
            dst = out_dir / f"{args.slide_id}_{crop['crop_id']}.png"
            shutil.copy(crop["path"], dst)
            ans = analyzer.analyze(crop["path"], args.question)
            results["crops"].append({**crop, "crop_s": round(crop_s, 3), "smoke_copy": str(dst), "analysis": ans})
    results["peak_gpu_mem_gb"] = peak()
    (out_dir / f"{args.slide_id}_smoke.json").write_text(json.dumps(results, indent=2))
    logger.info("open %.2fs | crops %s | analyzer latencies %s | peak GPU %s GB", open_s,
                [c.get("crop_s") for c in results["crops"]],
                [thumb.get("latency_s")] + [c.get("analysis", {}).get("latency_s") for c in results["crops"]],
                results["peak_gpu_mem_gb"])


def _reset_peak():
    """Reset CUDA peak-memory stats; return a function reading the peak in GB (None without CUDA)."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            return lambda: round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except ImportError:
        pass
    return lambda: None


if __name__ == "__main__":
    main()
