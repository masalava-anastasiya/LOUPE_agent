"""Index every slide in the remote HANCOCK archives (no slide downloads).

Reads only each zip's central directory over HTTP range requests and writes
outputs/subset/slide_index.csv with one row per slide:
archive, member, filename, kind, patient_id, file_size, compress_size, header_offset, crc.

Usage: python scripts/build_slide_index.py [--config ...] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
from pathlib import Path

from loupe.config import load_config, set_seed
from loupe.data.remote_zip import list_members

logger = logging.getLogger("build_slide_index")

ARCHIVES = [
    "WSI_PrimaryTumor_Oropharynx_Part1", "WSI_PrimaryTumor_Oropharynx_Part2",
    "WSI_PrimaryTumor_OralCavity", "WSI_PrimaryTumor_Larynx", "WSI_PrimaryTumor_Hypopharynx",
    "WSI_PrimaryTumor_CUP", "WSI_LymphNode", "TMA_TumorCenter", "TMA_InvasionFront",
]
_PID = re.compile(r"_(\d{3})(?:[_.]|$)")
FIELDS = ["archive", "member", "filename", "kind", "patient_id", "file_size", "compress_size",
          "header_offset", "crc", "compress_type"]


def classify(archive: str, filename: str) -> tuple[str, str | None]:
    """Return (kind, patient_id) for a slide file; TMA slides hold many patients (id None)."""
    if archive.startswith("TMA_"):
        return archive, None
    kind = "PrimaryTumor_HE" if archive.startswith("WSI_PrimaryTumor") else "LymphNode_HE"
    m = _PID.search(filename)
    return kind, (m.group(1) if m else None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="index only the first N archives")
    ap.add_argument("--out", default="outputs/subset/slide_index.csv")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    set_seed(args.seed if args.seed is not None else cfg.seed)
    base = cfg.raw["hancock"]["base_url"]
    rows = []
    for arch in ARCHIVES[: args.limit]:
        for m in list_members(f"{base}{arch}.zip"):
            fname = Path(m.name).name
            kind, pid = classify(arch, fname)
            rows.append({"archive": arch, "member": m.name, "filename": fname, "kind": kind,
                         "patient_id": pid or "", "file_size": m.file_size,
                         "compress_size": m.compress_size, "header_offset": m.header_offset,
                         "crc": m.crc, "compress_type": m.compress_type})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    logger.info("wrote %d rows to %s", len(rows), out)


if __name__ == "__main__":
    main()
