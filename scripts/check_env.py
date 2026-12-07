"""Report hardware, disk, and key library versions.

Usage: python scripts/check_env.py [--config configs/default.yaml] [--out outputs/env_report.json]
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import logging
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from loupe.config import load_config, set_seed

logger = logging.getLogger("check_env")

PACKAGES = [
    "torch", "transformers", "accelerate", "google-genai", "openslide-python", "openslide-bin",
    "pillow", "numpy", "pandas", "pyyaml", "pytest", "ruff", "matplotlib", "scipy",
    "statsmodels", "huggingface_hub",
]
DISK_FLAG_GB = 200


def package_versions() -> dict[str, str | None]:
    """Installed versions of the key packages (None if missing)."""
    out: dict[str, str | None] = {}
    for p in PACKAGES:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def gpu_info() -> dict:
    """nvidia-smi summary and torch device availability."""
    info: dict = {"nvidia_smi": None}
    if shutil.which("nvidia-smi"):
        q = "name,memory.total,driver_version"
        r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                           capture_output=True, text=True)
        info["nvidia_smi"] = r.stdout.strip() or r.stderr.strip()
    import torch

    info["torch_cuda_available"] = torch.cuda.is_available()
    info["torch_cuda_version"] = torch.version.cuda
    info["mps_available"] = torch.backends.mps.is_available()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu_name"] = p.name
        info["gpu_mem_gb"] = round(p.total_memory / 1e9, 1)
    return info


def disk_info(path: Path) -> dict:
    """Free/total disk (GB) at `path`, flagged if below DISK_FLAG_GB."""
    u = shutil.disk_usage(path)
    free = round(u.free / 1e9, 1)
    return {"path": str(path), "total_gb": round(u.total / 1e9, 1), "free_gb": free,
            "below_flag": free < DISK_FLAG_GB}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="unused; kept for CLI consistency")
    ap.add_argument("--out", default="outputs/env_report.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    set_seed(args.seed if args.seed is not None else cfg.seed)

    import openslide

    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "host": platform.node(),
        "packages": package_versions(),
        "openslide_library": openslide.__library_version__,
        "gpu": gpu_info(),
        "disk": disk_info(cfg.paths["data_dir"].parent),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    logger.info("env report:\n%s", json.dumps(report, indent=2))
    if report["disk"]["below_flag"]:
        logger.warning("Free disk %.1f GB < %d GB flag", report["disk"]["free_gb"], DISK_FLAG_GB)


if __name__ == "__main__":
    main()
