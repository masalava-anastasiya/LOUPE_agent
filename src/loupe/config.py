"""Load project configuration from YAML plus environment variables.

Secrets (GEMINI_API_KEY, HF_TOKEN) are only ever read from the environment
(optionally populated from a local, gitignored `.env`), never from YAML.
"""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


@dataclass
class Config:
    """Typed view over the YAML config. `raw` holds the full parsed dict."""

    seed: int
    paths: dict[str, Path]
    planner_model: str
    analyzer_model: str
    subset_size: int
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def gemini_api_key(self) -> str | None:
        """Gemini API key from the environment (None if unset)."""
        return os.environ.get("GEMINI_API_KEY")

    @property
    def hf_token(self) -> str | None:
        """Hugging Face token from the environment (None if unset)."""
        return os.environ.get("HF_TOKEN")


def _load_dotenv() -> None:
    """Populate os.environ from REPO_ROOT/.env if python-dotenv and the file exist."""
    env_file = REPO_ROOT / ".env"
    if not env_file.exists():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        logger.warning(".env found but python-dotenv not installed; skipping")
        return
    load_dotenv(env_file, override=False)


def load_config(path: str | Path | None = None) -> Config:
    """Load YAML config (default: configs/default.yaml) and resolve paths.

    Relative paths in the `paths:` section are resolved against the repo root.
    """
    _load_dotenv()
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with cfg_path.open() as f:
        raw = yaml.safe_load(f)
    paths = {k: (REPO_ROOT / v).resolve() for k, v in raw.get("paths", {}).items()}
    return Config(
        seed=int(raw.get("seed", 0)),
        paths=paths,
        planner_model=raw["models"]["planner_model"],
        analyzer_model=raw["models"]["analyzer_model"],
        subset_size=int(raw.get("eval", {}).get("subset_size", 30)),
        raw=raw,
    )


def set_seed(seed: int) -> None:
    """Seed python, numpy and (if installed) torch RNGs."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
