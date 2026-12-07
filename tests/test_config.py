"""Config loading and package import (no network/GPU)."""

from pathlib import Path

import loupe
from loupe.config import load_config, set_seed


def test_import() -> None:
    assert loupe.__version__


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg.seed == 0
    assert cfg.analyzer_model == "google/medgemma-4b-it"
    assert cfg.planner_model  # configurable, non-empty
    assert all(isinstance(p, Path) and p.is_absolute() for p in cfg.paths.values())


def test_set_seed_reproducible() -> None:
    import numpy as np

    set_seed(0)
    a = np.random.rand(3)
    set_seed(0)
    assert (a == np.random.rand(3)).all()
