"""Question splits shared by the scripts (moved unchanged from scripts/conch_direct.py).

test = the original 30 questions (outputs/subset/subset_manifest.json); dev = subset_manifest_100.json questions
after its first n_original entries (the 22 dev questions). With `root` (the mock environment), root/manifest.json and
root/manifest_100.json are used instead.
"""

from __future__ import annotations

import json
from pathlib import Path

from loupe.config import REPO_ROOT


def split_questions(split: str, root: Path | None = None) -> list[dict]:
    """Questions of the dev or test split (no labels are hidden here; callers decide what they read)."""
    test_f = root / "manifest.json" if root else REPO_ROOT / "outputs/subset/subset_manifest.json"
    full_f = root / "manifest_100.json" if root else REPO_ROOT / "outputs/subset/subset_manifest_100.json"
    if split == "test":
        return json.loads(test_f.read_text())["questions"]
    if split != "dev":
        raise ValueError(f"split must be dev or test, got {split!r}")
    m = json.loads(full_f.read_text())
    return m["questions"][m["n_original"]:]
