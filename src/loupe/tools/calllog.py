"""Append-only JSONL log of every tool call (inputs, outputs, latency) for auditability."""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def json_safe(obj: Any) -> Any:
    """Recursively convert NaN to None and Paths/other objects to JSON-serialisable values."""
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, str | int | float | bool):
        return obj
    return str(obj)


class CallLog:
    """Writes one JSON line per tool call to `path` (None disables file logging)."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, tool: str, inputs: dict, outputs: dict, latency_s: float) -> None:
        """Log one call (also to the python logger at INFO)."""
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "tool": tool, "inputs": json_safe(inputs),
                 "outputs": json_safe(outputs), "latency_s": round(latency_s, 4)}
        logger.info("%s(%s) -> %.3fs", tool, entry["inputs"], latency_s)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(entry) + "\n")
