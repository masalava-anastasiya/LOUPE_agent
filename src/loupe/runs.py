"""Output-directory naming shared by the run scripts, so non-default settings never overwrite old results.

`run_dir_name("agent")` with every setting at its default is just "agent" (the existing directories).
Suffixes, in this order, are added only for non-default settings:
- `_t{temperature:g}_s{seed}`  planner temperature or seed differs from the config default
- `_<analyzer>`                 analyzer other than the default `medgemma_4b`
- `_neutral`                    analyzer prompt mode other than `legacy`
- `_shift{K}`                   options cyclically shifted by K
"""

from __future__ import annotations

DEFAULT_ANALYZER = "medgemma_4b"


def run_dir_name(base: str, *, temperature: float | None = None, default_temperature: float = 0.0,
                 seed: int | None = None, default_seed: int = 0, analyzer: str | None = None,
                 option_shift: int = 0, prompt_mode: str = "legacy") -> str:
    """Directory name for one run (see module docstring)."""
    name = base
    t = default_temperature if temperature is None else float(temperature)
    s = default_seed if seed is None else int(seed)
    if t != default_temperature or s != default_seed:
        name += f"_t{t:g}_s{s}"
    if analyzer and analyzer != DEFAULT_ANALYZER:
        name += f"_{analyzer}"
    if prompt_mode and prompt_mode != "legacy":
        name += f"_{prompt_mode}"
    if option_shift:
        name += f"_shift{option_shift}"
    return name
