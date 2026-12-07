"""VLM-direct baseline: the analyzer answers the MCQ on each of the frozen CONCH-direct crops; majority vote.

Crops: the same top-K tissue cells and magnification per question type as frozen CONCH-direct
(configs/conch_frozen.yaml; loupe.baselines.conch_direct.crops_for). Prompt: thumbnail_only.PROMPT_TEMPLATE with a
crop preamble (vlm_direct.crop_preamble). Parsing: the last \\boxed{X} if present (OctoMed's answer format), else
eval.metrics.parse_letter. Vote: most frequent parsed letter; ties go to the earliest letter (A before B ...);
no parsed letter -> None.
"""

from __future__ import annotations

import re
from collections import Counter

from loupe.baselines.thumbnail_only import PROMPT_TEMPLATE
from loupe.eval.metrics import parse_letter

_BOXED = re.compile(r"\\boxed\{\s*\(?([A-Za-z])\)?[^}]*\}")


def crop_prompt(q: dict, magnification: float, preamble: str) -> str:
    """The MCQ prompt for one crop."""
    options = "\n".join(f"{k}) {v}" for k, v in q["options"].items())
    return PROMPT_TEMPLATE.format(preamble=preamble.format(magnification=f"{magnification:g}"), stem=q["stem"],
                                  options=options)


def parse_answer(raw: str | None, letters: list[str]) -> str | None:
    """Letter from a model answer: last \\boxed{X}, else parse_letter."""
    boxed = _BOXED.findall(raw or "")
    if boxed and boxed[-1].upper() in letters:
        return boxed[-1].upper()
    return parse_letter(raw or "", letters)


def majority_vote(parsed: list[str | None]) -> str | None:
    """Most frequent letter; ties -> earliest letter; None if nothing parsed."""
    votes = Counter(p for p in parsed if p)
    if not votes:
        return None
    best = max(votes.values())
    return sorted(k for k, v in votes.items() if v == best)[0]
