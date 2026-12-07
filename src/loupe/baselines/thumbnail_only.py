"""Baseline (a): MedGemma answers each MCQ from one low-magnification image (no tools, no planner).

Image modes:
- "thumbnail": the localizer's thumbnail of the original WSI (longest side `tools.thumb_max`).
- "mtbbench_image": MTBBench's own downsampled whole-slide JPG (PrimaryTumor_HE_<id>.jpg).
- "text_only": no image (estimates how much the image matters).
- "blank_image": a uniform white 1024x1024 image with the thumbnail prompt (image-reliance control).
The prompt lists the options and asks for a single letter; output is parsed with
`eval.metrics.parse_letter` and both raw and parsed answers are kept.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable

from loupe.eval.metrics import parse_letter
from loupe.tools.image_analyzer import Analyzer

PREAMBLE = {
    "thumbnail": ("The image is a low-magnification thumbnail of an H&E-stained whole-slide image of the "
                  "primary tumor resection from a head and neck cancer patient."),
    "mtbbench_image": ("The image is a low-magnification view of an H&E-stained whole-slide image of the "
                       "primary tumor resection from a head and neck cancer patient."),
    "blank_image": ("The image is a low-magnification thumbnail of an H&E-stained whole-slide image of the "
                    "primary tumor resection from a head and neck cancer patient."),
    "text_only": ("No image is available. The question concerns the H&E-stained primary tumor resection "
                  "of a head and neck cancer patient."),
}
PROMPT_TEMPLATE = ("{preamble}\n\nQuestion: {stem}\n\nOptions:\n{options}\n\n"
                   "Respond with only the letter of the single best option.")


def build_prompt(q: dict, mode: str) -> str:
    """Fill PROMPT_TEMPLATE for one manifest question."""
    options = "\n".join(f"{k}) {v}" for k, v in q["options"].items())
    return PROMPT_TEMPLATE.format(preamble=PREAMBLE[mode], stem=q["stem"], options=options)


def prompt_hash(prompt: str, image_path: str | None) -> str:
    """Short hash identifying the exact prompt + image reference."""
    return hashlib.sha256(f"{prompt}\n{image_path}".encode()).hexdigest()[:16]


def single_scc_option(q: dict) -> bool:
    """True if exactly one option names squamous cell carcinoma (Q0 'easy' stratum)."""
    return sum(bool(re.search(r"squamous|\bSCC\b", t, re.I)) for t in q["options"].values()) == 1


def predict(q: dict, mode: str, image_for: Callable[[dict], str | None], analyzer: Analyzer) -> dict:
    """Run one question; returns a predictions.jsonl record."""
    image = image_for(q) if mode != "text_only" else None
    prompt = build_prompt(q, mode)
    out = analyzer.analyze(image, prompt)
    raw = out.get("answer", "")
    parsed = parse_letter(raw, list(q["options"])) if "error" not in out else None
    return {
        "qid": q["qid"], "patient_id": q["patient_id"], "question_type": q["question_type"], "mode": mode,
        "image_path": image, "prompt_hash": prompt_hash(prompt, image), "prompt": prompt,
        "raw_output": raw, "error": out.get("error"), "parsed": parsed, "parse_ok": parsed is not None,
        "ground_truth": q["answer_letter"], "correct": parsed == q["answer_letter"],
        "n_options": len(q["options"]), "single_scc_option": q["question_type"] == "HE_histologic_type"
        and single_scc_option(q), "latency_s": out.get("latency_s"), "new_tokens": out.get("new_tokens"),
        "cached": out.get("cached"), "model": out.get("model"),
    }
