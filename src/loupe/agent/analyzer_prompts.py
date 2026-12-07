"""Analyzer prompt modes: `legacy` (original suffix, unchanged) and `neutral` (FINAL-line verdicts).

neutral: the planner's (or router's) question is wrapped in `neutral_template` from configs/analyzer_prompts.yaml
and the answer's last `FINAL: PRESENT | ABSENT | CANNOT DETERMINE` line is parsed into a verdict.
Polarity check (finding in perineural / vascular / lymphovascular): two fixed questions (positive and negative
wording) are asked and combined by `combine_polarity`; both raw answers are returned. One tool call in total.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from loupe.config import REPO_ROOT

LEGACY_SUFFIX = "\n\nAnswer concisely in at most three sentences."  # == toolbox.ANALYZER_SUFFIX
PROMPT_MODES = ("legacy", "neutral")
FINDINGS = ("perineural", "vascular", "lymphovascular")
_FINAL = re.compile(r"FINAL\s*[:\-]?\s*\**\s*(PRESENT|ABSENT|CANNOT\s*(?:BE\s*)?DETERMINE[D]?|UNDETERMINED)",
                    re.I)
_VERDICT = {"present": "present", "absent": "absent"}


def load_prompts(path: str | Path | None = None) -> dict:
    """configs/analyzer_prompts.yaml (or `path`)."""
    return yaml.safe_load(Path(path or REPO_ROOT / "configs/analyzer_prompts.yaml").read_text())


def wrap_neutral(question: str, prompts: dict) -> str:
    """The neutral-mode analyzer prompt for one question."""
    return prompts["neutral_template"].format(question=question.strip())


def parse_verdict(answer: str | None) -> str:
    """Last FINAL line -> present / absent / undetermined; 'unparsed' if there is none."""
    hits = _FINAL.findall(answer or "")
    if not hits:
        return "unparsed"
    v = re.sub(r"\s+", " ", hits[-1].lower())
    return _VERDICT.get(v, "undetermined")


def combine_polarity(positive: str, negative: str) -> str:
    """Positive question 'Is there X?' and negative 'Is this field free of X?' -> one verdict."""
    if positive == "present" and negative == "absent":
        return "present"
    if positive == "absent" and negative == "present":
        return "absent"
    return "undetermined"


def polarity_questions(finding: str, prompts: dict) -> tuple[str, str]:
    """(positive, negative) fixed questions for a finding (unwrapped)."""
    pol = prompts["polarity"]
    text = pol["finding_text"][finding]
    return pol["positive"].format(finding_text=text), pol["negative"].format(finding_text=text)


def ask(analyzer, image_path: str, question: str, prompts: dict, finding: str | None = None) -> tuple[dict, dict]:
    """Neutral-mode analyzer call(s) -> (observation fields, detail). Errors -> ({"error": ...}, detail)."""
    if finding is None:
        out = analyzer.analyze(image_path, wrap_neutral(question, prompts))
        if "error" in out:
            return {"error": out["error"]}, out
        return {"answer": out["answer"], "verdict": parse_verdict(out["answer"])}, out
    if finding not in FINDINGS:
        return {"error": f"unknown finding '{finding}'; valid: {list(FINDINGS)}"}, {}
    pos_q, neg_q = polarity_questions(finding, prompts)
    pos = analyzer.analyze(image_path, wrap_neutral(pos_q, prompts))
    neg = analyzer.analyze(image_path, wrap_neutral(neg_q, prompts))
    detail = {"positive": pos, "negative": neg, "positive_question": pos_q, "negative_question": neg_q}
    err = pos.get("error") or neg.get("error")
    if err:
        return {"error": err}, detail
    pv, nv = parse_verdict(pos["answer"]), parse_verdict(neg["answer"])
    return {"answer": pos["answer"], "verdict": combine_polarity(pv, nv), "finding": finding,
            "positive_answer": pos["answer"], "negative_answer": neg["answer"],
            "positive_verdict": pv, "negative_verdict": nv}, detail
