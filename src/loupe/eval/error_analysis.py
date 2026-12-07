"""Error analysis of agent traces: automatic features + a documented rubric.

Rubric (primary failure source of a WRONG agent answer; one label, optional secondary):
- analyzer:  MedGemma asserted a finding that contradicts the ground truth (e.g. affirmed invasion
             the pathology report says is absent, or keratin pearls in a non-keratinizing / basaloid
             tumor), and the planner's answer follows those assertions.
- planner:   the analyzer answers on balance supported the correct option (or were inconclusive) but
             the planner chose otherwise: bad region selection, ignored evidence, or wrong reasoning.
- data:      the question is ambiguous / not answerable from the slide (configs/question_flags.yaml),
             and that, not the tools, explains the error.
- tool:      a tool error, crash or budget cutoff prevented gathering the needed evidence.
Secondary labels record contributing factors (e.g. planner asked only leading, single-hypothesis
questions; budget cutoff).

Primary labels come from reading each trace; the automatic
features and `suggest_label` here are supporting evidence and a consistency check, not ground truth.
"""

from __future__ import annotations

import re

NEGATIVE_OPTION = re.compile(r"\s*(no\b|none|there is no|neither)", re.I)
INVASION_TOPIC = re.compile(r"nerve|perineural|vessel|vascular|lymphovascular|invasion", re.I)
NEGATION = re.compile(r"\bthere (is|are) no\b|\bno (obvious|clear|definite)\b|\bno (evidence|sign)\b"
                      r"|\bnot (clearly |definitively )?(seen|present|identified|visible|evident|apparent)\b|\babsent\b"
                      r"|cannot definitively|difficult to definitively", re.I)
ASSERTION = re.compile(r"\b(evidence of|there is|there are|present|observed|visible|identified|infiltrat\w*)\b", re.I)
KERATIN = re.compile(r"keratin|intercellular bridge|squamous eddies", re.I)
SUBTYPE_TERMS = {"basaloid": re.compile(r"basaloid", re.I),
                 "nonkeratinizing": re.compile(r"non-?keratiniz", re.I)}
HN_TERMS = re.compile(r"oral|tongue|tonsil|pharyn|laryn|head and neck|neck|mouth|palate", re.I)
OTHER_ORGANS = re.compile(r"colon|rectum|bowel|intestin|gastrointestinal|stomach|gastric|liver|breast|thyroid|lung|"
                          r"kidney|prostate|uterus|cervix|ovary|pancrea|abdomen|bladder|skin", re.I)


def affirms(answer: str) -> bool:
    """True if a MedGemma answer affirms the asked-about finding (heuristic on its first sentence)."""
    a = answer.strip().lower()
    if a.startswith("yes"):
        return True
    first = re.split(r"(?<=[.!?])\s", a, maxsplit=1)[0]
    if a.startswith("no") or NEGATION.search(first):
        return False
    if ASSERTION.search(first):
        return True
    return not NEGATION.search(a) and bool(ASSERTION.search(a))  # first sentence uninformative


def invasion_present(q: dict) -> bool:
    """Ground truth of an invasion question: does the correct option assert presence?"""
    return not NEGATIVE_OPTION.match(q["answer_text"])


def analyzer_qas(trace: dict) -> list[dict]:
    """All successful analyze_image calls: image id, question, answer."""
    return [{"image_id": s["args"]["image_id"], "question": s["args"]["question"],
             "answer": s["observation"]["answer"]}
            for s in trace["steps"] if s["tool"] == "analyze_image" and (s.get("observation") or {}).get("answer")]


def trace_features(trace: dict, q: dict) -> dict:
    """Automatic per-trace features used to support manual labels."""
    qas = analyzer_qas(trace)
    f: dict = {"qid": trace["qid"], "question_type": q["question_type"], "ground_truth": q["answer_letter"],
               "predicted": trace["final"]["answer"], "answer_source": trace["final"]["source"],
               "n_analyzer_calls": len(qas), "tool_errors": trace["counts"]["tool_errors"],
               "llm_errors": trace["counts"]["llm_errors"],
               "budget_cutoff": trace["final"]["source"] == "forced_submit"
               or trace["counts"].get("budget_rejected_calls", 0) > 0}
    if q["question_type"] == "HE_invasion":
        topical = [x for x in qas if INVASION_TOPIC.search(x["question"]) and x["image_id"] != "thumbnail"]
        f["truth_invasion_present"] = invasion_present(q)
        f["affirm"] = sum(affirms(x["answer"]) for x in topical)
        f["deny"] = len(topical) - f["affirm"]
    else:
        kq = [x for x in qas if KERATIN.search(x["question"])]
        f["keratin_questions"] = len(kq)
        f["keratin_affirmed"] = sum(affirms(x["answer"]) for x in kq)
        asked = " ".join(x["question"] for x in qas)
        f["asked_about_other_subtypes"] = {k: bool(p.search(asked)) for k, p in SUBTYPE_TERMS.items()}
    return f


def suggest_label(f: dict, flags: dict) -> tuple[str, str]:
    """Heuristic primary label for a wrong answer (consistency check for the manual labels)."""
    if f["tool_errors"] or f["llm_errors"]:
        return "tool", "tool or LLM errors in trace"
    if f["question_type"] == "HE_invasion":
        wrong_direction = f["affirm"] > f["deny"] if not f["truth_invasion_present"] else f["deny"] > f["affirm"]
        if wrong_direction:
            return "analyzer", f"MedGemma answers point the wrong way ({f['affirm']} affirm / {f['deny']} deny)"
    elif f.get("keratin_affirmed", 0) > 0 and f["ground_truth"] is not None:
        k, n = f["keratin_affirmed"], f["keratin_questions"]
        return "analyzer", f"MedGemma affirmed keratinization in {k}/{n} answers"
    if f["qid"] in set(flags.get("ambiguous", {})) | set(flags.get("degree_dependent", {})):
        return "data", "question flagged ambiguous/degree-dependent"
    return "planner", "analyzer evidence did not point to the chosen wrong option"


def thumbnail_site_claims(traces: list[dict]) -> dict:
    """How often MedGemma names a non-head-and-neck organ when describing the thumbnail."""
    out = {"thumbnail_answers": 0, "names_other_organ": 0, "names_head_neck": 0, "examples": []}
    for t in traces:
        for x in analyzer_qas(t):
            if x["image_id"] != "thumbnail":
                continue
            out["thumbnail_answers"] += 1
            other, hn = OTHER_ORGANS.search(x["answer"]), HN_TERMS.search(x["answer"])
            out["names_other_organ"] += bool(other)
            out["names_head_neck"] += bool(hn)
            if other and len(out["examples"]) < 6:
                out["examples"].append({"qid": t["qid"], "answer": x["answer"][:160]})
    return out
