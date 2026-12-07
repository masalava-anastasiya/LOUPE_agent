"""CONCH-direct baseline: crops -> CONCH zero-shot scores -> aggregation -> option letter (no planner).

Q0 (histologic type): every option maps to one CONCH class (configs/conch_prompts.yaml subtype rules);
per-crop class scores are aggregated (mean_prob | mean_logit | majority_vote) and the best option wins.
Q1 (invasion): the invasion types named in the question stem are each scored with a contrastive class set
(present / structure without tumor / tumor only / other tissue); per-crop P(present) is aggregated into a
present/absent decision per type (max_prob | top3_mean_prob | frac_argmax_present, with a threshold), and
the option whose assertions agree with most decisions is chosen (ties: no hedge words, fewer degree words,
fewer extra assertions, earliest letter). Ground truth is never read here.

Crop selection (`top_cells` / `crops_for`) and per-question scoring (`score_question`, `predict`) live here so that
scripts/conch_direct.py and the agent's `screen_slide` tool (`screen`) share one implementation.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

TYPES = ("perineural", "vascular", "lymphovascular")
_NEG_START = re.compile(r"^\s*(no\b|none\b|neither\b|there is no\b|there are no\b|no evidence\b)", re.I)
_NEG_ANY = re.compile(r"\bno\b|\bnot\b|\bnone\b|\bneither\b|\bnor\b|\babsent\b|\bwithout\b", re.I)
_CONTRAST = re.compile(r"\bbut\b|\bhowever\b", re.I)
_TYPE_IN_OPTION = {"perineural": re.compile(r"perineural|\bpn\b|nerve", re.I),
                   "vascular": re.compile(r"(?<!lympho)vascular", re.I),
                   "lymphovascular": re.compile(r"lymphovascular|\blvi\b|lymphatic", re.I)}


# ------------------------------------------------------------------ Q0
def q0_classes(options: dict[str, str], cfg: dict) -> dict[str, list[str]]:
    """{letter: synonyms} using the subtype rules; unmatched options use their own normalised text."""
    out = {}
    for letter, text in options.items():
        t = text.lower().strip().rstrip(".*")
        for suf in cfg["strip_suffixes"]:
            t = t.replace(suf, "")
        rule = next((r for r in cfg["subtype_rules"] if re.search(r["match"], t)), None)
        out[letter] = list(rule["synonyms"]) if rule else [re.sub(r"\s+", " ", t)]
    return out


def aggregate_q0(per_crop: list[dict], rule: str) -> dict[str, float]:
    """Per-letter score from per-crop CONCH results ({'probs','logits','top'})."""
    letters = list(per_crop[0]["probs"])
    if rule == "mean_prob":
        return {k: sum(c["probs"][k] for c in per_crop) / len(per_crop) for k in letters}
    if rule == "mean_logit":
        return {k: sum(c["logits"][k] for c in per_crop) / len(per_crop) for k in letters}
    if rule == "majority_vote":  # votes, ties broken by mean probability (tiny epsilon)
        votes = Counter(c["top"] for c in per_crop)
        mp = aggregate_q0(per_crop, "mean_prob")
        return {k: votes.get(k, 0) + 1e-3 * mp[k] for k in letters}
    raise ValueError(f"unknown q0 rule {rule}")


def pick_best(scores: dict[str, float]) -> str:
    """Highest score; ties -> earliest letter."""
    return sorted(scores, key=lambda k: (-scores[k], k))[0]


# ------------------------------------------------------------------ Q1
def stem_types(stem: str, cfg: dict) -> list[str]:
    """Invasion types the question asks about (from the stem only)."""
    found = [t for t in TYPES if re.search(cfg["stem_types"][t], stem, re.I)]
    return found or ["perineural", "vascular", "lymphovascular"]


def option_assertions(text: str, asked: list[str], hedge: re.Pattern | None = None) -> dict[str, bool | None]:
    """Per invasion type: True (asserts present), False (asserts absent), None (unspecified).

    Segments are split on commas/semicolons and 'but'/'however'. A leading negation ("No", "None",
    "There is no ...") negates every segment up to the first 'but'/'however'; after it, each segment
    carries its own negation. A generic first segment ("Yes", "No", "None of the above", "All three")
    sets the polarity of asked types not named elsewhere, unless the next clause merely spells it out
    ("Yes, vascular invasion is present"). Hedged options assert nothing.
    """
    t = text.strip()
    out: dict[str, bool | None] = {k: None for k in TYPES}
    if hedge is not None and hedge.search(t):
        return out
    start_neg = bool(_NEG_START.search(t))
    segs = re.split(r"[,;]|\bbut\b|\bhowever\b", t, flags=re.I)
    contrast_at = [m.start() for m in _CONTRAST.finditer(t)]
    pos = 0
    first_generic = None
    for i, seg in enumerate(segs):
        offset = t.find(seg, pos)
        pos = max(pos, offset + len(seg))
        after_contrast = any(c < offset for c in contrast_at)
        neg = bool(_NEG_ANY.search(seg)) or (start_neg and not after_contrast)
        named = [k for k, pat in _TYPE_IN_OPTION.items() if pat.search(seg)]
        for k in named:
            out[k] = not neg
        if i == 0 and not named and re.match(r"^\s*(yes|no|none|neither|there is no|all three|all types)\b", seg, re.I):
            first_generic = not neg
    if first_generic is not None and len(segs) > 1:  # "Yes, X is present" elaborates the Yes: no generic spill-over
        nxt = segs[1].strip()
        nxt_named = any(pat.search(nxt) for pat in _TYPE_IN_OPTION.values())
        adds = re.match(r"^(with|along with|and)\b", nxt, re.I) or any(c <= t.find(segs[1]) for c in contrast_at)
        if nxt_named and not adds:
            first_generic = None
    if first_generic is not None:
        for k in asked:
            if out[k] is None:
                out[k] = first_generic
    return out


def choose_option(decisions: dict[str, bool], options: dict[str, str], asked: list[str], cfg: dict) -> str:
    """Option agreeing with the most per-type decisions; documented tie-breaks."""
    hedge, degree = re.compile(cfg["hedge_words"], re.I), re.compile(cfg["degree_words"], re.I)
    ranked = []
    for letter, text in options.items():
        a = option_assertions(text, asked, hedge)
        score = sum((1 if a[k] == decisions[k] else -1) for k in asked if a[k] is not None)
        extra = sum(1 for k in TYPES if k not in asked and a[k] is not None)
        ranked.append((-score, bool(hedge.search(text)), len(degree.findall(text)), extra, letter))
    return sorted(ranked)[0][-1]


def decide_type(p_present: list[float], tops: list[str], rule: str, threshold: float) -> bool:
    """Present/absent for one invasion type from per-crop P(present) and argmax classes."""
    if rule == "max_prob":
        return max(p_present) > threshold
    if rule == "top3_mean_prob":
        top = sorted(p_present, reverse=True)[:3]
        return sum(top) / len(top) > threshold
    if rule == "frac_argmax_present":
        return sum(t == "present" for t in tops) / len(tops) >= threshold
    raise ValueError(f"unknown q1 rule {rule}")


def aggregate_type(p_present: list[float], tops: list[str], rule: str) -> float:
    """The aggregated per-type score that `decide_type` compares with its threshold."""
    if rule == "max_prob":
        return max(p_present)
    if rule == "top3_mean_prob":
        top = sorted(p_present, reverse=True)[:3]
        return sum(top) / len(top)
    if rule == "frac_argmax_present":
        return sum(t == "present" for t in tops) / len(tops)
    raise ValueError(f"unknown q1 rule {rule}")


# ------------------------------------------------------------------ crops + scoring (shared with the agent tool)
def slide_id_of(q: dict) -> str:
    """Slide id (file stem) of a manifest question."""
    return Path(q["slide"]["filename"]).stem


def top_cells(slide: str, loc, mag: float, k: int) -> list[dict]:
    """Localizer crops of the top-k tissue cells (by tissue fraction, then cell id) at magnification mag."""
    opened = loc.open_slide(slide)
    if "error" in opened:
        raise RuntimeError(opened["error"])
    frac = opened["grid"]["tissue_fraction"]
    cells = sorted(frac, key=lambda c: (-frac[c], c))[:k]
    crops = []
    for c in cells:
        out = loc.get_crop(slide, c, magnification=mag)
        if "error" in out:
            raise RuntimeError(out["error"])
        crops.append(out)
    return crops


def crops_for(q: dict, loc, mag: float, k: int) -> list[str]:
    """Paths of crops of the top-k tissue cells (by tissue fraction, then cell id) at magnification mag."""
    return [c["path"] for c in top_cells(slide_id_of(q), loc, mag, k)]


def score_question(q: dict, loc, conch, prompts: dict, mags: list[float], k: int) -> dict:
    """Raw CONCH per-crop results for every magnification and class set of one question."""
    rec: dict = {"qid": q["qid"], "by_mag": {}}
    for mag in mags:
        paths = crops_for(q, loc, mag, k)
        if q["question_type"] == "HE_histologic_type":
            classes = q0_classes(q["options"], prompts["q0_histologic_type"])
            rec["by_mag"][str(mag)] = {"q0": conch.classify(paths, classes), "crops": paths, "classes": classes}
        else:
            c1 = prompts["q1_invasion"]
            asked = stem_types(q["stem"], c1)
            rec["by_mag"][str(mag)] = {"crops": paths, "asked": asked,
                                       "q1": {t: conch.classify(paths, c1["classes"][t]) for t in asked}}
    return rec


def predict(q: dict, raw: dict, conf: dict, prompts: dict) -> tuple[str, dict]:
    """Answer letter for one question under one aggregation configuration."""
    key = "q0_magnification" if q["question_type"] == "HE_histologic_type" else "q1_magnification"
    r = raw["by_mag"][str(conf.get(key, conf.get("magnification")))]
    if q["question_type"] == "HE_histologic_type":
        scores = aggregate_q0(r["q0"], conf["q0_rule"])
        return pick_best(scores), {"scores": scores}
    decisions = {}
    for t, per_crop in r["q1"].items():
        p = [c["probs"]["present"] for c in per_crop]
        decisions[t] = decide_type(p, [c["top"] for c in per_crop], conf["q1_rule"], conf["q1_threshold"])
    return choose_option(decisions, q["options"], r["asked"], prompts["q1_invasion"]), {"decisions": decisions}


# ------------------------------------------------------------------ screen_slide (agent tool, frozen settings)
SCREEN_FINDINGS = ("histologic_type",) + TYPES


def screen(slide: str, options: dict[str, str], finding: str, loc, conch, prompts: dict, frozen: dict,
           n_top: int = 3) -> dict:
    """Frozen CONCH-direct screen of one slide for one finding.

    histologic_type: classes from q0_classes(options) at q0_magnification; per-letter scores aggregated with q0_rule;
    top crops ranked by each crop's probability of the top option. Invasion types: the 4-class contrastive set at
    q1_magnification; P(present) per crop, aggregated score and decision exactly as decide_type(q1_rule,
    q1_threshold); top crops ranked by P(present). Returns crops (all, with ids and paths) and the top n_top.
    """
    if finding not in SCREEN_FINDINGS:
        raise ValueError(f"unknown finding '{finding}'; valid: {list(SCREEN_FINDINGS)}")
    q0 = finding == "histologic_type"
    mag = frozen["q0_magnification"] if q0 else frozen["q1_magnification"]
    crops = top_cells(slide, loc, mag, frozen["top_k"])
    paths = [c["path"] for c in crops]
    if q0:
        res = conch.classify(paths, q0_classes(options, prompts["q0_histologic_type"]))
        scores = aggregate_q0(res, frozen["q0_rule"])
        top = pick_best(scores)
        per_crop = [r["probs"][top] for r in res]
        out = {"finding": finding, "option_scores": scores, "top_option": top, "rule": frozen["q0_rule"]}
    else:
        res = conch.classify(paths, prompts["q1_invasion"]["classes"][finding])
        per_crop = [r["probs"]["present"] for r in res]
        tops = [r["top"] for r in res]
        rule, thr = frozen["q1_rule"], frozen["q1_threshold"]
        present = decide_type(per_crop, tops, rule, thr)
        out = {"finding": finding, "p_present": per_crop, "aggregated_score": aggregate_type(per_crop, tops, rule),
               "rule": rule, "threshold": thr, "decision": "present" if present else "absent"}
    items = [{"cell_id": c["cell_id"], "magnification": mag, "image_id": c["crop_id"], "path": c["path"],
              "score": s} for c, s in zip(crops, per_crop, strict=True)]
    ranked = sorted(range(len(items)), key=lambda i: (-items[i]["score"], i))[:n_top]
    return {**out, "magnification": mag, "crops": items, "top_crops": [items[i] for i in ranked], "raw": res}
