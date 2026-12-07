"""Analyzer replay (scripts/replay_analyzer.py): re-ask the agent's analyze_image questions to other analyzers.

- collect_pairs: every successful analyze_image step of the given trace directories.
- resolve_image: the step's recorded image, else the same file under this checkout, else regenerated with the
  localizer from the slide id and the image id (`thumbnail`, `{cell}_{mag}x_{size}` or `{cell}_cell_{size}`).
- summarize: yes-rates on invasion queries by ground truth x image type (legacy: eval.error_analysis.affirms;
  neutral: verdict == present) with Fisher exact tests, the non-head-and-neck organ rate of thumbnail answers
  (OTHER_ORGANS), and flip rates across rewordings and samples.
Ground truth of an invasion question follows eval.error_analysis.invasion_present.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from loupe.agent.trace import local_path
from loupe.eval.error_analysis import INVASION_TOPIC, OTHER_ORGANS, affirms, invasion_present

_IMAGE_ID = re.compile(r"^([A-Z]\d+)_(?:(\d+(?:\.\d+)?)x|cell)_(\d+)$")


def collect_pairs(trace_dirs: list[str | Path]) -> list[dict]:
    """Successful analyze_image steps: qid, slide id, image id, question, recorded path, source dir, step index."""
    pairs = []
    for d in trace_dirs:
        for f in sorted(Path(d).glob("*.json")):
            t = json.loads(f.read_text())
            for i, s in enumerate(t.get("steps", [])):
                obs = s.get("observation") or {}
                if s.get("tool") != "analyze_image" or not obs.get("answer"):
                    continue
                pairs.append({"qid": t["qid"], "slide_id": t["slide_id"], "image_id": s["args"]["image_id"],
                              "question": s["args"]["question"], "original_answer": obs["answer"],
                              "recorded_path": (s.get("detail") or {}).get("image_path"), "source": str(d),
                              "step": i})
    return pairs


def parse_image_id(image_id: str) -> tuple[str, float | None, int] | None:
    """'C4_20x_896' -> ('C4', 20.0, 896); 'C4_cell_896' -> ('C4', None, 896); else None."""
    m = _IMAGE_ID.match(image_id)
    if not m:
        return None
    return m.group(1), (float(m.group(2)) if m.group(2) else None), int(m.group(3))


def resolve_image(pair: dict, loc) -> tuple[str | None, str]:
    """(path, how) for a pair's image; how in recorded | local | regenerated | error: ..."""
    rec = pair.get("recorded_path")
    if rec and Path(rec).exists():
        return rec, "recorded"
    if rec and local_path(rec).exists():
        return str(local_path(rec)), "local"
    if pair["image_id"] == "thumbnail":
        out = loc.open_slide(pair["slide_id"])
        return (None, f"error: {out['error']}") if "error" in out else (out["thumbnail_path"], "regenerated")
    parsed = parse_image_id(pair["image_id"])
    if parsed is None:
        return None, f"error: cannot parse image id {pair['image_id']!r}"
    cell, mag, size = parsed
    out = loc.get_crop(pair["slide_id"], cell, magnification=mag, out_size=size)
    return (None, f"error: {out['error']}") if "error" in out else (out["path"], "regenerated")


def is_yes(call: dict) -> bool | None:
    """Binary answer used for rates and flips (neutral: verdict == present; legacy: affirms)."""
    if call.get("error") or call.get("answer") is None:
        return None
    if call["prompt_mode"] == "neutral":
        return call["verdict"] == "present"
    return affirms(call["answer"])


def _fisher(a: list[int], b: list[int]) -> float | None:
    from scipy.stats import fisher_exact

    if a[1] == 0 or b[1] == 0:
        return None
    return float(fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1])


def summarize(calls: list[dict], manifest: dict[str, dict]) -> dict:
    """See module docstring. `calls` are calls.jsonl records; `manifest` maps qid -> question."""
    base = [c for c in calls if c["rewording"] == "none" and c["sample"] is None and is_yes(c) is not None]
    table = {f"{img}_{gt}": [0, 0] for img in ("thumbnail", "crop") for gt in ("present", "absent")}
    for c in base:
        q = manifest.get(c["qid"])
        if not q or q["question_type"] != "HE_invasion" or not INVASION_TOPIC.search(c["base_question"]):
            continue
        key = f"{c['image_type']}_{'present' if invasion_present(q) else 'absent'}"
        table[key][0] += is_yes(c)
        table[key][1] += 1
    rates = {k: (v[0] / v[1] if v[1] else None) for k, v in table.items()}
    diffs = {}
    for img in ("thumbnail", "crop", "all"):
        p = table[f"{img}_present"] if img != "all" else [table["thumbnail_present"][i] + table["crop_present"][i]
                                                          for i in (0, 1)]
        a = table[f"{img}_absent"] if img != "all" else [table["thumbnail_absent"][i] + table["crop_absent"][i]
                                                         for i in (0, 1)]
        rp, ra = (p[0] / p[1] if p[1] else None), (a[0] / a[1] if a[1] else None)
        diffs[img] = {"yes_rate_present": rp, "yes_rate_absent": ra,
                      "difference": rp - ra if rp is not None and ra is not None else None,
                      "fisher_exact_p": _fisher(p, a), "n_present": p[1], "n_absent": a[1]}
    thumbs = [c for c in base if c["image_type"] == "thumbnail"]
    organ = {"thumbnail_answers": len(thumbs), "names_other_organ": sum(bool(OTHER_ORGANS.search(c["answer"]))
                                                                        for c in thumbs)}
    organ["rate"] = organ["names_other_organ"] / len(thumbs) if thumbs else None
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for c in calls:
        groups[(c["source"], c["qid"], c["step"])].append(c)
    flips = {"rewording": [0, 0], "sample": [0, 0]}
    for g in groups.values():
        b = next((c for c in g if c["rewording"] == "none" and c["sample"] is None), None)
        if b is None or is_yes(b) is None:
            continue
        for c in g:
            if c is b or is_yes(c) is None:
                continue
            kind = "sample" if c["sample"] is not None else "rewording"
            flips[kind][0] += is_yes(c) != is_yes(b)
            flips[kind][1] += 1
    return {"n_calls": len(calls), "n_base_calls": len(base), "errors": sum(bool(c.get("error")) for c in calls),
            "invasion_yes": {"yes_of_total": table, "rates": rates, "differences": diffs},
            "thumbnail_other_organ": organ,
            "flip_rate": {k: {"flips": v[0], "pairs": v[1], "rate": v[0] / v[1] if v[1] else None}
                          for k, v in flips.items()}}
