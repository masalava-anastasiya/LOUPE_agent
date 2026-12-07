"""Final tables (test split) and automatic error labels, read from outputs/ only.

Writes:
- outputs/tables/final_tables.md: main table, image-model table, stability table, tool use before/after;
- outputs/tables/final_tables.tex: the main and image-model tables (booktabs);
- outputs/tables/final_numbers.json: every number in those tables (read by final_figures.py);
- outputs/analysis/final_error_labels.csv: origin label of each wrong answer (routed agent + Gemini, seeds 0-2; old
  agent labels are read from outputs/analysis/error_labels.csv).
Display names: "VLM on fixed crops" (code: VLM-direct, scripts/vlm_direct.py) and "CONCH on fixed crops" (code:
CONCH-direct, scripts/conch_direct.py --frozen).
Usage: python scripts/final_tables.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from loupe.config import REPO_ROOT
from loupe.eval import exp_report as er
from loupe.eval.error_analysis import invasion_present

OUT = REPO_ROOT / "outputs"
A = OUT / "agent"
SEEDS = [A / f"agent_routed_t1_s{s}_lingshu_7b" for s in (0, 1, 2)]
LS_TEXT = OUT / "controls" / "baseline_text_only_lingshu_7b"
# (name, path, uses Lingshu, group)
MAIN_ROWS = [
    ("Record only (Gemini)", A / "record_only", False, "baselines"),
    ("Thumbnail, MedGemma", OUT / "baseline_thumbnail", False, "image models"),
    ("Text only, MedGemma", OUT / "controls" / "baseline_text_only", False, "image models"),
    ("Thumbnail, Qwen3-VL", OUT / "controls" / "baseline_thumbnail_qwen3vl_8b", False, "image models"),
    ("Text only, Qwen3-VL", OUT / "controls" / "baseline_text_only_qwen3vl_8b", False, "image models"),
    ("Thumbnail, Lingshu", OUT / "controls" / "baseline_thumbnail_lingshu_7b", True, "image models"),
    ("Text only, Lingshu", LS_TEXT, True, "image models"),
    ("VLM on fixed crops, MedGemma", OUT / "vlm_direct" / "test" / "medgemma_4b", False, "fixed crops"),
    ("VLM on fixed crops, Qwen3-VL", OUT / "vlm_direct" / "test" / "qwen3vl_8b", False, "fixed crops"),
    ("VLM on fixed crops, Lingshu", OUT / "vlm_direct" / "test" / "lingshu_7b", True, "fixed crops"),
    ("CONCH on fixed crops", OUT / "conch" / "test" / "frozen", False, "fixed crops"),
    ("Old agent", A / "agent", False, "agents"),
    ("Old agent + CONCH", OUT / "conch_agent" / "test" / "agent_conch", False, "agents"),
    ("Routed, no Gemini", A / "agent_routed_noplanner_lingshu_7b", True, "agents"),
    ("Routed + Gemini (seed 0)", SEEDS[0], True, "agents"),
    ("Routed + Gemini (seed 1)", SEEDS[1], True, "agents"),
    ("Routed + Gemini (seed 2)", SEEDS[2], True, "agents"),
    ("− screen, no Gemini", A / "agent_routed_no_screen_noplanner_lingshu_7b", True, "ablations"),
]
SHIFTED = {  # option-shift runs (scripts --option-shift K): method -> run dir for shift K
    "Thumbnail, Lingshu": lambda k: OUT / "option_shift" / f"baseline_thumbnail_lingshu_7b_shift{k}",
    "Text only, Lingshu": lambda k: OUT / "option_shift" / f"baseline_text_only_lingshu_7b_shift{k}",
    "VLM on fixed crops, Lingshu": lambda k: OUT / "vlm_direct" / "test" / f"lingshu_7b_shift{k}",
    "CONCH on fixed crops": lambda k: OUT / "conch" / f"test_shift{k}" / "frozen",
    "Routed, no Gemini": lambda k: A / f"agent_routed_noplanner_lingshu_7b_shift{k}"}


def ctx() -> er.Ctx:
    return er.Ctx(OUT, OUT / "subset" / "subset_manifest_100.json", REPO_ROOT, "lingshu_7b")


def gemini_stats(path: Path) -> dict:
    m = er.read_json(path / "metrics.json") or {}
    ts, r = m.get("tool_stats") or {}, m.get("routing") or {}
    req = r.get("mean_gemini_requests", ts.get("mean_turns"))
    if "noplanner" in path.name:
        req = 0.0
    return {"gemini_req_per_q": req, "forced": (ts.get("answer_sources") or {}).get("forced_submit")}


def main_numbers(c: er.Ctx) -> dict:
    """Per-row strata on test, McNemar vs CONCH on fixed crops / old agent / routed no Gemini."""
    rows, maps = {}, {}
    for name, path, ls, group in MAIN_ROWS:
        preds = er.read_preds(path)
        if preds is None:
            rows[name] = {"status": "not run", "group": group}
            continue
        s = c.strata(preds, "test")
        maps[name] = c.correct_map(preds, "test")
        rows[name] = {"group": group, "lingshu": ls, "path": c.rel(path),
                      **{k: v for k, v in s.items()}, **gemini_stats(path)}
    for name in maps:
        for ref in ("CONCH on fixed crops", "Old agent", "Routed, no Gemini"):
            if ref != name and ref in maps:
                x, y, p = er.mcnemar(maps[name], maps[ref])
                rows[name][f"vs {ref}"] = [x, y, p]
    qs = [c.q[q] for q in c.split["dev"]]
    letter = Counter(q["answer_letter"] for q in qs).most_common(1)[0][0]
    k = sum(c.q[q]["answer_letter"] == letter for q in c.split["test"])
    rows = {f"Majority letter ({letter}, chosen on dev)": {"group": "baselines", "all": [k, len(c.split["test"])]},
            **rows}
    return rows


def fmt_acc(r: dict) -> str:
    return er.ci(*r["all"]) if "all" in r else "not run"


def frac(r: dict, k: str) -> str:
    return f"{r[k][0]}/{r[k][1]}" if k in r and r[k][1] else ""


def lingshu_delta(r: dict, ls: dict) -> str:
    if not r.get("lingshu") or "all" not in r:
        return ""
    d = 100 * (r["all"][0] / r["all"][1] - ls["all"][0] / ls["all"][1])
    return f"{100 * ls['all'][0] / ls['all'][1]:.1f}% ({d:+.1f})"


def main_md(rows: dict) -> str:
    ls = rows["Text only, Lingshu"]
    head = ("| Method | Accuracy [95% Wilson] | Histologic type (15) | Subtype-needed (9) | Invasion present (6) | "
            "Invasion absent (9) | Gemini req/q | Forced | Lingshu text only (Δ) | vs routed, no Gemini |")
    out = ["## Main results (test, n = 30)", "", head, "|" + "---|" * 10]
    for name, r in rows.items():
        req = r.get("gemini_req_per_q")
        mc = r.get("vs Routed, no Gemini")
        mcs = f"+{mc[0]}/−{mc[1]}, p={mc[2]:.2g}" if mc and mc[2] is not None else ""
        out.append(f"| {name} | {fmt_acc(r)} | {frac(r, 'q0')} | {frac(r, 'subtype')} | {frac(r, 'inv_present')} | "
                   f"{frac(r, 'inv_absent')} | {'' if req is None else f'{req:.2f}'} | "
                   f"{'' if r.get('forced') is None else r['forced']} | {lingshu_delta(r, ls)} | {mcs} |")
    acc = [r["all"][0] / r["all"][1] for n, r in rows.items() if n.startswith("Routed + Gemini")]
    mean = sum(acc) / len(acc)
    sd = (sum((a - mean) ** 2 for a in acc) / (len(acc) - 1)) ** 0.5
    out += [f"| Routed + Gemini, seeds 0–2 | {100 * mean:.1f}% ± {100 * sd:.1f} (SD) | | | | | | | | |",
            "| − zoom, − record (no Gemini) | identical to routed, no Gemini by design | | | | | | | | |", "",
            "- **Lingshu text only (Δ):** Lingshu's accuracy with no image on the same 30 questions, and the row's "
            "difference from it, shown on every row that uses Lingshu.",
            "- **Slide names vs code names:** \"VLM on fixed crops\" = VLM-direct (`scripts/vlm_direct.py`); "
            "\"CONCH on fixed crops\" = frozen CONCH-direct (`scripts/conch_direct.py --frozen`).",
            "- **Majority letter:** the most common correct letter on dev (B), applied to test.",
            "- **Test:** exact McNemar on paired per-question correctness. Forced = answers submitted on the last "
            "allowed turn."]
    return "\n".join(out)


def image_model_numbers(c: er.Ctx) -> dict:
    out = {}
    for a, nm in (("medgemma_4b", "MedGemma 4B"), ("lingshu_7b", "Lingshu 7B"), ("qwen3vl_8b", "Qwen3-VL 8B")):
        r: dict = {}
        for mode in ("legacy", "neutral"):
            s = er.read_json(OUT / "replay" / a / f"{mode}_test" / "summary.json")
            if s:
                yt, d, o = s["invasion_yes"]["yes_of_total"], s["invasion_yes"]["differences"]["crop"], \
                    s["thumbnail_other_organ"]
                r[mode] = {"yes_present": yt["crop_present"], "yes_absent": yt["crop_absent"],
                           "gap_pp": 100 * d["difference"], "p": d["fisher_exact_p"],
                           "other_organ": [o["names_other_organ"], o["thumbnail_answers"]]}
        for mode in ("thumbnail", "blank_image", "text_only"):
            p = er.read_preds(OUT / "controls" / f"baseline_{mode}{er.suffix(a)}")
            if p:
                r[mode] = {"test": c.strata(p, "test")["all"],
                           "all52": [sum(bool(x["correct"]) for x in p), len(p)]}
        out[nm] = r
    return out


def image_model_md(im: dict) -> str:
    out = ["## Image models (test; prompt replay + image controls)", "",
           "| Model | Prompts | \"Present\" on invasion-present crops | \"Present\" on invasion-absent crops | Gap | "
           "Fisher p | Wrong organ (thumbnails) | Thumbnail acc. | Text-only acc. |", "|" + "---|" * 9]
    for nm, r in im.items():
        acc_t = r.get("thumbnail", {}).get("test")
        acc_x = r.get("text_only", {}).get("test")
        acc = (er.pct(*acc_t) if acc_t else "", er.pct(*acc_x) if acc_x else "")
        modes = [m for m in ("legacy", "neutral") if m in r] or ["—"]
        for i, m in enumerate(modes):
            x = r.get(m)
            cells = ["not run"] + [""] * 4 if x is None else [
                er.pct(*x["yes_present"]), er.pct(*x["yes_absent"]), f"{x['gap_pp']:+.1f}", f"{x['p']:.2g}",
                er.pct(*x["other_organ"])]
            out.append(f"| {nm if i == 0 else ''} | {m} | " + " | ".join(cells) + " | "
                       + (" | ".join(acc) if i == 0 else " | ") + " |")
    out += ["", "Qwen3-VL replay was run on dev only. Gap = \"present\" rate on "
            "invasion-present minus invasion-absent crops (percentage points). Accuracy over the 30 test questions."]
    return "\n".join(out)


def stability_md(rows: dict, c: er.Ctx) -> tuple[str, dict]:
    st = er.read_json(OUT / "stability" / "routed_gemini_seeds.json") or {}
    out = ["## Stability (test, n = 30)", "", "### Gemini seeds (T = 1.0)", "",
           "| Runs | Accuracy mean ± SD | Same answer in all runs | Fleiss κ | Majority vote [cluster bootstrap 95%] |",
           "|---|---|---|---|---|"]
    if st:
        lo, hi = st["majority_vote_cluster_bootstrap_95"]
        out.append(f"| seeds 0, 1, 2 | {100 * st['accuracy_mean']:.1f}% ± {100 * st['accuracy_sd']:.1f} | "
                   f"{100 * st['same_answer_all_runs']:.0f}% | {st['fleiss_kappa']:.2f} | "
                   f"{100 * st['majority_vote_accuracy']:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] |")
    out += ["", "### Option shift: correct/30 with the option texts rotated by K letters", "",
            "| Method | K = 0 | K = 1 | K = 2 |", "|---|---|---|---|"]
    shift: dict = {}
    for name, run in SHIFTED.items():
        ks = [rows[name]["all"][0]]
        for k in (1, 2):
            preds = er.read_preds(run(k))
            ks.append(c.strata(preds, "test")["all"][0] if preds else None)
        shift[name] = ks
        out.append(f"| {name} | " + " | ".join(f"{k}/30" if k is not None else "not run" for k in ks) + " |")
    return "\n".join(out), {"stability": st, "option_shift": shift}


def tool_use(traces: list[dict], routed: bool) -> dict:
    n = len(traces)
    by, used = Counter(), Counter()
    for t in traces:
        c = t["counts"]
        tools = dict(c.get("by_tool", {}))
        if routed:
            tools = {f"pipeline: {k}": v for k, v in c.get("router_by_tool", {}).items()} | \
                    {f"Gemini: {k}": v for k, v in tools.items()}
        by.update(tools)
        used.update(k for k, v in tools.items() if v)
    req = [t["counts"].get("gemini_requests", t["counts"]["turns"]) for t in traces]
    ov = [t for t in traces if t["final"].get("overridden")]
    return {"n": n, "calls_per_q": {k: v / n for k, v in sorted(by.items())},
            "share_using": {k: v / n for k, v in sorted(used.items())},
            "total_calls_per_q": sum(by.values()) / n,
            "forced": sum(t["final"]["source"] == "forced_submit" for t in traces),
            "gemini_req_per_q": sum(req) / n, "max_req": max(req),
            "overrides": len(ov) if routed else None,
            "budget_rejected": sum(t["counts"].get("budget_rejected_calls", 0) for t in traces),
            "tool_errors": sum(t["counts"].get("tool_errors", 0) + t["counts"].get("router_errors", 0)
                               for t in traces)}


def load_traces(d: Path, c: er.Ctx) -> list[dict]:
    return [t for t in (json.loads(f.read_text()) for f in sorted((d / "traces").glob("*.json")))
            if t["qid"] in c.split["test"]]


def tool_md(tu: dict) -> str:
    cols = list(tu)
    allk = {k for v in tu.values() for k in v["calls_per_q"]}
    keys = sorted(allk, key=lambda k: (k.startswith("pipeline"), k.startswith("Gemini"), k))
    out = ["## Tool use before vs after (test, n = 30)", "", "| | " + " | ".join(cols) + " |",
           "|---|" + "---|" * len(cols)]
    for k in keys:
        out.append(f"| {k}: calls/q (share of q) | " + " | ".join(
            f"{v['calls_per_q'][k]:.2f} ({100 * v['share_using'][k]:.0f}%)" if k in v["calls_per_q"] else "—"
            for v in tu.values()) + " |")
    for lab, f in (("All tool calls/q", lambda v: f"{v['total_calls_per_q']:.2f}"),
                   ("Gemini requests/q (max)", lambda v: f"{v['gemini_req_per_q']:.2f} ({v['max_req']})"),
                   ("Forced answers", lambda v: f"{v['forced']}/{v['n']}"),
                   ("Overrides of the rule", lambda v: "—" if v["overrides"] is None else f"{v['overrides']}/{v['n']}"),
                   ("Calls rejected by the budget", lambda v: str(v["budget_rejected"])),
                   ("Tool errors", lambda v: str(v["tool_errors"]))):
        out.append(f"| {lab} | " + " | ".join(f(v) for v in tu.values()) + " |")
    out += ["", "Old agent: Gemini chooses every call (budget 12 turns / 16 calls). Routed agent: a fixed pipeline "
            "(record, open slide, CONCH screen, 3 Lingshu inspections) runs first; Gemini then reviews with at most "
            "4 turns / 4 calls; the last turn forces submit_answer."]
    return "\n".join(out)


# ------------------------------------------------------------------ error labels
def routed_label(t: dict, q: dict) -> tuple[str, str]:
    """Origin of a wrong routed answer and a secondary note (rubric, first match wins: tool error,
    Gemini override wrong, screening missed, rule wrong)."""
    gt, f = q["answer_letter"], t["final"]
    screen = next((s["observation"] for s in t["steps"] if s.get("actor") == "router"
                   and s["tool"] == "screen_slide"), None)
    insp = [s["observation"].get("verdict") for s in t["steps"] if s.get("actor") == "router"
            and s["tool"] == "inspect" and isinstance(s.get("observation"), dict)]
    notes = []
    if f["source"] == "forced_submit":
        notes.append("forced answer")
    if not screen or "error" in screen:
        return "tool error", "; ".join(notes + ["no CONCH screen"])
    if f.get("overridden") and f.get("rule_answer") == gt:
        notes.append(f"rule had {gt}; Lingshu verdicts {Counter(insp)}")
        return "Gemini override wrong", "; ".join(notes)
    if f.get("overridden"):
        notes.append("Gemini overrode a wrong rule answer with another wrong one")
    if q["question_type"] == "HE_histologic_type":
        if screen.get("top_option") != gt:
            notes.append(f"CONCH top {screen.get('top_option')}; Lingshu on it {Counter(insp)}")
            return "screening missed", "; ".join(notes)
        return "rule wrong", "; ".join(notes)
    dec = (f.get("rule_detail") or {}).get("decisions") or {}
    said_present = any(dec.values())
    notes.append(f"CONCH decisions {dec}; Lingshu verdicts {Counter(insp)}")
    if said_present != invasion_present(q):
        return "screening missed", "; ".join(notes)
    return "rule wrong", "; ".join(notes + ["right direction, wrong invasion type"])


def error_labels(c: er.Ctx) -> tuple[list[dict], dict]:
    rows = []
    for d in SEEDS:
        for t in load_traces(d, c):
            q = c.q[t["qid"]]
            if t["final"]["answer"] == q["answer_letter"]:
                continue
            lab, note = routed_label(t, q)
            rows.append({"run": d.name, "qid": t["qid"], "stratum": stratum(q, t), "truth": q["answer_letter"],
                         "answer": t["final"]["answer"], "rule_answer": t["final"].get("rule_answer"),
                         "source": t["final"]["source"], "label": lab, "note": note})
    old = list(csv.DictReader((OUT / "analysis" / "error_labels.csv").open()))
    test = c.split["test"]
    name = {"analyzer": "image model wrong", "planner": "Gemini reasoning wrong", "tool": "tool error",
            "data": "question ambiguous"}
    for r in old:
        if r["question_id"] in test:
            rows.append({"run": "old agent (error_labels.csv)", "qid": r["question_id"], "stratum": r["stratum"],
                         "truth": r["ground_truth"], "answer": r["predicted"], "rule_answer": "",
                         "source": r["answer_source"], "label": name.get(r["label"], r["label"]),
                         "note": ("budget cut-off; " if "budget" in r["secondary"] else "") + r["justification"]})
    summ: dict = {}
    for r in rows:
        summ.setdefault(r["run"], Counter())[r["label"]] += 1
    return rows, {k: dict(v) for k, v in summ.items()}


def stratum(q: dict, t: dict) -> str:
    if q["question_type"] == "HE_histologic_type":
        return "histologic type"
    return "invasion present" if invasion_present(q) else "invasion absent"


def polarity_stats(c: er.Ctx) -> dict:
    """Per seed: how the pipeline's paired invasion questions combine (positive answer -> combined verdict), and
    whether Gemini's own inspect calls hit a crop + finding the pipeline already asked (same cached answer)."""
    out = {}
    for d in SEEDS:
        comb, rep = Counter(), Counter()
        for t in load_traces(d, c):
            seen = set()
            for s in t["steps"]:
                o = s.get("observation") or {}
                if s["tool"] != "inspect" or not isinstance(o, dict) or "answer" not in o:
                    continue
                key = (o.get("image_id"), o.get("finding"))
                if s.get("actor") == "router":
                    if "positive_verdict" in o:
                        comb[f"positive {o['positive_verdict']} -> {o['verdict']}"] += 1
                else:
                    rep["free question (no finding)" if not o.get("finding") else
                        "finding, same crop as pipeline (cached answer)" if key in seen else "finding, new crop"] += 1
                seen.add(key)
        out[d.name] = {"combined": dict(sorted(comb.items())), "gemini_inspects": dict(rep)}
    return out


def tex(rows: dict, im: dict) -> str:
    def esc(s: str) -> str:
        return s.replace("%", r"\%").replace("&", r"\&").replace("−", "--").replace("Δ", r"$\Delta$")
    out = [r"\begin{table}[t]\centering\small", r"\caption{Test accuracy ($n=30$). Lingshu text only = Lingshu "
           r"with no image; $\Delta$ = row minus Lingshu text only.}", r"\begin{tabular}{lcccccc}", r"\toprule",
           r"Method & Accuracy [95\% CI] & Hist. type & Subtype & Inv. present & Inv. absent & Lingshu text only "
           r"($\Delta$) \\", r"\midrule"]
    ls = rows["Text only, Lingshu"]
    for name, r in rows.items():
        if "all" not in r:
            continue
        out.append(esc(f"{name} & {fmt_acc(r)} & {frac(r, 'q0')} & {frac(r, 'subtype')} & {frac(r, 'inv_present')} "
                       f"& {frac(r, 'inv_absent')} & {lingshu_delta(r, ls)}") + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "", r"\begin{table}[t]\centering\small",
            r"\caption{Image models on test: ``present'' rate on crops from slides with vs without invasion "
            r"(old-agent crops replayed), wrong-organ thumbnail answers, and multiple-choice accuracy.}",
            r"\begin{tabular}{llccccc}", r"\toprule",
            r"Model & Prompts & Present & Absent & Gap (pp) & Wrong organ & Thumb./text acc. \\", r"\midrule"]
    for nm, r in im.items():
        acc = f"{r['thumbnail']['test'][0]}/{r['text_only']['test'][0]} of 30" if "thumbnail" in r else ""
        for m in ("legacy", "neutral"):
            if m in r:
                x = r[m]
                out.append(esc(f"{nm} & {m} & {er.pct(*x['yes_present'])} & {er.pct(*x['yes_absent'])} & "
                               f"{x['gap_pp']:+.1f} & {er.pct(*x['other_organ'])} & {acc}") + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out) + "\n"


def main() -> None:
    c = ctx()
    rows = main_numbers(c)
    im = image_model_numbers(c)
    st_md, st = stability_md(rows, c)
    tu = {"Old agent": tool_use(load_traces(A / "agent", c), False)}
    for i, d in enumerate(SEEDS):
        tu[f"Routed + Gemini s{i}"] = tool_use(load_traces(d, c), True)
    labels, summ = error_labels(c)
    md = ["# Final tables (test split)", "",
          "Generated by `scripts/final_tables.py` from `outputs/`; numbers also in "
          "`outputs/tables/final_numbers.json`. LaTeX: `outputs/tables/final_tables.tex`.", "",
          main_md(rows), "", image_model_md(im), "", st_md, "", tool_md(tu), ""]
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "analysis").mkdir(parents=True, exist_ok=True)
    (OUT / "tables" / "final_tables.md").write_text("\n".join(md))
    (OUT / "tables" / "final_tables.tex").write_text(tex(rows, im))
    (OUT / "tables" / "final_numbers.json").write_text(json.dumps(
        {"main": rows, "image_models": im, **st, "tool_use": tu, "error_label_counts": summ,
         "polarity": polarity_stats(c)}, indent=1))
    with (OUT / "analysis" / "final_error_labels.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(labels[0]))
        w.writeheader()
        w.writerows(labels)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
