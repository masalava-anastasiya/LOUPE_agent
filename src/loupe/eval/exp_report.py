"""Markdown tables for the experiments (scripts/write_report.py), read from outputs/ only.

Every table lists the files it was built from. Rows whose files do not exist yet are reported as "not run".
Per-question columns are recomputed from predictions.jsonl (restricted to the requested split's qids):
- subtype-needed: histologic-type questions with more than one squamous-cell-carcinoma option (9 on test);
- invasion present / absent: invasion questions whose correct option asserts / denies invasion
  (eval.error_analysis.invasion_present).
Significance: exact McNemar test on paired per-question correctness (two-sided binomial on discordant pairs).
"""

from __future__ import annotations

import json
from pathlib import Path

from loupe.eval.error_analysis import invasion_present
from loupe.eval.metrics import wilson_ci

ANALYZERS = ["medgemma_4b", "qwen3vl_8b", "octomed_8b", "lingshu_7b"]


def suffix(analyzer: str) -> str:
    """Output-dir suffix of a non-default analyzer (loupe.runs.run_dir_name)."""
    return "" if analyzer == "medgemma_4b" else f"_{analyzer}"


def read_preds(path: Path) -> list[dict] | None:
    f = path / "predictions.jsonl" if path.is_dir() or not path.suffix else path
    if not f.exists():
        return None
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.1f}%)" if n else "-"


def ci(k: int, n: int) -> str:
    if not n:
        return "-"
    lo, hi = wilson_ci(k, n)
    return f"{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def mcnemar(a: dict[str, bool], b: dict[str, bool]) -> tuple[int, int, float | None]:
    """(a right & b wrong, a wrong & b right, exact two-sided p) over shared qids."""
    from scipy.stats import binomtest

    shared = set(a) & set(b)
    x = sum(a[q] and not b[q] for q in shared)
    y = sum(b[q] and not a[q] for q in shared)
    return x, y, (binomtest(x, x + y, 0.5).pvalue if x + y else None)


class Ctx:
    """Paths and question metadata for one report."""

    def __init__(self, outputs: Path, manifest: Path, repo: Path, best: str):
        self.out, self.repo, self.best = outputs, repo, best
        m = json.loads(manifest.read_text())
        qs = m["questions"]
        n0 = m.get("n_original", 30)
        self.q = {q["qid"]: q for q in qs}
        self.split = {"test": {q["qid"] for q in qs[:n0]}, "dev": {q["qid"] for q in qs[n0:]}}
        self.sources: list[str] = []

    def rel(self, p: Path) -> str:
        try:
            return str(p.relative_to(self.repo))
        except ValueError:
            return str(p)

    def strata(self, preds: list[dict], split: str) -> dict:
        """Correct/n overall and per stratum over the split's qids (missing qids count as absent)."""
        keep = [p for p in preds if p["qid"] in self.split[split]]
        out = {"all": [0, 0], "q0": [0, 0], "subtype": [0, 0], "inv_present": [0, 0], "inv_absent": [0, 0]}
        for p in keep:
            q = self.q[p["qid"]]
            keys = ["all"]
            if q["question_type"] == "HE_histologic_type":
                keys.append("q0")
                if not p.get("single_scc_option", False):
                    keys.append("subtype")
            else:
                keys.append("inv_present" if invasion_present(q) else "inv_absent")
            for k in keys:
                out[k][0] += bool(p["correct"])
                out[k][1] += 1
        return out

    def correct_map(self, preds: list[dict], split: str) -> dict[str, bool]:
        return {p["qid"]: bool(p["correct"]) for p in preds if p["qid"] in self.split[split]}


ACC_HEADER = ("| Method | n | Accuracy [95% Wilson] | Histologic type | Subtype-needed | Invasion present | "
              "Invasion absent |")


def acc_row(ctx: Ctx, name: str, path: Path, split: str) -> tuple[str, dict[str, bool] | None]:
    preds = read_preds(path)
    if preds is None:
        return f"| {name} | not run | | | | | |", None
    ctx.sources.append(ctx.rel(path))
    s = ctx.strata(preds, split)
    return (f"| {name} | {s['all'][1]} | {ci(*s['all'])} | {pct(*s['q0'])} | {pct(*s['subtype'])} | "
            f"{pct(*s['inv_present'])} | {pct(*s['inv_absent'])} |"), ctx.correct_map(preds, split)


def footer(ctx: Ctx) -> str:
    src, ctx.sources = ctx.sources, []
    return "\nSources: " + ", ".join(f"`{s}`" for s in dict.fromkeys(src)) + "\n" if src else ""


# ------------------------------------------------------------------ experiments
def e1(ctx: Ctx) -> str:
    lines = ["## Analyzer replay: yes-rate on invasion queries (crops) and wrong-organ rate (thumbnails)", "",
             "| Analyzer | Prompt | Split | Yes present | Yes absent | Gap | Fisher p | Other organ | Errors |",
             "|---|---|---|---|---|---|---|---|---|"]
    for a in ANALYZERS:
        for mode in ("neutral", "legacy"):
            for split in ("dev", "test"):
                f = ctx.out / "replay" / a / f"{mode}_{split}" / "summary.json"
                s = read_json(f)
                if s is None:
                    lines.append(f"| {a} | {mode} | {split} | not run | | | | | |")
                    continue
                ctx.sources.append(ctx.rel(f))
                d = s["invasion_yes"]["differences"]["crop"]
                yt = s["invasion_yes"]["yes_of_total"]
                o = s["thumbnail_other_organ"]
                gap = f"{100 * d['difference']:+.1f} pp" if d["difference"] is not None else "-"
                p = f"{d['fisher_exact_p']:.3g}" if d["fisher_exact_p"] is not None else "-"
                lines.append(f"| {a} | {mode} | {split} | {pct(*yt['crop_present'])} | {pct(*yt['crop_absent'])} | "
                             f"{gap} | {p} | {pct(o['names_other_organ'], o['thumbnail_answers'])} | "
                             f"{s['errors']}/{s['n_calls']} |")
    return "\n".join(lines) + "\n" + footer(ctx)


def e2(ctx: Ctx, root: str = "controls") -> str:
    lines = []
    for split in ("dev", "test"):
        lines += [f"## Image controls ({split})", "", ACC_HEADER, "|---|---|---|---|---|---|---|"]
        for a in ANALYZERS:
            for mode in ("thumbnail", "blank_image", "text_only"):
                lines.append(acc_row(ctx, f"{a} {mode}", ctx.out / root / f"baseline_{mode}{suffix(a)}", split)[0])
        lines.append("")
    lines += ["## Answers changed between thumbnail and blank image", "",
              "| Analyzer | Split | Changed | Thumbnail parse failures | Blank parse failures |",
              "|---|---|---|---|---|"]
    for a in ANALYZERS:
        t = read_preds(ctx.out / root / f"baseline_thumbnail{suffix(a)}")
        b = read_preds(ctx.out / root / f"baseline_blank_image{suffix(a)}")
        for split in ("dev", "test"):
            if t is None or b is None:
                lines.append(f"| {a} | {split} | not run | | |")
                continue
            tm = {p["qid"]: p for p in t if p["qid"] in ctx.split[split]}
            bm = {p["qid"]: p for p in b if p["qid"] in ctx.split[split]}
            shared = sorted(set(tm) & set(bm))
            ch = sum(tm[q]["parsed"] != bm[q]["parsed"] for q in shared)
            lines.append(f"| {a} | {split} | {pct(ch, len(shared))} | {sum(not tm[q]['parse_ok'] for q in shared)} | "
                         f"{sum(not bm[q]['parse_ok'] for q in shared)} |")
    return "\n".join(lines) + "\n" + footer(ctx)


def e3(ctx: Ctx) -> str:
    lines = []
    for split in ("dev", "test"):
        lines += [f"## VLM-direct ({split})", "", ACC_HEADER + " Unparsed crops | Wall s |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for a in ANALYZERS:
            d = ctx.out / "vlm_direct" / split / a
            row, _ = acc_row(ctx, a, d, split)
            m = read_json(d / "metrics.json")
            preds = read_preds(d) or []
            unparsed = sum(c["parsed"] is None for p in preds for c in p.get("per_crop", []))
            ncrop = sum(len(p.get("per_crop", [])) for p in preds)
            extra = f" {pct(unparsed, ncrop)} | {m.get('wall_time_s')} |" if m else " | |"
            lines.append(row + extra)
        lines.append("")
    return "\n".join(lines) + footer(ctx)


def e4(ctx: Ctx) -> str:
    import yaml

    f = ctx.repo / "configs" / "router_frozen.yaml"
    g = ctx.out / "router_fit" / "dev" / ctx.best / "grid_results.json"
    lines = ["## Router rule (dev)", ""]
    if f.exists():
        fr = yaml.safe_load(f.read_text())
        ctx.sources.append(ctx.rel(f))
        lines.append(f"Selected: `{fr['rule']}` ({fr['dev_correct']}/{fr['dev_n']} dev; invasion "
                     f"{fr['dev_invasion_correct']}/{fr['dev_invasion_n']}), analyzer {fr['analyzer']}, "
                     f"{fr['n_rules']} rules, grid sha256 {fr['grid_sha256'][:12]}.")
    else:
        lines.append("configs/router_frozen.yaml: not written yet.")
    gr = read_json(g)
    if gr:
        ctx.sources.append(ctx.rel(g))
        best = max(r["correct"] for r in gr["results"])
        lines += ["", "| Rule | Dev correct | Invasion correct |", "|---|---|---|"]
        for r in sorted(gr["results"], key=lambda r: -r["correct"])[:10]:
            mark = " (best)" if r["correct"] == best else ""
            lines.append(f"| {r['rule']['family']} tau={r['rule']['tau']} m={r['rule']['m']}{mark} | "
                         f"{r['correct']}/{r['n']} | {r['invasion_correct']}/{r['invasion_n']} |")
        fams: dict[str, int] = {}
        for r in gr["results"]:
            fams[r["rule"]["family"]] = max(fams.get(r["rule"]["family"], 0), r["correct"])
        lines += ["", "Best per family: " + ", ".join(f"{k} {v}/{gr['n']}" for k, v in fams.items())]
    return "\n".join(lines) + "\n" + footer(ctx)


def routed_rows(ctx: Ctx, analyzer: str, t: str = "_t1_s0") -> list[tuple[str, Path]]:
    s = suffix(analyzer)
    a = ctx.out / "agent"
    return [(f"Routed, no Gemini ({analyzer})", a / f"agent_routed_noplanner{s}"),
            (f"Routed + Gemini T=1 s0 ({analyzer})", a / f"agent_routed{t}{s}"),
            (f"No screen, no Gemini ({analyzer})", a / f"agent_routed_no_screen_noplanner{s}"),
            (f"No record, no Gemini ({analyzer})", a / f"agent_routed_no_record_noplanner{s}"),
            (f"No zoom, no Gemini ({analyzer})", a / f"agent_routed_no_zoom_noplanner{s}")]


def main_table(ctx: Ctx, split: str = "test") -> str:
    o, b = ctx.out, ctx.best
    rows = [("Record only (Gemini)", o / "agent" / "record_only")]
    rows += [(f"Thumbnail ({a})", o / "baseline_thumbnail" if a == "medgemma_4b" else
              o / "controls" / f"baseline_thumbnail{suffix(a)}") for a in ANALYZERS]
    rows += [(f"VLM-direct ({a})", o / "vlm_direct" / split / a) for a in ANALYZERS]
    rows += [("CONCH-direct (frozen)", o / "conch" / split / "frozen"),
             ("Old agent", o / "agent" / "agent"), ("Old agent + CONCH", o / "conch_agent" / split / "agent_conch")]
    rows += routed_rows(ctx, b)
    lines = [f"## Main results ({split})", "", ACC_HEADER + " Gemini req/q | Forced | vs CONCH-direct | "
             "vs old agent |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    maps: dict[str, dict] = {}
    rendered = []
    for name, path in rows:
        row, cm = acc_row(ctx, name, path, split)
        maps[name] = cm
        rendered.append((name, path, row, cm))
    # majority-answer baseline from the ground-truth letter distribution of the split
    from collections import Counter

    qs = [ctx.q[q] for q in ctx.split[split]]
    maj = Counter(q["answer_letter"] for q in qs).most_common(1)
    if maj:
        lines.append(f"| Majority letter ({maj[0][0]}) | {len(qs)} | {ci(maj[0][1], len(qs))} | | | | | | | | |")
    for name, path, row, cm in rendered:
        if cm is None:
            lines.append(row + " | | | |")
            continue
        m = read_json(path / "metrics.json") or {}
        r = m.get("routing") or {}
        ts = m.get("tool_stats") or {}
        req = r.get("mean_gemini_requests", ts.get("mean_turns"))
        forced = (ts.get("answer_sources") or {}).get("forced_submit")
        tests = []
        for ref in ("CONCH-direct (frozen)", "Old agent"):
            if maps.get(ref) is None or name == ref:
                tests.append("")
                continue
            x, y, p = mcnemar(cm, maps[ref])
            tests.append(f"+{x}/-{y}, p={p:.3g}" if p is not None else f"+{x}/-{y}")
        req_s = "" if req is None else round(req, 2)
        forced_s = "" if forced is None else forced
        lines.append(row + f" {req_s} | {forced_s} | {tests[0]} | {tests[1]} |")
    return "\n".join(lines) + "\n" + footer(ctx)


def routing(ctx: Ctx) -> str:
    """Gemini overrides of the rule in the routed runs: how often, and whether they helped."""
    lines = ["## Routed agent: rule vs Gemini", "",
             "| Run | n | Rule correct | Final correct | Overrides | Override right | Override wrong | "
             "Rule fallbacks | Gemini req/q (max) | LLM errors |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for d in sorted((ctx.out / "agent").glob("agent_routed*")):
        traces = [json.loads(f.read_text()) for f in sorted((d / "traces").glob("*.json"))] if (d / "traces").exists() \
            else []
        if not traces:
            continue
        ctx.sources.append(ctx.rel(d / "traces"))
        gt = {t["qid"]: ctx.q[t["qid"]]["answer_letter"] if t["qid"] in ctx.q else None for t in traces}
        ov = [t for t in traces if t["final"].get("overridden")]
        good = sum(t["final"]["answer"] == gt[t["qid"]] for t in ov)
        bad = sum(t["final"].get("rule_answer") == gt[t["qid"]] for t in ov)
        req = [t["counts"].get("gemini_requests", 0) for t in traces]
        errs = sum(t["counts"].get("llm_errors", 0) > 0 for t in traces)
        rule_ok = sum(t["final"].get("rule_answer") == gt[t["qid"]] for t in traces)
        final_ok = sum(t["final"]["answer"] == gt[t["qid"]] for t in traces)
        lines.append(f"| {d.name} | {len(traces)} | {rule_ok} | {final_ok} | {len(ov)} | {good} | {bad} | "
                     f"{sum(t['final']['source'] == 'rule_fallback' for t in traces)} | "
                     f"{sum(req) / len(req):.2f} ({max(req)}) | {errs} |")
    return "\n".join(lines) + "\n" + footer(ctx)


def e7(ctx: Ctx) -> str:
    lines = ["## Record-only (Gemini, no images)", "", ACC_HEADER, "|---|---|---|---|---|---|---|"]
    d = ctx.out / "agent" / "record_only"
    for split in ("dev", "test"):
        lines.append(acc_row(ctx, f"record_only {split}", d, split)[0])
    m = read_json(d / "metrics.json")
    if m:
        ts = m.get("tool_stats", {})
        lines += ["", f"Mean turns {ts.get('mean_turns')}, mean tool calls {ts.get('mean_tool_calls')}, "
                      f"answer sources {ts.get('answer_sources')}, LLM errors {ts.get('llm_errors')}, "
                      f"predicted letters {m.get('predicted_letter_distribution')}."]
    return "\n".join(lines) + "\n" + footer(ctx)


def e8(ctx: Ctx) -> str:
    lines = ["## Stability", "", "| Study | Runs | n | Accuracy mean ± SD | Same answer in all runs | Fleiss' κ | "
             "Majority-vote accuracy [cluster 95%] |", "|---|---|---|---|---|---|---|"]
    for f in sorted((ctx.out / "stability").glob("*.json")):
        s = read_json(f)
        if not s or "n_runs" not in s:
            continue
        ctx.sources.append(ctx.rel(f))
        sd = f"{100 * s['accuracy_sd']:.1f}" if s["accuracy_sd"] is not None else "-"
        k = f"{s['fleiss_kappa']:.3f}" if s["fleiss_kappa"] is not None else "-"
        lo, hi = s["majority_vote_cluster_bootstrap_95"] or (0, 0)
        lines.append(f"| {f.stem} | {s['n_runs']} | {s['n_questions']} | {100 * s['accuracy_mean']:.1f}% ± {sd} | "
                     f"{100 * s['same_answer_all_runs']:.1f}% | {k} | {100 * s['majority_vote_accuracy']:.1f}% "
                     f"[{100 * lo:.1f}, {100 * hi:.1f}] |")
    rep = ctx.out / "replay" / ctx.best / "neutral" / "summary.json"
    s = read_json(rep)
    lines += ["", "### E8c analyzer wording / sampling flips"]
    if s:
        ctx.sources.append(ctx.rel(rep))
        fr = s["flip_rate"]
        lines.append(f"{ctx.best}: rewording flips {fr['rewording']['flips']}/{fr['rewording']['pairs']}, sample flips "
                     f"{fr['sample']['flips']}/{fr['sample']['pairs']} (samples {s.get('samples')}, "
                     f"perturb {s.get('perturb')}).")
    else:
        lines.append("not run")
    sens = ctx.out / "conch" / "test_conch_sensitivity" / "grid_summary.json"
    g = read_json(sens)
    lines += ["", "### E8d CONCH crop settings (test, sensitivity only)"]
    if g:
        ctx.sources.append(ctx.rel(sens))
        lines += ["| Config | Overall | Histologic type | Invasion |", "|---|---|---|---|"]
        for c in g["configs"]:
            bt = c["by_type"]
            q0 = "/".join(map(str, bt.get("HE_histologic_type", ["-"])))
            q1 = "/".join(map(str, bt.get("HE_invasion", ["-"])))
            lines.append(f"| {c['name']} | {c['correct']}/{c['n']} | {q0} | {q1} |")
    else:
        lines.append("not run")
    return "\n".join(lines) + "\n" + footer(ctx)


def choose_best(ctx: Ctx) -> tuple[str | None, str]:
    """The pre-declared image-model rule, applied mechanically on dev outputs.

    1. highest VLM-direct dev accuracy; 2. ties -> larger neutral dev replay crop gap (present - absent);
    3. remaining ties -> lower VLM-direct dev wall time per question. Analyzers missing either input are skipped.
    """
    rows = []
    for a in ANALYZERS:
        m = read_json(ctx.out / "vlm_direct" / "dev" / a / "metrics.json")
        r = read_json(ctx.out / "replay" / a / "neutral_dev" / "summary.json")
        if not m or not r:
            rows.append((a, None, None, None))
            continue
        gap = r["invasion_yes"]["differences"]["crop"]["difference"]
        rows.append((a, m["overall"]["correct"], gap if gap is not None else float("-inf"),
                     m["wall_time_s"] / max(m["overall"]["n"], 1)))
    ok = [x for x in rows if x[1] is not None]
    best = sorted(ok, key=lambda x: (-x[1], -x[2], x[3]))[0][0] if ok else None
    lines = ["## Image-model choice (dev; pre-declared rule)", "",
             "| Analyzer | VLM-direct dev correct | Neutral dev crop gap | s per question | Chosen |",
             "|---|---|---|---|---|"]
    for a, c, g, t in rows:
        if c is None:
            lines.append(f"| {a} | not run | | | |")
            continue
        gs = f"{100 * g:+.1f} pp" if g != float("-inf") else "-"
        lines.append(f"| {a} | {c}/22 | {gs} | {t:.1f} | {'**BEST**' if a == best else ''} |")
    return best, "\n".join(lines) + "\n"


def best_table(ctx: Ctx) -> str:
    return choose_best(ctx)[1]


EXPERIMENTS = {"replay": [e1], "controls": [e2], "vlm_direct": [e3, best_table], "router": [e4],
               "main": [main_table, routing], "record_only": [e7], "stability": [e8],
               "summary": [main_table, routing, e1, e3, e8]}
