"""Run the Gemini planner + tools on the subset (full agent and/or no-localizer ablation).

Per variant writes outputs/agent/<variant>/:
  traces/<qid>.json + traces/<qid>.md   full trace per question
  predictions.jsonl                      same record format as run_baseline.py (scored identically)
  metrics.json                           accuracy + CIs (eval.report.compute_metrics) + tool statistics
and outputs/agent/comparison.json with paired comparisons against the thumbnail baseline.

Routed variants (loupe/agent/router.py): agent_routed and the ablation presets agent_routed_no_screen,
agent_routed_no_record, agent_routed_no_zoom (settings: agent.routed / agent.routed_presets in configs/default.yaml).
--planner-mode none runs Phase 1 + the decision rule only (no Gemini) into <variant>_noplanner/.
--option-shift K cyclically shifts option texts over the letters (outputs suffixed _shift{K}).
--mock runs everything on the synthetic mock dataset (loupe.mock_env) with MockAnalyzer, MockConch and a
rule-based mock planner, writing to cache/mock/outputs/agent/.

Usage: python scripts/run_agent.py [--variants agent agent_no_localizer] [--limit N] [--qids ...]
       [--mock-analyzer] [--max-steps 8] [--temperature T] [--seed S] [--analyzer NAME] [--mock]
       python scripts/run_agent.py --variants agent_routed [--planner-mode none] [--mock]

Runs with a planner temperature or seed other than the config defaults (models.planner_temperature, seed)
are written to <out-root>/<variant>_t{T}_s{S}/, and a non-default --analyzer adds _<analyzer>
(see loupe.runs.run_dir_name).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import statistics
import time
from collections import Counter
from pathlib import Path

import yaml

from loupe.agent.llm import GeminiLLM
from loupe.agent.planner import Limits, run_question, system_prompt, task_message
from loupe.agent.toolbox import AgentToolbox
from loupe.agent.trace import write_trace
from loupe.baselines.thumbnail_only import single_scc_option
from loupe.config import REPO_ROOT, load_config, set_seed
from loupe.eval.option_shift import shift_options
from loupe.eval.report import compare_modes, compute_metrics
from loupe.runs import run_dir_name
from loupe.tools.factory import build_analyzer, build_localizer, build_record_retriever

logger = logging.getLogger("run_agent")


def prediction_record(q: dict, trace: dict) -> dict:
    """Baseline-compatible prediction record from a trace."""
    ans = trace["final"]["answer"]
    prompt = (trace["system_prompt"] or "") + "\n" + (trace["task_message"] or "")  # None: routed, no planner
    return {"qid": q["qid"], "patient_id": q["patient_id"], "question_type": q["question_type"],
            "mode": trace["variant"], "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "raw_output": json.dumps(trace["final"]), "parsed": ans, "parse_ok": ans is not None,
            "answer_source": trace["final"]["source"], "ground_truth": q["answer_letter"],
            "correct": ans == q["answer_letter"], "n_options": len(q["options"]),
            "single_scc_option": q["question_type"] == "HE_histologic_type" and single_scc_option(q),
            "error": "llm_error" if trace["counts"]["llm_errors"] else None, "turns": trace["counts"]["turns"],
            "tool_calls": trace["counts"]["tool_calls"], "wall_s": trace["wall_s"], "tokens": trace["tokens"],
            **({"option_shift": q["option_shift"]} if q.get("option_shift") else {})}


def evidence_grounding(trace: dict) -> dict:
    """Do evidence items cite image ids that were actually analyzed? (a cheap groundedness proxy)."""
    analyzed = {s["args"].get("image_id") for s in trace["steps"]
                if s["tool"] == "analyze_image" and not s.get("error")}
    created = {s["observation"].get("image_id") for s in trace["steps"] if s["tool"] == "get_crop"} | {"thumbnail"}
    created, analyzed = {i for i in created if i}, {i for i in analyzed if i}  # failed calls have no image id
    items = trace["final"]["evidence"]
    cited = [next((i for i in sorted(created | analyzed, key=len, reverse=True) if i and i in e), None) for e in items]
    return {"items": len(items), "cite_image": sum(c is not None for c in cited),
            "cite_analyzed_image": sum(c in analyzed for c in cited if c),
            "cite_unanalyzed_image": sum(c not in analyzed for c in cited if c)}


def tool_stats(traces: list[dict]) -> dict:
    """Mean steps, calls per tool, error rates, latency, tokens, answer sources."""
    n = len(traces)
    calls = sum(t["counts"]["tool_calls"] for t in traces)
    by_tool: Counter = Counter()
    for t in traces:
        by_tool.update(t["counts"]["by_tool"])
    step_lat: dict[str, list[float]] = {}
    for t in traces:
        for s in t["steps"]:
            if "latency_s" in s:
                step_lat.setdefault(s["tool"], []).append(s["latency_s"])
    planner_lat = [tu["latency_s"] for t in traces for tu in t["turns"] if "latency_s" in tu and not tu.get("cached")]
    return {
        "n_questions": n,
        "mean_turns": statistics.mean(t["counts"]["turns"] for t in traces),
        "mean_tool_calls": calls / n,
        "mean_calls_by_tool": {k: v / n for k, v in sorted(by_tool.items())},
        "tool_errors": sum(t["counts"]["tool_errors"] for t in traces),
        "tool_error_rate": sum(t["counts"]["tool_errors"] for t in traces) / calls if calls else 0.0,
        "invalid_submits": sum(t["counts"]["invalid_submits"] for t in traces),
        "no_call_turns": sum(t["counts"]["no_call_turns"] for t in traces),
        "llm_errors": sum(t["counts"]["llm_errors"] for t in traces),
        "budget_rejected_calls": sum(t["counts"]["budget_rejected_calls"] for t in traces),
        "llm_retries": sum(tu.get("retries", 0) for t in traces for tu in t["turns"]),
        "answer_sources": dict(Counter(t["final"]["source"] for t in traces)),
        "mean_wall_s_per_question": statistics.mean(t["wall_s"] for t in traces),
        "mean_tool_latency_s": {k: statistics.mean(v) for k, v in sorted(step_lat.items())},
        "mean_planner_call_latency_s": statistics.mean(planner_lat) if planner_lat else None,
        "planner_calls_uncached": len(planner_lat),
        "mean_prompt_tokens": statistics.mean(t["tokens"]["prompt"] for t in traces),
        "mean_output_tokens": statistics.mean(t["tokens"]["output"] for t in traces),
        "total_tokens": sum(t["tokens"]["prompt"] + t["tokens"]["output"] for t in traces),
        "evidence_grounding": {k: sum(evidence_grounding(t)[k] for t in traces)
                               for k in ("items", "cite_image", "cite_analyzed_image", "cite_unanalyzed_image")},
    }


def planner_temperature(cfg, args) -> float:
    """--temperature if given, else models.planner_temperature (default 0.0)."""
    if getattr(args, "temperature", None) is not None:
        return float(args.temperature)
    return float(cfg.raw["models"].get("planner_temperature", 0.0))


ROUTED = ("agent_routed", "agent_routed_no_screen", "agent_routed_no_record", "agent_routed_no_zoom")
VARIANTS = ("agent", "agent_no_localizer", "agent_conch") + ROUTED + ("record_only",)


def planner_mode(cfg, args, variant: str) -> str:
    """Routed variants: --planner-mode, else agent.routed.planner_mode; other variants always use Gemini."""
    if variant not in ROUTED:
        return "gemini"
    return args.planner_mode or cfg.raw["agent"]["routed"].get("planner_mode", "gemini")


def out_name(variant: str, cfg, args, seed: int) -> str:
    """Output directory name; non-default settings get suffixes (loupe.runs.run_dir_name).

    Routed variants run with --planner-mode none are written to <variant>_noplanner (Phase 1 + rule only).
    """
    base = variant + ("_noplanner" if planner_mode(cfg, args, variant) == "none" else "")
    return run_dir_name(base, temperature=planner_temperature(cfg, args),
                        default_temperature=float(cfg.raw["models"].get("planner_temperature", 0.0)),
                        seed=seed, default_seed=cfg.seed, analyzer=args.analyzer,
                        prompt_mode="legacy" if variant in ROUTED else args.prompt_mode,
                        option_shift=getattr(args, "option_shift", 0))


def build_llm(cfg, args, seed: int):
    """GeminiLLM, or the rule-based MockPlannerLLM with --mock."""
    if args.mock:
        from loupe.agent.llm import MockPlannerLLM

        return MockPlannerLLM()
    a = cfg.raw["agent"]
    return GeminiLLM(cfg.planner_model, cfg.gemini_api_key, cfg.raw["models"].get("planner_timeout_s", 60), seed,
                     Path(a["planner_cache_dir"]) if Path(a["planner_cache_dir"]).is_absolute()
                     else REPO_ROOT / a["planner_cache_dir"], temperature=planner_temperature(cfg, args))


def build_conch(cfg, args):
    from loupe.tools.conch_classifier import ConchClassifier, MockConch

    return MockConch() if (args.mock_analyzer or args.mock) else ConchClassifier(hf_token=cfg.hf_token)


def make_runner(variant: str, cfg, args, seed: int):
    """(question -> trace function, metadata for metrics.json) for one variant."""
    a = cfg.raw["agent"]
    analyzer = build_analyzer(cfg, mock=args.mock_analyzer or args.mock, name=args.analyzer, seed=seed)
    if hasattr(analyzer, "max_new_tokens"):
        analyzer.max_new_tokens = a["analyzer_max_new_tokens"]
    loc = build_localizer(cfg)
    if variant in ROUTED:
        return _routed_runner(variant, cfg, args, seed, analyzer, loc)
    use_loc = variant in ("agent", "agent_conch")
    use_conch = variant == "agent_conch"
    limits = Limits(args.max_steps or a["max_steps"], a["max_tool_calls"], a["max_total_tokens"])
    llm = build_llm(cfg, args, seed)
    rr = build_record_retriever(cfg)
    conch = build_conch(cfg, args) if use_conch else None
    if variant == "record_only":  # Gemini + get_patient_record only (same withheld fields), no images
        from loupe.agent.planner import record_only_prompt
        from loupe.agent.tool_schemas import RECORD, submit_answer

        system = record_only_prompt(limits)
        # same record wording as the routed variants (agent.record_only.humanize_record_codes)
        rr = build_record_retriever(cfg, humanize=a.get("record_only", {}).get("humanize_record_codes", False))

        def run_record_only(q: dict, slide_id: str) -> dict:
            tb = AgentToolbox(rr, loc, analyzer, q["patient_id"], slide_id, only_tools=["get_patient_record"])
            return run_question(q, slide_id, llm, tb, limits, system=system,
                                tools=[RECORD, submit_answer(list(q["options"]))], variant="record_only")

        return run_record_only, {"use_localizer": False, "limits": vars(limits), "planner_model": cfg.planner_model,
                                 "system_prompt": system}, analyzer

    def run(q: dict, slide_id: str) -> dict:
        tb = AgentToolbox(rr, loc, analyzer, q["patient_id"], slide_id, use_localizer=use_loc, conch=conch,
                          prompt_mode=args.prompt_mode)
        return run_question(q, slide_id, llm, tb, limits, use_localizer=use_loc, use_conch=use_conch)

    meta = {"use_localizer": use_loc, "limits": vars(limits), "planner_model": cfg.planner_model,
            "system_prompt": system_prompt(use_loc, limits, use_conch)}
    return run, meta, analyzer


def _routed_runner(variant: str, cfg, args, seed: int, analyzer, loc):
    from loupe.agent import router

    rcfg = router.routed_config(cfg.raw, variant)
    prompts = yaml.safe_load((REPO_ROOT / "configs/conch_prompts.yaml").read_text())
    frozen = yaml.safe_load((REPO_ROOT / "configs/conch_frozen.yaml").read_text())["conch_direct"]
    rule, rule_source = router.load_rule(rcfg, REPO_ROOT)
    mode = planner_mode(cfg, args, variant)
    llm = None if mode == "none" else build_llm(cfg, args, seed)
    rr = build_record_retriever(cfg, humanize=rcfg.get("humanize_record_codes", False))
    conch = build_conch(cfg, args)
    screen_cfg = {"prompts": prompts, "frozen": frozen}

    def run(q: dict, slide_id: str) -> dict:
        tb = router.build_toolbox(q, slide_id, rr, loc, analyzer, conch, rcfg, screen_cfg)
        return router.run_routed(q, slide_id, llm, tb, rcfg, frozen, prompts["q1_invasion"], rule, variant)

    meta = {"use_localizer": True, "routing": rcfg, "rule": rule, "rule_source": rule_source, "planner_mode": mode,
            "system_prompt": router.routed_system_prompt(rcfg, rcfg["use_record"]) if llm else None,
            "planner_model": llm.model if llm else "none"}
    return run, meta, analyzer


def routing_stats(traces: list[dict], questions: list[dict]) -> dict:
    """Routed variants: Gemini requests, overrides, rule fallbacks and the rule's own accuracy."""
    gt = {q["qid"]: q["answer_letter"] for q in questions}
    n = len(traces)
    return {"mean_gemini_requests": sum(t["counts"].get("gemini_requests", 0) for t in traces) / n,
            "max_gemini_requests": max(t["counts"].get("gemini_requests", 0) for t in traces),
            "mean_router_calls": sum(t["counts"].get("router_calls", 0) for t in traces) / n,
            "overridden": sum(bool(t["final"].get("overridden")) for t in traces),
            "rule_fallbacks": sum(t["final"]["source"] == "rule_fallback" for t in traces),
            "rule_correct": sum(t["final"].get("rule_answer") == gt[t["qid"]] for t in traces),
            "final_correct": sum(t["final"]["answer"] == gt[t["qid"]] for t in traces), "n": n}


def run_variant(variant: str, questions: list[dict], cfg, args, flags: dict, seed: int) -> list[dict]:
    """Run one agent variant over the questions; write traces, predictions, metrics."""
    a = cfg.raw["agent"]
    temperature = planner_temperature(cfg, args)
    run, meta, analyzer = make_runner(variant, cfg, args, seed)
    out = Path(args.out_root) / out_name(variant, cfg, args, seed)
    preds, traces = [], []
    t0 = time.time()
    for i, q in enumerate(questions, 1):
        slide_id = Path(q["slide"]["filename"]).stem
        existing = out / "traces" / f"{q['qid']}.json"
        if args.resume and existing.exists():  # resumable runs: reuse a finished question's trace
            tr = json.loads(existing.read_text())
            tr["resumed"] = True
        else:
            tr = run(q, slide_id)
            ok = tr["final"]["answer"] == q["answer_letter"]
            tr["evaluation_only"] = {"ground_truth": q["answer_letter"], "correct": ok}
            write_trace(tr, out / "traces")
        traces.append(tr)
        preds.append(prediction_record(q, tr))
        c = tr["counts"]
        logger.info("[%s %d/%d] %s -> %s (%s) gt %s | %d turns, %d calls %s, %d errors, %.0fs", variant, i,
                    len(questions), q["qid"], tr["final"]["answer"], tr["final"]["source"], q["answer_letter"],
                    c["turns"], c["tool_calls"], c["by_tool"], c["tool_errors"], tr["wall_s"])
    with (out / "predictions.jsonl").open("w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    metrics = compute_metrics(preds, flags, seed)
    if out.name != variant:  # non-default settings only: old variants' metrics.json keep their exact keys
        metrics["run_settings"] = {"planner_temperature": temperature, "seed": seed, "analyzer": args.analyzer,
                                   "analyzer_prompt_mode": args.prompt_mode,
                                   "analyzer_params": getattr(analyzer, "params", None)}
    if variant in ROUTED:
        metrics["routing"] = {**{k: meta[k] for k in ("routing", "rule", "rule_source", "planner_mode")},
                              **routing_stats(traces, questions)}
    metrics.update({"variant": variant, "planner_model": meta["planner_model"],
                    "analyzer_model": cfg.analyzer_model if out.name == variant and variant not in ROUTED
                    else analyzer.model_id,
                    "use_localizer": meta["use_localizer"], "planner_sees_images": a["planner_sees_images"],
                    "limits": meta.get("limits", traces[0]["limits"]),
                    "analyzer_max_new_tokens": a["analyzer_max_new_tokens"],
                    "mock_analyzer": args.mock_analyzer or args.mock, "system_prompt": meta["system_prompt"],
                    "task_message_example": task_message(questions[0], Path(questions[0]["slide"]["filename"]).stem),
                    "tool_stats": tool_stats(traces), "wall_time_s": round(time.time() - t0, 1)})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    o = metrics["overall"]
    logger.info("%s: acc %.3f (%d/%d) Wilson %s | majority %.3f | mean turns %.1f, calls %.1f, tool err rate %.3f",
                variant, o["accuracy"], o["correct"], o["n"], tuple(round(x, 3) for x in o["wilson_95"]),
                metrics["majority_accuracy"], metrics["tool_stats"]["mean_turns"],
                metrics["tool_stats"]["mean_tool_calls"], metrics["tool_stats"]["tool_error_rate"])
    return preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--qids", nargs="*", default=None)
    ap.add_argument("--variants", nargs="+", default=["agent"], choices=list(VARIANTS))
    ap.add_argument("--planner-mode", choices=["gemini", "none"], default=None,
                    help="routed variants: none = Phase 1 + rule only (default: agent.routed.planner_mode)")
    ap.add_argument("--mock", action="store_true",
                    help="mock dataset, MockAnalyzer, MockConch and a rule-based mock planner (no GPU, no network)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--option-shift", type=int, default=0, help="shift option texts by K letters")
    ap.add_argument("--analyzer", default=None, help="name in configs/analyzers.yaml")
    ap.add_argument("--prompt-mode", choices=["legacy", "neutral"], default=None,
                    help="analyzer prompt mode (default: tools.analyzer_prompt_mode)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="planner temperature (default: models.planner_temperature)")
    ap.add_argument("--mock-analyzer", action="store_true")
    ap.add_argument("--resume", action="store_true", help="skip questions whose trace already exists in --out-root")
    ap.add_argument("--manifest", default=None, help="default outputs/subset/subset_manifest.json")
    ap.add_argument("--flags", default="configs/question_flags.yaml")
    ap.add_argument("--baseline", default="outputs/baseline_thumbnail/predictions.jsonl")
    ap.add_argument("--out-root", default=None, help="default outputs/agent (--mock: cache/mock/outputs/agent)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "google_genai.models", "loupe.tools.calllog"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(args.config)
    if args.mock:  # synthetic dataset; never touches real data, caches or outputs
        from loupe.mock_env import MOCK_ROOT, mock_config

        cfg = mock_config(cfg)
        args.manifest = args.manifest or str(MOCK_ROOT / "manifest.json")
        args.out_root = args.out_root or str(MOCK_ROOT / "outputs/agent")
        args.baseline = str(MOCK_ROOT / "outputs/baseline_thumbnail/predictions.jsonl")
    args.manifest = args.manifest or "outputs/subset/subset_manifest.json"
    args.out_root = args.out_root or "outputs/agent"
    args.analyzer = args.analyzer or cfg.raw["models"].get("analyzer", "medgemma_4b")
    args.prompt_mode = args.prompt_mode or cfg.raw["tools"].get("analyzer_prompt_mode", "legacy")
    seed = args.seed if args.seed is not None else cfg.seed
    set_seed(seed)
    questions = json.loads((REPO_ROOT / args.manifest).read_text())["questions"]
    if args.qids:
        questions = [q for q in questions if q["qid"] in set(args.qids)]
    questions = questions[: args.limit]
    if args.option_shift:
        questions = [shift_options(q, args.option_shift) for q in questions]
    flags = yaml.safe_load((REPO_ROOT / args.flags).read_text())
    all_preds = {v: run_variant(v, questions, cfg, args, flags, seed) for v in args.variants}
    base = REPO_ROOT / args.baseline
    if base.exists() and not args.option_shift:  # (letters of shifted runs are not comparable)
        qids = {q["qid"] for q in questions}
        all_preds = {"thumbnail_baseline": [json.loads(x) for x in base.read_text().splitlines()
                                            if json.loads(x)["qid"] in qids], **all_preds}
    if len(all_preds) > 1:
        comp = compare_modes(all_preds)
        # Old variants keep writing <out-root>/comparison.json. A run with any new variant writes
        # comparison_<variants>.json instead, so it never overwrites the committed comparison of the old variants.
        old = set(args.variants) <= {"agent", "agent_no_localizer", "agent_conch"}
        name = "comparison.json" if old else "comparison_" + "+".join(
            out_name(v, cfg, args, seed) for v in args.variants) + ".json"
        (Path(args.out_root) / name).write_text(json.dumps(comp, indent=2))
        logger.info("comparison (%s): %s", name, comp)


if __name__ == "__main__":
    main()
