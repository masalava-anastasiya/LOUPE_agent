"""Replay the agent's analyze_image questions with another analyzer, prompt mode and rewordings.

Collects every successful analyze_image step from --traces (image id, question, qid, image path; a missing crop is
regenerated with the localizer from the slide id and image id) and re-asks each pair with --analyzer in
--prompt-mode legacy (question + the original suffix) or neutral (FINAL-line template, verdicts).
--perturb framing adds two fixed rewordings (replay.framing_prefix / replay.framing_suffix in configs/default.yaml);
--samples N adds N sampled answers per pair (greedy analyzers switch to sampling with replay.sample_temperature /
sample_top_p; the sample index is the seed, so samples are reproducible).

Writes outputs/replay/<analyzer>/<prompt_mode>/calls.jsonl and summary.json (loupe.eval.replay.summarize): yes-rate
on invasion queries by ground truth x image type with Fisher exact p-values, non-head-and-neck organ rate on thumbnail
answers, flip rates across rewordings and samples.

Usage: python scripts/replay_analyzer.py --traces outputs/agent/agent/traces outputs/scale100/agent/agent/traces \
           [--analyzer NAME] [--prompt-mode legacy|neutral] [--perturb none|framing] [--samples N]
           [--manifest outputs/subset/subset_manifest_100.json] [--split dev|test|all] [--limit N] [--resume]
           [--mock]
--split keeps only pairs of that split's questions (dev = the 22 development questions), so an analyzer can be chosen
without looking at test questions; dev/test outputs go to outputs/replay/<analyzer>/<prompt_mode>_<split>/.
--mock: synthetic traces and slides (loupe.mock_env), MockAnalyzer, output under cache/mock/outputs/replay/.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from loupe.agent.analyzer_prompts import LEGACY_SUFFIX, load_prompts, parse_verdict, wrap_neutral
from loupe.config import REPO_ROOT, load_config, set_seed
from loupe.eval.replay import collect_pairs, resolve_image, summarize
from loupe.eval.splits import split_questions
from loupe.tools.factory import build_analyzer, build_localizer
from loupe.tools.image_analyzer import VLMAnalyzer

logger = logging.getLogger("replay")


def rewordings(question: str, perturb: str, rcfg: dict) -> list[tuple[str, str]]:
    """(name, question) pairs: the original, plus the two framing rewordings."""
    out = [("none", question)]
    if perturb == "framing":
        out += [("prefix", rcfg["framing_prefix"] + question), ("suffix", question + rcfg["framing_suffix"])]
    return out


def sampled(analyzer, i: int, rcfg: dict):
    """Analyzer for sample i: sampling on (seed i + 1). MockAnalyzer is returned unchanged."""
    if not isinstance(analyzer, VLMAnalyzer):
        return analyzer
    gen = analyzer.generation if analyzer.sampling else \
        {"do_sample": True, "temperature": rcfg["sample_temperature"], "top_p": rcfg["sample_top_p"]}
    a = VLMAnalyzer(analyzer.name, {**analyzer.cfg, "generation": gen}, analyzer.device,
                    analyzer.cache_dir, analyzer.hf_token, analyzer.log, seed=i + 1)
    a.max_new_tokens = analyzer.max_new_tokens
    return a


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--traces", nargs="+", default=None, help="trace directories (*.json)")
    ap.add_argument("--analyzer", default=None, help="name in configs/analyzers.yaml")
    ap.add_argument("--prompt-mode", choices=["legacy", "neutral"], default="legacy")
    ap.add_argument("--perturb", choices=["none", "framing"], default="none")
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--manifest", default="outputs/subset/subset_manifest_100.json",
                    help="questions for ground truth (the 100-manifest contains the original 30)")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None, help="max (image, question) pairs")
    ap.add_argument("--resume", action="store_true", help="keep calls already in calls.jsonl")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out-root", default=None, help="default outputs/replay (--mock: cache/mock/outputs/replay)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("loupe.tools.calllog").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    out_root = Path(args.out_root or REPO_ROOT / "outputs/replay")
    manifest_f = REPO_ROOT / args.manifest
    from loupe.mock_env import MOCK_ROOT

    if args.mock:
        from loupe.mock_env import mock_config, write_mock_traces

        cfg = mock_config(cfg)
        args.traces = args.traces or [str(write_mock_traces(MOCK_ROOT, cfg))]
        manifest_f = MOCK_ROOT / "manifest.json"
        out_root = Path(args.out_root or MOCK_ROOT / "outputs/replay")
    if not args.traces:
        raise SystemExit("give --traces DIR [DIR ...] (or --mock)")
    seed = args.seed if args.seed is not None else cfg.seed
    set_seed(seed)
    name = args.analyzer or cfg.raw["models"].get("analyzer", "medgemma_4b")
    rcfg = cfg.raw["replay"]
    analyzer = build_analyzer(cfg, mock=args.mock, name=name, seed=seed)
    if hasattr(analyzer, "max_new_tokens"):
        analyzer.max_new_tokens = rcfg["answer_budget"]
    loc = build_localizer(cfg)
    prompts = load_prompts()
    manifest = {q["qid"]: q for q in json.loads(manifest_f.read_text())["questions"]}
    out = out_root / name / (args.prompt_mode if args.split == "all" else f"{args.prompt_mode}_{args.split}")
    out.mkdir(parents=True, exist_ok=True)
    calls_f = out / "calls.jsonl"
    calls = [json.loads(x) for x in calls_f.read_text().splitlines()] if args.resume and calls_f.exists() else []
    done = {c["key"] for c in calls}
    pairs = collect_pairs(args.traces)
    if args.split != "all":
        keep = {q["qid"] for q in split_questions(args.split, MOCK_ROOT if args.mock else None)}
        pairs = [p for p in pairs if p["qid"] in keep]
    pairs = pairs[: args.limit]
    logger.info("%d pairs from %d trace dirs", len(pairs), len(args.traces))
    samplers = [sampled(analyzer, i, rcfg) for i in range(args.samples)]
    with calls_f.open("a" if args.resume else "w") as fh:
        for n, p in enumerate(pairs, 1):
            path, how = resolve_image(p, loc)
            for rname, question in rewordings(p["question"], args.perturb, rcfg):
                for s, a in [(None, analyzer)] + list(enumerate(samplers)):
                    if rname != "none" and s is not None:  # samples of the original wording only
                        continue
                    key = f"{p['source']}|{p['qid']}|{p['step']}|{rname}|{s}"
                    if key in done:
                        continue
                    prompt = wrap_neutral(question, prompts) if args.prompt_mode == "neutral" \
                        else question + LEGACY_SUFFIX
                    res = a.analyze(path, prompt) if path else {"error": how}
                    q = manifest.get(p["qid"], {})
                    rec = {"key": key, **{k: p[k] for k in ("source", "qid", "step", "slide_id", "image_id")},
                           "image_type": "thumbnail" if p["image_id"] == "thumbnail" else "crop",
                           "image_path": path, "image_source": how, "question_type": q.get("question_type"),
                           "base_question": p["question"], "rewording": rname, "sample": s, "prompt": prompt,
                           "prompt_mode": args.prompt_mode, "analyzer": name, "answer": res.get("answer"),
                           "raw_answer": res.get("raw_answer"), "error": res.get("error"),
                           "verdict": parse_verdict(res.get("answer")) if args.prompt_mode == "neutral" else None,
                           "input_image_size": res.get("input_image_size"), "cached": res.get("cached"),
                           "original_answer": p["original_answer"]}
                    fh.write(json.dumps(rec) + "\n")
                    calls.append(rec)
            if n % 50 == 0:
                logger.info("%d/%d pairs", n, len(pairs))
    summary = {"analyzer": name, "prompt_mode": args.prompt_mode, "split": args.split, "perturb": args.perturb,
               "samples": args.samples,
               "traces": args.traces, "params": getattr(analyzer, "params", None), **summarize(calls, manifest)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    d = summary["invasion_yes"]["differences"]["crop"]
    logger.info("crop yes-rate present %s vs absent %s (Fisher p %s); other-organ rate %s; flips %s",
                d["yes_rate_present"], d["yes_rate_absent"], d["fisher_exact_p"],
                summary["thumbnail_other_organ"]["rate"], summary["flip_rate"])


if __name__ == "__main__":
    main()
