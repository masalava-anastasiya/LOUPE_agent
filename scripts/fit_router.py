"""Fit the routed agent's decision rule on the dev split (no Gemini) and freeze it.

Runs Phase 1 of agent_routed (loupe.agent.router.run_phase1, i.e. --planner-mode none) on every DEV question,
then evaluates every rule of configs/router_grid.yaml (written before any result) on those Phase 1 outputs and
selects the best dev accuracy (ties -> the rule enumerated first). Writes the selected rule to
configs/router_frozen.yaml (agent.routed.rule_file), which agent_routed then uses. Only dev questions are loaded,
so test labels are never read.

Outputs: outputs/router_fit/dev/<analyzer>/{phase1/<qid>.json, grid_results.json}.

Usage: python scripts/fit_router.py --split dev [--analyzer NAME] [--limit N] [--resume] [--out FILE] [--mock]
--mock: synthetic dev split (loupe.mock_env), MockAnalyzer + MockConch; writes cache/mock/router_frozen.yaml.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections import Counter
from pathlib import Path

import yaml

from loupe.agent import router
from loupe.baselines.conch_direct import slide_id_of
from loupe.config import REPO_ROOT, load_config, set_seed
from loupe.eval.splits import split_questions
from loupe.tools.factory import build_analyzer, build_localizer, build_record_retriever

logger = logging.getLogger("fit_router")


def evaluate(questions: list[dict], phase1: dict[str, dict], rules: list[dict], q1_cfg: dict) -> list[dict]:
    """Dev accuracy of every rule (same order as `rules`)."""
    out = []
    for rule in rules:
        preds = {q["qid"]: router.rule_answer(q, phase1[q["qid"]], rule, q1_cfg)[0] for q in questions}
        correct = sum(preds[q["qid"]] == q["answer_letter"] for q in questions)
        inv = [q for q in questions if q["question_type"] == "HE_invasion"]
        out.append({"rule": rule, "correct": correct, "n": len(questions),
                    "invasion_correct": sum(preds[q["qid"]] == q["answer_letter"] for q in inv), "invasion_n": len(inv),
                    "predictions": preds})
    return out


def select(results: list[dict]) -> dict:
    """Best dev accuracy; ties -> first in enumeration order."""
    best = max(r["correct"] for r in results)
    return next(r for r in results if r["correct"] == best)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--split", choices=["dev"], default="dev", help="dev only: the rule is never fitted on test")
    ap.add_argument("--analyzer", default=None, help="name in configs/analyzers.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="reuse saved Phase 1 outputs")
    ap.add_argument("--grid", default="configs/router_grid.yaml")
    ap.add_argument("--out", default=None, help="frozen rule file (default configs/router_frozen.yaml)")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("loupe.tools.calllog").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    mock_root, out_root = None, REPO_ROOT / "outputs/router_fit"
    frozen_out = Path(args.out) if args.out else REPO_ROOT / "configs/router_frozen.yaml"
    if args.mock:
        from loupe.mock_env import MOCK_ROOT, mock_config

        cfg, mock_root, out_root = mock_config(cfg), MOCK_ROOT, MOCK_ROOT / "outputs/router_fit"
        frozen_out = Path(args.out) if args.out else MOCK_ROOT / "router_frozen.yaml"
    seed = args.seed if args.seed is not None else cfg.seed
    set_seed(seed)
    name = args.analyzer or cfg.raw["models"].get("analyzer", "medgemma_4b")
    rcfg = router.routed_config(cfg.raw, "agent_routed")
    prompts = yaml.safe_load((REPO_ROOT / "configs/conch_prompts.yaml").read_text())
    frozen = yaml.safe_load((REPO_ROOT / "configs/conch_frozen.yaml").read_text())["conch_direct"]
    grid_text = (REPO_ROOT / args.grid).read_text()
    rules = router.rule_grid(yaml.safe_load(grid_text))
    questions = split_questions("dev", mock_root)[: args.limit]
    analyzer = build_analyzer(cfg, mock=args.mock, name=name, seed=seed)
    if hasattr(analyzer, "max_new_tokens"):
        analyzer.max_new_tokens = cfg.raw["agent"]["analyzer_max_new_tokens"]
    from loupe.tools.conch_classifier import ConchClassifier, MockConch

    conch = MockConch() if args.mock else ConchClassifier(hf_token=cfg.hf_token)
    rr = build_record_retriever(cfg, humanize=rcfg.get("humanize_record_codes", False))
    loc = build_localizer(cfg)
    out = out_root / "dev" / name
    (out / "phase1").mkdir(parents=True, exist_ok=True)
    phase1: dict[str, dict] = {}
    for q in questions:
        f = out / "phase1" / f"{q['qid']}.json"
        if args.resume and f.exists():
            phase1[q["qid"]] = json.loads(f.read_text())["phase1"]
            continue
        trace: dict = {"steps": []}
        tb = router.build_toolbox(q, slide_id_of(q), rr, loc, analyzer, conch, rcfg,
                                  {"prompts": prompts, "frozen": frozen})
        res = router.run_phase1(q, tb, rcfg, frozen, prompts["q1_invasion"], trace, Counter())
        phase1[q["qid"]] = res
        f.write_text(json.dumps({"qid": q["qid"], "phase1": res, "steps": trace["steps"]}, default=str))
        logger.info("phase 1 %s: %d router steps", q["qid"], len(trace["steps"]))
    results = evaluate(questions, phase1, rules, prompts["q1_invasion"])
    best = select(results)
    (out / "grid_results.json").write_text(json.dumps({"n": len(questions), "results": results}, indent=1))
    frozen_rule = {
        "rule": best["rule"],
        "selected_on": "dev", "dev_correct": best["correct"], "dev_n": best["n"],
        "dev_invasion_correct": best["invasion_correct"], "dev_invasion_n": best["invasion_n"],
        "analyzer": name, "grid_file": args.grid, "grid_sha256": hashlib.sha256(grid_text.encode()).hexdigest(),
        "selection": yaml.safe_load(grid_text)["selection"], "n_rules": len(rules),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mock": args.mock}
    frozen_out.parent.mkdir(parents=True, exist_ok=True)
    frozen_out.write_text("# Written by scripts/fit_router.py (selected on dev only). Do not edit by hand.\n"
                          + yaml.safe_dump(frozen_rule, sort_keys=False))
    logger.info("selected %s: %d/%d dev (%d/%d invasion); wrote %s", best["rule"], best["correct"], best["n"],
                best["invasion_correct"], best["invasion_n"], frozen_out)


if __name__ == "__main__":
    main()
