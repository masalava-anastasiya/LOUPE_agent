"""VLM-direct baseline: the analyzer answers the MCQ on the frozen CONCH-direct crops, then majority vote.

For each question of --split, the top-K tissue cells (frozen CONCH-direct: configs/conch_frozen.yaml top_k and the
magnification for the question type) are cropped with the localizer; --analyzer answers the multiple-choice question
on each crop (thumbnail-baseline template with a crop preamble, vlm_direct.crop_preamble); the parsed letters are
majority-voted (ties -> earliest letter; see loupe.baselines.vlm_direct).

Writes outputs/vlm_direct/<split>/<analyzer>[_shift{K}]/{predictions.jsonl, metrics.json} (eval.report.compute_metrics).

Usage: python scripts/vlm_direct.py --split dev|test --analyzer NAME [--option-shift K] [--limit N] [--resume]
       [--max-new-tokens 32] [--mock]
--mock: synthetic slides (loupe.mock_env), MockAnalyzer answering "B", output under cache/mock/outputs/vlm_direct/.
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import yaml

from loupe.baselines.conch_direct import slide_id_of, top_cells
from loupe.baselines.thumbnail_only import single_scc_option
from loupe.baselines.vlm_direct import crop_prompt, majority_vote, parse_answer
from loupe.config import REPO_ROOT, load_config, set_seed
from loupe.eval.option_shift import shift_options
from loupe.eval.report import compute_metrics
from loupe.eval.splits import split_questions
from loupe.runs import run_dir_name
from loupe.tools.factory import build_analyzer, build_localizer
from loupe.tools.image_analyzer import MockAnalyzer

logger = logging.getLogger("vlm_direct")


def predict(q: dict, loc, analyzer, frozen: dict, preamble: str) -> dict:
    """One prediction record (per-crop answers, vote, correctness)."""
    q0 = q["question_type"] == "HE_histologic_type"
    mag = frozen["q0_magnification"] if q0 else frozen["q1_magnification"]
    letters = list(q["options"])
    prompt = crop_prompt(q, mag, preamble)
    per_crop, error = [], None
    try:
        crops = top_cells(slide_id_of(q), loc, mag, frozen["top_k"])
    except RuntimeError as e:
        crops, error = [], str(e)
    for c in crops:
        out = analyzer.analyze(c["path"], prompt)
        per_crop.append({"image_id": c["crop_id"], "raw": out.get("answer"), "error": out.get("error"),
                         "parsed": parse_answer(out.get("answer"), letters) if "error" not in out else None,
                         "input_image_size": out.get("input_image_size"), "cached": out.get("cached")})
    letter = majority_vote([c["parsed"] for c in per_crop])
    return {"qid": q["qid"], "patient_id": q["patient_id"], "question_type": q["question_type"],
            "mode": "vlm_direct", "analyzer": getattr(analyzer, "name", analyzer.model_id), "magnification": mag,
            "prompt": prompt, "per_crop": per_crop, "votes": [c["parsed"] for c in per_crop],
            "raw_output": json.dumps([c["raw"] for c in per_crop]), "parsed": letter, "parse_ok": letter is not None,
            "ground_truth": q["answer_letter"], "correct": letter == q["answer_letter"], "n_options": len(letters),
            "error": error, "single_scc_option": q0 and single_scc_option(q),
            **({"option_shift": q["option_shift"]} if q.get("option_shift") else {})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--analyzer", default=None, help="name in configs/analyzers.yaml")
    ap.add_argument("--option-shift", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=None, help="answer budget (default vlm_direct.answer_budget)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="keep questions already in predictions.jsonl")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--flags", default="configs/question_flags.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("loupe.tools.calllog").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    root, mock_root = REPO_ROOT / "outputs/vlm_direct", None
    if args.mock:
        from loupe.mock_env import MOCK_ROOT, mock_config

        cfg, mock_root, root = mock_config(cfg), MOCK_ROOT, MOCK_ROOT / "outputs/vlm_direct"
    seed = args.seed if args.seed is not None else cfg.seed
    set_seed(seed)
    name = args.analyzer or cfg.raw["models"].get("analyzer", "medgemma_4b")
    vcfg = cfg.raw["vlm_direct"]
    analyzer = MockAnalyzer("B") if args.mock else build_analyzer(cfg, name=name, seed=seed)
    if args.mock:
        analyzer.name = name
    if hasattr(analyzer, "max_new_tokens"):
        analyzer.max_new_tokens = args.max_new_tokens or vcfg["answer_budget"]
    frozen = yaml.safe_load((REPO_ROOT / "configs/conch_frozen.yaml").read_text())["conch_direct"]
    flags = yaml.safe_load((REPO_ROOT / args.flags).read_text())
    qs = split_questions(args.split, mock_root)[: args.limit]
    if args.option_shift:
        qs = [shift_options(q, args.option_shift) for q in qs]
    out = root / args.split / run_dir_name(name, option_shift=args.option_shift)
    out.mkdir(parents=True, exist_ok=True)
    pf = out / "predictions.jsonl"
    old = {json.loads(x)["qid"]: json.loads(x) for x in pf.read_text().splitlines()} if args.resume and pf.exists() \
        else {}
    loc = build_localizer(cfg)
    t0 = time.time()
    preds = []
    for q in qs:
        p = old.get(q["qid"]) or predict(q, loc, analyzer, frozen, vcfg["crop_preamble"])
        preds.append(p)
        logger.info("%s -> %s (votes %s) gt %s", q["qid"], p["parsed"], p["votes"], q["answer_letter"])
        pf.write_text("".join(json.dumps(x) + "\n" for x in preds))
    m = compute_metrics(preds, flags, seed)
    m.update({"split": args.split, "analyzer": name, "params": getattr(analyzer, "params", None),
              "option_shift": args.option_shift, "frozen_crops": {k: frozen[k] for k in
                                                                  ("top_k", "q0_magnification", "q1_magnification")},
              "tie_break": "earliest letter", "wall_time_s": round(time.time() - t0, 1)})
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    o = m["overall"]
    logger.info("%s %s: %d/%d (%.3f)", args.split, name, o["correct"], o["n"], o["accuracy"])


if __name__ == "__main__":
    main()
