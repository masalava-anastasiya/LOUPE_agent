"""CONCH-direct baseline (no planner) on a split, in grid mode (dev) or frozen mode.

Per question: top-K tissue cells of the slide (existing localizer, 8x8 grid) are cropped at each grid
magnification; every crop is scored by CONCH against the question's class set(s) (configs/conch_prompts.yaml):
Q0 -> one class per option; Q1 -> per asked invasion type, a 4-class contrastive set. Raw per-crop scores
are saved, then every pre-listed aggregation configuration is evaluated (grid) or only the frozen one.

Splits: dev = subset_manifest_100.json questions after the original 30; test = original subset_manifest.json.
Writes outputs/conch/<split>/{crop_scores.json, <config>/predictions.jsonl, grid_summary.json | frozen/...}.

Usage: python scripts/conch_direct.py --split dev --grid
       python scripts/conch_direct.py --split test --frozen configs/conch_frozen.yaml
       python scripts/conch_direct.py --split test --frozen configs/conch_frozen.yaml --mock   (no GPU, no data)

--mock uses MockConch on the synthetic mock dataset (loupe.mock_env) and writes to cache/mock/outputs/conch/.
--option-shift K cyclically shifts option texts over the letters; outputs go to outputs/conch/<split>_shift{K}/.
--prompts PATH uses another class-set / crop-grid file (sensitivity runs, e.g. configs/conch_sensitivity.yaml);
outputs then go to outputs/conch/<split>_<file stem>[_shift{K}]/, so the frozen outputs are never overwritten:
       python scripts/conch_direct.py --split test --grid --prompts configs/conch_sensitivity.yaml
Crop selection and scoring are shared with the agent's screen_slide tool (loupe.baselines.conch_direct).
"""

from __future__ import annotations

import argparse
import json
import logging
import time

import yaml

from loupe.baselines.conch_direct import crops_for, predict, score_question  # noqa: F401 (crops_for re-exported)
from loupe.baselines.thumbnail_only import single_scc_option
from loupe.config import REPO_ROOT, load_config, set_seed
from loupe.eval.option_shift import shift_options
from loupe.eval.report import compute_metrics
from loupe.eval.splits import split_questions
from loupe.runs import run_dir_name
from loupe.tools.conch_classifier import ConchClassifier, MockConch
from loupe.tools.factory import build_localizer

logger = logging.getLogger("conch_direct")


def record(q: dict, letter: str, detail: dict, conf: dict) -> dict:
    return {"qid": q["qid"], "patient_id": q["patient_id"], "question_type": q["question_type"],
            "mode": "conch_direct", "config": conf, "raw_output": json.dumps(detail), "parsed": letter,
            "parse_ok": letter is not None, "ground_truth": q["answer_letter"], "correct": letter == q["answer_letter"],
            "n_options": len(q["options"]), "error": None,
            "single_scc_option": q["question_type"] == "HE_histologic_type" and single_scc_option(q),
            **({"option_shift": q["option_shift"]} if q.get("option_shift") else {})}


def grid(prompts: dict) -> list[dict]:
    """All pre-listed configurations, in the pre-declared tie-break order (mag ascending, rules as listed)."""
    out = []
    for mag in prompts["crop_grid"]["magnifications"]:
        for k in prompts["crop_grid"]["top_k_cells"]:
            for r0 in prompts["aggregation_grid"]["q0"]:
                for r1 in prompts["aggregation_grid"]["q1"]:
                    out.append({"magnification": mag, "top_k": k, "q0_rule": r0, "q1_rule": r1["rule"],
                                "q1_threshold": r1["threshold"]})
    return out


def conf_name(c: dict) -> str:
    return f"m{c['magnification']}_k{c['top_k']}_{c['q0_rule']}_{c['q1_rule']}{c['q1_threshold']}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--grid", action="store_true", help="evaluate every pre-listed configuration")
    ap.add_argument("--frozen", default=None, help="frozen config YAML (one configuration)")
    ap.add_argument("--option-shift", type=int, default=0, help="shift option texts by K letters")
    ap.add_argument("--prompts", default="configs/conch_prompts.yaml",
                    help="class sets + crop_grid + aggregation_grid YAML (default: the frozen prompts)")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("loupe.tools.calllog", "httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg.seed
    set_seed(seed)
    prompts_f = REPO_ROOT / args.prompts
    prompts = yaml.safe_load(prompts_f.read_text())
    default_prompts = prompts_f.resolve() == (REPO_ROOT / "configs/conch_prompts.yaml").resolve()
    flags = yaml.safe_load((REPO_ROOT / "configs/question_flags.yaml").read_text())
    if args.frozen:
        frozen = yaml.safe_load((REPO_ROOT / args.frozen).read_text())
        confs = [frozen["conch_direct"]]
    elif args.grid:
        confs = grid(prompts)
    else:
        raise SystemExit("choose --grid or --frozen")
    mock_root = None
    if args.mock:
        from loupe.mock_env import MOCK_ROOT, mock_config

        cfg, mock_root = mock_config(cfg), MOCK_ROOT
    qs = split_questions(args.split, mock_root)[: args.limit]
    if args.option_shift:
        qs = [shift_options(q, args.option_shift) for q in qs]
    out = (mock_root / "outputs/conch" if mock_root else REPO_ROOT / "outputs/conch") / \
        run_dir_name(args.split if default_prompts else f"{args.split}_{prompts_f.stem}",
                     option_shift=args.option_shift)
    out.mkdir(parents=True, exist_ok=True)
    conch = MockConch() if args.mock else ConchClassifier(hf_token=cfg.hf_token)
    loc = build_localizer(cfg)
    mags = sorted({c[k] for c in confs for k in ("magnification", "q0_magnification", "q1_magnification") if k in c})
    k = max(c["top_k"] for c in confs)
    t0 = time.time()
    raw = {q["qid"]: score_question(q, loc, conch, prompts, mags, k) for q in qs}
    scoring_s = time.time() - t0
    (out / "crop_scores.json").write_text(json.dumps(raw))
    summary = {"split": args.split, "prompts": args.prompts, "n": len(qs), "scoring_wall_s": round(scoring_s, 1),
               "conch_load_s": getattr(conch, "load_s", None), "configs": []}
    for conf in confs:
        name = "frozen" if args.frozen else conf_name(conf)
        preds = []
        for q in qs:
            letter, detail = predict(q, raw[q["qid"]], conf, prompts)
            preds.append(record(q, letter, detail, conf))
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "predictions.jsonl").write_text("\n".join(json.dumps(p) for p in preds) + "\n")
        m = compute_metrics(preds, flags, seed)
        (d / "metrics.json").write_text(json.dumps(m, indent=2))
        bt = {t: (v["correct"], v["n"]) for t, v in m["by_type"].items()}
        summary["configs"].append({"name": name, "config": conf, "accuracy": m["overall"]["accuracy"],
                                   "correct": m["overall"]["correct"], "n": m["overall"]["n"],
                                   "wilson_95": m["overall"]["wilson_95"], "by_type": bt})
        logger.info("%s: %d/%d %s", name, m["overall"]["correct"], m["overall"]["n"], bt)
    (out / ("frozen_summary.json" if args.frozen else "grid_summary.json")).write_text(json.dumps(summary, indent=2))
    logger.info("scoring %.1fs for %d questions", scoring_s, len(qs))


if __name__ == "__main__":
    main()
