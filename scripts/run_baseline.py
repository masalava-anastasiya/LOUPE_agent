"""Thumbnail-only MedGemma baseline on the subset (+ optional image/no-image variants).

For each mode writes outputs/baseline_<mode>/predictions.jsonl and metrics.json:
accuracy with Wilson / Clopper-Pearson / bootstrap / patient-cluster bootstrap 95% CIs,
chance and majority references, per-type accuracy, predicted-letter distribution, parse
failures, a sensitivity analysis without ambiguous questions, and run time / peak GPU memory.

Usage: python scripts/run_baseline.py [--modes thumbnail mtbbench_image text_only]
       [--limit N] [--max-new-tokens 32] [--mock] [--no-cache] [--analyzer NAME]

--analyzer picks an entry of configs/analyzers.yaml (default medgemma_4b); a non-default analyzer writes to
outputs/baseline_<mode>_<analyzer>/. --max-new-tokens is the ANSWER budget; thinking models get their
think_budget on top. --option-shift K cyclically shifts option texts over the letters (loupe.eval.option_shift);
outputs go to dirs suffixed _shift{K}. --mock uses MockAnalyzer on the synthetic mock dataset (loupe.mock_env)
and writes to cache/mock/outputs/ (it no longer touches real outputs).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import yaml

from loupe.baselines.thumbnail_only import PROMPT_TEMPLATE, predict
from loupe.config import REPO_ROOT, load_config, set_seed
from loupe.eval.option_shift import shift_options
from loupe.eval.report import compare_modes, compute_metrics
from loupe.runs import run_dir_name
from loupe.tools.factory import build_analyzer, build_localizer

logger = logging.getLogger("run_baseline")


def image_resolver(mode: str, cfg):
    """Return q -> image path for the mode (None for text_only)."""
    if mode == "thumbnail":
        loc = build_localizer(cfg)

        def thumb(q: dict) -> str:
            out = loc.open_slide(Path(q["slide"]["filename"]).stem)
            if "error" in out:
                raise RuntimeError(out["error"])
            return out["thumbnail_path"]
        return thumb
    if mode == "mtbbench_image":
        cases = cfg.paths["mtbbench_dir"] / "data" / "hancock" / "cases"
        return lambda q: str(cases / q["patient_id"] / f"PrimaryTumor_HE_{q['patient_id']}.jpg")
    if mode == "blank_image":
        blank = Path(cfg.paths["outputs_dir"]) / "baseline_blank_image" / "blank_white_1024.png"
        blank.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        Image.new("RGB", (1024, 1024), (255, 255, 255)).save(blank)
        return lambda q: str(blank)
    return lambda q: None


def run_mode(mode: str, questions: list[dict], cfg, args, flags: dict, seed: int) -> tuple[dict, list[dict]]:
    """Predict all questions for one mode; write predictions + metrics; return (metrics, predictions)."""
    analyzer = build_analyzer(cfg, mock=args.mock, use_cache=not args.no_cache, name=args.analyzer, seed=seed)
    if hasattr(analyzer, "max_new_tokens"):
        analyzer.max_new_tokens = args.max_new_tokens
    image_for = image_resolver(mode, cfg)
    peak = _peak_reader()
    t0 = time.time()
    preds = []
    for q in questions:
        preds.append(predict(q, mode, image_for, analyzer))
        if q.get("option_shift"):
            preds[-1]["option_shift"] = q["option_shift"]
        logger.info("%s %s -> %s (gt %s) %r", mode, q["qid"], preds[-1]["parsed"], q["answer_letter"],
                    preds[-1]["raw_output"][:60])
    wall = time.time() - t0
    out_dir = Path(args.out_root) / run_dir_name(f"baseline_{mode}", analyzer=args.analyzer,
                                                       option_shift=args.option_shift)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "predictions.jsonl").open("w") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")
    metrics = compute_metrics(preds, flags, seed)
    metrics.update({"mode": mode, "model": getattr(analyzer, "model_id", None),
                    "max_new_tokens": args.max_new_tokens, "prompt_template": PROMPT_TEMPLATE,
                    "wall_time_s": round(wall, 1), "peak_gpu_mem_gb": peak(),
                    "cached_predictions": sum(bool(p["cached"]) for p in preds)})
    if out_dir.name != f"baseline_{mode}":  # new settings only: old metrics.json keep their exact keys
        metrics["run_settings"] = {"analyzer": args.analyzer, "params": getattr(analyzer, "params", None)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    o = metrics["overall"]
    logger.info("%s: acc %.3f (%d/%d) Wilson %s | chance %.3f | majority %s %.3f | parse fail %d | %.1fs",
                mode, o["accuracy"], o["correct"], o["n"], tuple(round(x, 3) for x in o["wilson_95"]),
                metrics["chance_accuracy"], metrics["majority_letter"], metrics["majority_accuracy"],
                metrics["parse_failures"], wall)
    return metrics, preds


def _peak_reader():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            return lambda: round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except ImportError:
        pass
    return lambda: None


def comparison_name(args) -> str:
    """baseline_comparison.json for the default run; a non-default analyzer or option shift gets its own file
    (otherwise each analyzer's controls overwrote the previous one's)."""
    suffix = f"_{args.analyzer}" if args.analyzer else ""
    suffix += f"_shift{args.option_shift}" if args.option_shift else ""
    return f"baseline_comparison{suffix}.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--modes", nargs="+", default=["thumbnail"],
                    choices=["thumbnail", "mtbbench_image", "text_only", "blank_image"])
    ap.add_argument("--max-new-tokens", type=int, default=32, help="answer budget (thinking tokens come on top)")
    ap.add_argument("--analyzer", default=None, help="name in configs/analyzers.yaml")
    ap.add_argument("--option-shift", type=int, default=0, help="shift option texts by K letters")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--manifest", default=None, help="default outputs/subset/subset_manifest.json")
    ap.add_argument("--flags", default="configs/question_flags.yaml")
    ap.add_argument("--out-root", default=None, help="default outputs (--mock: cache/mock/outputs)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    if args.mock:
        from loupe.mock_env import MOCK_ROOT, mock_config

        cfg = mock_config(cfg)
        args.manifest = args.manifest or str(MOCK_ROOT / "manifest.json")
        args.out_root = args.out_root or str(MOCK_ROOT / "outputs")
    args.manifest = args.manifest or "outputs/subset/subset_manifest.json"
    args.out_root = args.out_root or "outputs"
    args.analyzer = args.analyzer or cfg.raw["models"].get("analyzer", "medgemma_4b")
    seed = args.seed if args.seed is not None else cfg.seed
    set_seed(seed)
    questions = json.loads((REPO_ROOT / args.manifest).read_text())["questions"][: args.limit]
    if args.option_shift:
        questions = [shift_options(q, args.option_shift) for q in questions]
    flags = yaml.safe_load((REPO_ROOT / args.flags).read_text())
    all_preds = {}
    for mode in args.modes:
        _, all_preds[mode] = run_mode(mode, questions, cfg, args, flags, seed)
    if len(all_preds) > 1:
        comp = compare_modes(all_preds)
        (Path(args.out_root) / comparison_name(args)).write_text(json.dumps(comp, indent=2))
        logger.info("mode comparison: %s", comp)


if __name__ == "__main__":
    main()
