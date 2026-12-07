"""Stability across runs (planner seeds at temperature 1.0, option shifts, analyzers) of the same questions.

Each --runs entry is a run directory containing predictions.jsonl (or the file itself). Letters of option-shifted runs
are mapped back to the original option letters. Reports, over the questions present in every run: accuracy mean +- SD,
the share of questions answered identically in every run, Fleiss' kappa, majority-vote accuracy (ties -> earliest
letter) and its patient-clustered bootstrap 95% CI (eval.metrics.bootstrap_ci). See loupe.eval.stability.

Writes outputs/stability/<name>.json.

Usage: python scripts/stability.py --name agent_routed_seeds --runs outputs/agent/agent_routed_t1_s1 \
           outputs/agent/agent_routed_t1_s2 outputs/agent/agent_routed_t1_s3 [--limit N] [--mock]
--mock: builds 4 synthetic prediction runs (3 seeds + 1 option shift) of the mock questions under cache/mock/.
(--resume is accepted for CLI consistency; this script only reads finished prediction files.)
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

from loupe.config import REPO_ROOT, load_config
from loupe.eval.option_shift import shift_options
from loupe.eval.stability import stability

logger = logging.getLogger("stability")


def read_run(path: str | Path) -> list[dict]:
    p = Path(path)
    p = p / "predictions.jsonl" if p.is_dir() else p
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def mock_runs(root: Path) -> list[str]:
    """Synthetic prediction runs of the mock questions (seeded random answers; one run with option shift 1)."""
    from loupe.mock_env import DEV_PIDS, TEST_PIDS, mock_questions

    qs = mock_questions(TEST_PIDS) + mock_questions(DEV_PIDS)
    dirs = []
    for name, shift, seed in [("s1", 0, 1), ("s2", 0, 2), ("s3", 0, 3), ("shift1", 1, 1)]:
        rng = random.Random(seed)
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        recs = []
        for q in qs:
            q = shift_options(q, shift) if shift else q
            ans = q["answer_letter"] if rng.random() < 0.6 else rng.choice(list(q["options"]))
            recs.append({"qid": q["qid"], "patient_id": q["patient_id"], "parsed": ans,
                         "ground_truth": q["answer_letter"], "correct": ans == q["answer_letter"],
                         "n_options": len(q["options"]), **({"option_shift": shift} if shift else {})})
        (d / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        dirs.append(str(d))
    return dirs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None, help="bootstrap seed (default: config seed)")
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--name", default="stability")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N questions of each run")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default=None, help="default outputs/stability/<name>.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    out = Path(args.out) if args.out else REPO_ROOT / "outputs/stability" / f"{args.name}.json"
    if args.mock:
        from loupe.mock_env import MOCK_ROOT

        args.runs = args.runs or mock_runs(MOCK_ROOT / "outputs/stability_inputs")
        out = Path(args.out) if args.out else MOCK_ROOT / "outputs/stability" / f"{args.name}.json"
    if not args.runs or len(args.runs) < 2:
        raise SystemExit("give at least two --runs (or --mock)")
    runs = {str(r): read_run(r)[: args.limit] for r in args.runs}
    res = stability(runs, seed=args.seed if args.seed is not None else cfg.seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    logger.info("%d runs x %d questions: acc %.3f +- %s, same answer %.2f, kappa %s, majority %.3f %s -> %s",
                res["n_runs"], res["n_questions"], res["accuracy_mean"], res["accuracy_sd"],
                res["same_answer_all_runs"], res["fleiss_kappa"], res["majority_vote_accuracy"],
                res["majority_vote_cluster_bootstrap_95"], out)


if __name__ == "__main__":
    main()
