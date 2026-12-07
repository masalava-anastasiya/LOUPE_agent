"""Print the markdown tables of one experiment, read from outputs/ only.

Every table names its source files; rows whose outputs do not exist yet show "not run". Dev/test columns are
recomputed from predictions.jsonl over the split's qids (manifest: outputs/subset/subset_manifest_100.json; test =
the original 30, dev = the other 22). See loupe.eval.exp_report for the definitions (subtype-needed, invasion
present/absent, exact McNemar test).

Usage: python scripts/write_report.py --exp EXP [--analyzer BEST] [--out FILE] [--mock]
--exp: replay | controls | vlm_direct | router | main | record_only | stability | summary | all.
--analyzer: the chosen analyzer (BEST) for the routed-agent rows, router and stability (default: models.analyzer).
--mock: reads cache/mock/outputs and the mock manifest.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from loupe.config import REPO_ROOT, load_config
from loupe.eval import exp_report as er


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=[*er.EXPERIMENTS, "all"])
    ap.add_argument("--analyzer", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="also write the tables to this file")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    best = args.analyzer or cfg.raw["models"].get("analyzer", "medgemma_4b")
    outputs, manifest = REPO_ROOT / "outputs", REPO_ROOT / "outputs/subset/subset_manifest_100.json"
    if args.mock:
        from loupe.mock_env import MOCK_ROOT, build_mock_env

        build_mock_env()
        outputs, manifest = MOCK_ROOT / "outputs", MOCK_ROOT / "manifest_100.json"
    ctx = er.Ctx(outputs, manifest, REPO_ROOT, best)
    exps = list(er.EXPERIMENTS) if args.exp == "all" else [args.exp]
    fns = list(dict.fromkeys(f for e in exps for f in er.EXPERIMENTS[e]))
    text = "\n".join(f(ctx) for f in fns)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
