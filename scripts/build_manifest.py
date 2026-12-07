"""Count eligible questions, build subset_manifest_100.json, estimate download cost.

Eligible = MTBBench HANCOCK-track questions answerable under the SAME protocol as Tasks 04-05:
H&E-only questions (Q0 histologic type, Q1 invasion) whose patient has exactly one primary-tumor H&E
WSI and whose answer letter parses to one of the options. Questions needing TMA/IHC images, blood
values or outcomes do not fit the protocol and are excluded (counts reported).
The manifest keeps the original 30 entries first, in the original order; new questions follow,
sampled with a fixed seed, stratified by question type (round-robin over types after a seeded
shuffle within each type), up to --target total.

Usage: python scripts/build_manifest.py [--target 100] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import shutil
from collections import Counter

from loupe.config import REPO_ROOT, load_config, set_seed
from loupe.data.hancock import list_slides, load_records, load_slide_index, local_slide_path
from loupe.data.mtbbench import load_questions

logger = logging.getLogger("build_manifest_100")
HE_TYPE = {0: "HE_histologic_type", 1: "HE_invasion"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="alias for --target")
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--out", default="outputs/subset/subset_manifest_100.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg.seed
    set_seed(seed)
    target = args.limit or args.target
    sub = cfg.paths["outputs_dir"] / "subset"
    original = json.loads((sub / "subset_manifest.json").read_text())
    orig_q = original["questions"]
    questions = load_questions(cfg.paths["mtbbench_dir"] / cfg.raw["mtbbench"]["questions_file"])
    index = load_slide_index(sub / "slide_index.csv")
    records = load_records(cfg.paths["hancock_dir"] / "StructuredData")

    all_types = Counter(q.qtype for q in questions)
    eligible = []
    for q in questions:
        slides = list_slides(q.patient_id, index, kind="PrimaryTumor_HE")
        if q.qtype == "HE" and q.answer_letter in q.options and len(slides) == 1:
            eligible.append((q, slides[0]))
    used = {q["qid"] for q in orig_q}
    new_pool = [(q, s) for q, s in eligible if q.qid not in used]
    rng = random.Random(seed)
    by_type: dict[str, list] = {}
    for q, s in sorted(new_pool, key=lambda x: x[0].qid):
        by_type.setdefault(HE_TYPE[q.index], []).append((q, s))
    for v in by_type.values():
        rng.shuffle(v)
    picked = []
    while len(orig_q) + len(picked) < target and any(by_type.values()):
        for t in sorted(by_type):
            if by_type[t] and len(orig_q) + len(picked) < target:
                picked.append(by_type[t].pop(0))

    slides_dir = (cfg.paths["hancock_dir"] / "WSI").relative_to(REPO_ROOT)
    new_entries = []
    for q, s in picked:
        labels = records[q.patient_id].pathological
        new_entries.append({
            "qid": q.qid, "patient_id": q.patient_id, "question_index": q.index, "question_type": HE_TYPE[q.index],
            "stem": q.stem, "options": q.options, "answer_letter": q.answer_letter,
            "answer_text": q.options.get(q.answer_letter), "answer_raw": q.answer_raw, "question_raw": q.question_raw,
            "slide": {"kind": s.kind, "archive": s.archive, "member": s.member, "filename": s.filename,
                      "file_size": s.file_size, "local_path": str(local_slide_path(s, slides_dir))},
            "mtbbench_images": [p for p in q.file_paths if "PrimaryTumor_HE" in p],
            "hancock_labels": {k: labels.get(k) for k in orig_q[0]["hancock_labels"]},
        })
    manifest = {"seed": seed, "target": target, "n_original": len(orig_q), "n_new": len(new_entries),
                "subset_size": len(orig_q) + len(new_entries),
                "eligible_total": len(eligible),
                "eligible_by_type": dict(Counter(HE_TYPE[q.index] for q, _ in eligible)),
                "all_question_types": dict(all_types),
                "selection": "first n_original = the original 30-question subset (unchanged order); "
                             "then new H&E-only questions, "
                             "seeded shuffle within question type, round-robin over types",
                "questions": orig_q + new_entries}
    out = REPO_ROOT / args.out
    out.write_text(json.dumps(manifest, indent=2))

    new_slides = {e["slide"]["filename"]: e["slide"]["file_size"] for e in new_entries}
    old_slides = {e["slide"]["filename"] for e in orig_q}
    to_download = {k: v for k, v in new_slides.items() if k not in old_slides}
    free_gb = shutil.disk_usage(REPO_ROOT).free / 1e9
    logger.info("question types in MTBBench HANCOCK track: %s", dict(all_types))
    logger.info("eligible (same protocol): %d by type %s; original %d, new %d -> total %d (target %d)",
                len(eligible), manifest["eligible_by_type"], len(orig_q), len(new_entries),
                manifest["subset_size"], target)
    logger.info("new questions by type %s; new patients %d; slides to download %d (%.1f GB); free here %.0f GB",
                dict(Counter(e["question_type"] for e in new_entries)),
                len({e["patient_id"] for e in new_entries}), len(to_download), sum(to_download.values()) / 1e9,
                free_gb)
    logger.info("new GT letters %s", dict(Counter(e["answer_letter"] for e in new_entries)))


if __name__ == "__main__":
    main()
