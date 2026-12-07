"""Select the image-based MTBBench subset and write outputs/subset/subset_manifest.json.

Candidates are the H&E-only questions (Q0 histologic type, Q1 invasion), whose answer is
visible on the primary-tumor H&E WSI. Patients are stratified into slide-size tertiles and
sampled evenly (seeded) so the subset spans small and large slides; both H&E questions of
each chosen patient are included.

Usage: python scripts/select_subset.py [--config ...] [--seed 0] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from pathlib import Path

from loupe.config import load_config, set_seed
from loupe.data.hancock import list_slides, load_records, load_slide_index, local_slide_path
from loupe.data.mtbbench import MTBQuestion, load_questions

logger = logging.getLogger("select_subset")
HE_INDEX_TYPE = {0: "HE_histologic_type", 1: "HE_invasion"}
LABEL_FIELDS = ["primary_tumor_site", "pT_stage", "pN_stage", "grading", "histologic_type",
                "perineural_invasion_Pn", "lymphovascular_invasion_L", "vascular_invasion_V",
                "hpv_association_p16"]


def stratified_patients(sizes: dict[str, int], n: int, seed: int, n_bins: int = 3) -> list[str]:
    """Pick n patients spread across slide-size bins (equal share per bin, seeded)."""
    ordered = sorted(sizes, key=lambda p: (sizes[p], p))
    bins = [ordered[i * len(ordered) // n_bins:(i + 1) * len(ordered) // n_bins] for i in range(n_bins)]
    rng = random.Random(seed)
    per_bin = [n // n_bins + (1 if i < n % n_bins else 0) for i in range(n_bins)]
    chosen: list[str] = []
    for b, k in zip(bins, per_bin, strict=True):
        chosen += rng.sample(b, min(k, len(b)))
    return sorted(chosen)


def manifest_entry(q: MTBQuestion, slide, slides_dir: Path, labels: dict) -> dict:
    """One manifest row: question, ground truth, slide reference, reference labels."""
    return {
        "qid": q.qid, "patient_id": q.patient_id, "question_index": q.index,
        "question_type": HE_INDEX_TYPE[q.index], "stem": q.stem, "options": q.options,
        "answer_letter": q.answer_letter, "answer_text": q.options.get(q.answer_letter),
        "answer_raw": q.answer_raw, "question_raw": q.question_raw,
        "slide": {"kind": slide.kind, "archive": slide.archive, "member": slide.member,
                  "filename": slide.filename, "file_size": slide.file_size,
                  "local_path": str(local_slide_path(slide, slides_dir))},
        "mtbbench_images": [p for p in q.file_paths if "PrimaryTumor_HE" in p],
        "hancock_labels": {k: labels.get(k) for k in LABEL_FIELDS},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="override subset_size")
    ap.add_argument("--out", default="outputs/subset/subset_manifest.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg.seed
    set_seed(seed)
    size = args.limit or cfg.subset_size

    questions = load_questions(cfg.paths["mtbbench_dir"] / cfg.raw["mtbbench"]["questions_file"])
    records = load_records(cfg.paths["hancock_dir"] / "StructuredData")
    index = load_slide_index(cfg.paths["outputs_dir"] / "subset" / "slide_index.csv")
    he = [q for q in questions if q.qtype == "HE" and q.answer_letter in q.options]
    pt_slide = {}
    for pid in sorted({q.patient_id for q in he}):
        slides = list_slides(pid, index, kind="PrimaryTumor_HE")
        if len(slides) == 1:
            pt_slide[pid] = slides[0]
        else:
            logger.warning("patient %s has %d primary-tumor slides; skipped", pid, len(slides))
    q_per_patient = 2
    patients = stratified_patients({p: s.file_size for p, s in pt_slide.items()},
                                   math.ceil(size / q_per_patient), seed)
    chosen = [q for q in he if q.patient_id in patients][:size]
    slides_dir = cfg.paths["hancock_dir"] / "WSI"
    entries = [manifest_entry(q, pt_slide[q.patient_id], slides_dir.relative_to(cfg.paths["data_dir"].parent),
                              records[q.patient_id].pathological) for q in chosen]
    manifest = {"seed": seed, "subset_size": len(entries), "n_patients": len(patients),
                "n_candidates": len(he), "selection": "H&E-only questions (Q0, Q1); patients "
                "stratified into 3 primary-tumor slide-size tertiles, equal draw per tertile",
                "questions": entries}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    logger.info("wrote %d questions from %d patients to %s (slides total %.1f GB)", len(entries),
                len(patients), out, sum(pt_slide[p].file_size for p in patients) / 1e9)


if __name__ == "__main__":
    main()
