"""Shared evaluation report: metrics for one method and paired comparisons between methods.

Used by the baselines and the agents so all methods are scored identically.
Prediction records need: qid, patient_id, question_type, ground_truth, parsed, parse_ok,
correct, n_options, single_scc_option, error.
"""

from __future__ import annotations

from collections import Counter

from loupe.eval.metrics import chance_accuracy, majority_accuracy, summarize


def compare_modes(preds: dict[str, list[dict]]) -> dict:
    """Pairwise answer agreement and exact McNemar test on correctness between modes."""
    from scipy.stats import binomtest

    out = {}
    modes = list(preds)
    for i, a in enumerate(modes):
        for b in modes[i + 1:]:
            pa, pb = {p["qid"]: p for p in preds[a]}, {p["qid"]: p for p in preds[b]}
            qids = sorted(pa)
            agree = sum(pa[q]["parsed"] == pb[q]["parsed"] for q in qids)
            a_only = sum(pa[q]["correct"] and not pb[q]["correct"] for q in qids)
            b_only = sum(pb[q]["correct"] and not pa[q]["correct"] for q in qids)
            p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
            out[f"{a}_vs_{b}"] = {"n": len(qids), "same_answer": agree, f"{a}_right_{b}_wrong": a_only,
                                  f"{b}_right_{a}_wrong": b_only, "mcnemar_exact_p": round(p, 4)}
    return out


def compute_metrics(preds: list[dict], flags: dict, seed: int) -> dict:
    """All metrics for one mode."""
    correct = [p["correct"] for p in preds]
    groups = [p["patient_id"] for p in preds]
    maj_letter, maj_acc = majority_accuracy([p["ground_truth"] for p in preds])
    by_type = {t: summarize([p["correct"] for p in preds if p["question_type"] == t], seed=seed)
               for t in sorted({p["question_type"] for p in preds})}
    ambiguous = set(flags.get("ambiguous", {}))
    clean = [p for p in preds if p["qid"] not in ambiguous]
    q0 = [p for p in preds if p["question_type"] == "HE_histologic_type"]
    return {
        "overall": summarize(correct, groups, seed=seed),
        "chance_accuracy": chance_accuracy([p["n_options"] for p in preds]),
        "majority_letter": maj_letter, "majority_accuracy": maj_acc,
        "by_type": by_type,
        "q0_single_scc_option": summarize([p["correct"] for p in q0 if p["single_scc_option"]], seed=seed),
        "q0_multiple_scc_options": summarize([p["correct"] for p in q0 if not p["single_scc_option"]], seed=seed),
        "excluding_ambiguous": summarize([p["correct"] for p in clean], seed=seed),
        "excluded_qids": sorted(ambiguous & {p["qid"] for p in preds}),
        "predicted_letter_distribution": dict(Counter(p["parsed"] or "UNPARSED" for p in preds).most_common()),
        "ground_truth_distribution": dict(Counter(p["ground_truth"] for p in preds).most_common()),
        "parse_failures": sum(not p["parse_ok"] for p in preds),
        "errors": sum(bool(p["error"]) for p in preds),
    }
