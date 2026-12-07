"""Run-to-run stability (scripts/stability.py) over several prediction files of the same questions.

Letters of option-shifted runs (records with `option_shift`) are mapped back to the original letters first
(eval.option_shift.unshift_letter), so runs with different shifts are compared by option text. Unanswered questions
count as the category "NONE". Only questions present in every run are compared.
"""

from __future__ import annotations

import statistics
from collections import Counter

from loupe.eval.metrics import bootstrap_ci, fleiss_kappa
from loupe.eval.option_shift import unshift_letter

NONE = "NONE"


def _letters(n: int) -> list[str]:
    return [chr(ord("A") + i) for i in range(n)]


def original(rec: dict, key: str) -> str | None:
    """rec[key] ('parsed' or 'ground_truth') in the original (unshifted) letter space."""
    return unshift_letter(rec.get(key), rec.get("option_shift", 0) or 0, _letters(rec["n_options"]))


def majority(answers: list[str]) -> str:
    """Most frequent answer (NONE only if nothing else); ties -> earliest letter."""
    votes = Counter(a for a in answers if a != NONE)
    if not votes:
        return NONE
    best = max(votes.values())
    return sorted(a for a, v in votes.items() if v == best)[0]


def stability(runs: dict[str, list[dict]], seed: int = 0) -> dict:
    """Accuracy mean +- SD, all-runs agreement, Fleiss' kappa, majority-vote accuracy with a patient-cluster CI."""
    by_run = {name: {r["qid"]: r for r in recs} for name, recs in runs.items()}
    qids = sorted(set.intersection(*(set(d) for d in by_run.values()))) if by_run else []
    acc = {name: sum(d[q]["correct"] for q in qids) / len(qids) for name, d in by_run.items()} if qids else {}
    answers = {q: [original(d[q], "parsed") or NONE for d in by_run.values()] for q in qids}
    first = next(iter(by_run.values()), {})
    truth = {q: original(first[q], "ground_truth") for q in qids}
    maj = {q: majority(answers[q]) for q in qids}
    correct = [maj[q] == truth[q] for q in qids]
    groups = [first[q]["patient_id"] for q in qids]
    vals = list(acc.values())
    return {"runs": list(by_run), "n_runs": len(by_run), "n_questions": len(qids),
            "accuracy_by_run": acc, "accuracy_mean": statistics.mean(vals) if vals else None,
            "accuracy_sd": statistics.stdev(vals) if len(vals) > 1 else None,
            "same_answer_all_runs": sum(len(set(a)) == 1 for a in answers.values()) / len(qids) if qids else None,
            "fleiss_kappa": fleiss_kappa(list(answers.values())),
            "majority_vote_accuracy": sum(correct) / len(qids) if qids else None,
            "majority_vote_cluster_bootstrap_95": bootstrap_ci(correct, groups, seed=seed) if qids else None,
            "majority_vote_tie_break": "earliest letter"}
