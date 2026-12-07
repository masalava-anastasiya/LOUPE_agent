"""Accuracy, confidence intervals, reference baselines and answer-letter parsing.

- wilson_ci / clopper_pearson_ci: binomial 95% intervals for accuracy.
- bootstrap_ci: percentile bootstrap; with `groups` it resamples whole groups (patients), which
  respects the correlation between the two questions asked about the same slide.
- chance_accuracy: expected accuracy of uniform random guessing (mean of 1/#options).
- majority_accuracy: accuracy of always answering the most common ground-truth letter.
- parse_letter: extract one option letter from free model output, or None.
- fleiss_kappa: agreement of several runs (raters) over the same questions (subjects).
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact (Clopper-Pearson) binomial interval."""
    from scipy.stats import beta

    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (lo, hi)


def bootstrap_ci(correct: Sequence[bool], groups: Sequence[str] | None = None, n_boot: int = 10000,
                 seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of accuracy; resamples whole groups if `groups` is given."""
    if not correct:
        return (0.0, 1.0)
    rng = random.Random(seed)
    units: list[list[bool]]
    if groups is None:
        units = [[c] for c in correct]
    else:
        by: dict[str, list[bool]] = defaultdict(list)
        for c, g in zip(correct, groups, strict=True):
            by[g].append(c)
        units = list(by.values())
    stats = []
    for _ in range(n_boot):
        sample = [c for _ in units for c in rng.choice(units)]
        stats.append(sum(sample) / len(sample))
    stats.sort()
    return (stats[int(alpha / 2 * n_boot)], stats[int((1 - alpha / 2) * n_boot) - 1])


def chance_accuracy(n_options: Sequence[int]) -> float:
    """Expected accuracy of uniform random guessing over each question's options."""
    return sum(1 / n for n in n_options) / len(n_options) if n_options else 0.0


def majority_accuracy(truth: Sequence[str]) -> tuple[str, float]:
    """(most common ground-truth letter, accuracy of always answering it)."""
    if not truth:
        return ("", 0.0)
    letter, count = Counter(truth).most_common(1)[0]
    return letter, count / len(truth)


def summarize(correct: Sequence[bool], groups: Sequence[str] | None = None, seed: int = 0) -> dict:
    """Accuracy with Wilson, Clopper-Pearson and (patient-cluster) bootstrap 95% CIs."""
    n, k = len(correct), int(sum(correct))
    out = {"n": n, "correct": k, "accuracy": k / n if n else None,
           "wilson_95": wilson_ci(k, n), "clopper_pearson_95": clopper_pearson_ci(k, n),
           "bootstrap_95": bootstrap_ci(correct, None, seed=seed)}
    if groups is not None:
        out["cluster_bootstrap_95"] = bootstrap_ci(correct, groups, seed=seed)
    return out


_PATTERNS = [
    r"^\W*\(?([A-Z])\)?\W*$",                                   # "B", "(B)", "**B**", "B."
    r"^\W*\(?([A-Z])\)[\s\S]*",                                 # "B) Squamous ..."
    r"(?i:answer|option|choice)\s*(?i:is|:)?\s*\**\s*\(?([A-Z])\b",  # "The answer is (B)"
    r"\*\*\s*\(?([A-Z])\)",                                     # "... **(B) Squamous ...**"
]


def parse_letter(raw: str, valid: Sequence[str]) -> str | None:
    """Extract a single option letter from model output; None if absent or not a valid option."""
    text = (raw or "").strip()
    for pat in _PATTERNS:
        m = re.search(pat, text)
        if m and m.group(1).upper() in valid:
            return m.group(1).upper()
    return None


def fleiss_kappa(ratings: Sequence[Sequence[str]]) -> float | None:
    """Fleiss' kappa; ratings[i] = the category each run gave subject i (same number of runs per subject).

    Returns None if undefined (fewer than 2 runs or subjects, or every rating in one category).
    """
    if len(ratings) < 2 or len(ratings[0]) < 2:
        return None
    n = len(ratings[0])
    if any(len(r) != n for r in ratings):
        raise ValueError("every subject needs the same number of ratings")
    cats = sorted({c for r in ratings for c in r})
    counts = [[r.count(c) for c in cats] for r in ratings]
    big_n = len(ratings)
    p_j = [sum(row[j] for row in counts) / (big_n * n) for j in range(len(cats))]
    p_i = [(sum(x * x for x in row) - n) / (n * (n - 1)) for row in counts]
    p_bar, p_e = sum(p_i) / big_n, sum(p * p for p in p_j)
    return None if p_e == 1 else (p_bar - p_e) / (1 - p_e)
