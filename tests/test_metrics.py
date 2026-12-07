"""Metric functions against hand-computed values; letter parsing on real-style outputs."""

import pytest

from loupe.eval.metrics import (
    bootstrap_ci,
    chance_accuracy,
    clopper_pearson_ci,
    majority_accuracy,
    parse_letter,
    summarize,
    wilson_ci,
)


def test_wilson_hand_computed() -> None:
    # p=0.5, n=30: centre 0.5, half = 1.96*sqrt(0.25/30 + 1.96^2/3600) / (1 + 1.96^2/30) = 0.16846
    lo, hi = wilson_ci(15, 30)
    assert lo == pytest.approx(0.3315, abs=1e-3) and hi == pytest.approx(0.6685, abs=1e-3)
    assert wilson_ci(0, 10)[0] == 0.0 and wilson_ci(10, 10)[1] == pytest.approx(1.0)


def test_clopper_pearson_hand_computed() -> None:
    # k=0: upper = 1 - (alpha/2)^(1/n) = 1 - 0.025^(0.1) = 0.30850
    lo, hi = clopper_pearson_ci(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.30850, abs=1e-4)
    lo, hi = clopper_pearson_ci(10, 10)
    assert hi == 1.0 and lo == pytest.approx(0.69150, abs=1e-4)


def test_bootstrap_degenerate_and_cluster() -> None:
    assert bootstrap_ci([True] * 8) == (1.0, 1.0)
    # two patients, both questions right for one and wrong for the other: cluster CI spans 0..1
    lo, hi = bootstrap_ci([True, True, False, False], groups=["a", "a", "b", "b"], n_boot=2000)
    assert lo == 0.0 and hi == 1.0


def test_reference_baselines() -> None:
    assert chance_accuracy([2, 6]) == pytest.approx((1 / 2 + 1 / 6) / 2)
    assert majority_accuracy(list("BBBAC")) == ("B", 0.6)


def test_summarize_fields() -> None:
    s = summarize([True, False, True, True], groups=["a", "a", "b", "c"])
    assert s["n"] == 4 and s["correct"] == 3 and s["accuracy"] == 0.75
    assert {"wilson_95", "clopper_pearson_95", "bootstrap_95", "cluster_bootstrap_95"} <= set(s)


@pytest.mark.parametrize("raw,expected", [
    ("B", "B"), ("(C)", "C"), ("**A**", "A"), ("D.", "D"),
    ("B) Squamous cell carcinoma, keratinizing", "B"),
    ("Based on the image, the main cancer type is **(B) Squamous cell carcinoma, keratinizing**.", "B"),
    ("The answer is C", "C"), ("Answer: (A)", "A"),
    ("the answer is a squamous cell carcinoma", None),  # article 'a' must not parse as option A
    ("I cannot determine this from the image.", None),
    ("G", None),  # not a valid option
    ("", None),
])
def test_parse_letter(raw: str, expected: str | None) -> None:
    assert parse_letter(raw, list("ABCDEF")) == expected
