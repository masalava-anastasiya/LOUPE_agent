"""Heuristic answer classifier and label suggestion on real MedGemma answer styles."""

import pytest

from loupe.eval.error_analysis import affirms, suggest_label


@pytest.mark.parametrize("answer,expected", [
    ("Yes, vascular invasion and lymphovascular invasion are visible in this field.", True),
    ("Based on the high-power view, vascular invasion is present.", True),
    ("Based on the provided image, there is evidence of vascular invasion. Lymphovascular invasion is not clearly "
     "visible in this field.", True),  # claim is in the first sentence
    ("Based on the provided image, there is no obvious nerve or perineural invasion visible.", False),
    ("Based on the provided image, there is no obvious vascular invasion or lymphovascular invasion visible.", False),
    ("Based on the provided image, it is difficult to definitively determine the presence of perineural invasion.",
     False),
    ("No, perineural invasion is absent.", False),
    ("The high-power view shows a highly cellular tumor. There is no evidence of keratinization.", False),
])
def test_affirms(answer: str, expected: bool) -> None:
    assert affirms(answer) is expected


def test_suggest_label() -> None:
    f = {"qid": "q", "question_type": "HE_invasion", "truth_invasion_present": False, "affirm": 5, "deny": 1,
         "tool_errors": 0, "llm_errors": 0, "ground_truth": "B"}
    assert suggest_label(f, {})[0] == "analyzer"
    assert suggest_label({**f, "affirm": 1, "deny": 5}, {})[0] == "planner"
    assert suggest_label({**f, "affirm": 1, "deny": 5}, {"ambiguous": {"q": "x"}})[0] == "data"
    assert suggest_label({**f, "tool_errors": 2}, {})[0] == "tool"
