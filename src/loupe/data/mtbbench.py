"""MTBBench HANCOCK-track question loader.

Raw format (questions_hancock_bench.json): {patient_id: [item, ...]}, where each item is
one of {"context": str}, {"file_paths": [str]}, {"question": str, "answer": str}.
Every patient has 15 questions in a fixed order (verified on the dataset):
Q0-1 H&E, Q2-5 IHC, Q6-8 H&E+IHC, Q9-12 hematology, Q13-14 outcome.
Options are embedded in the question text as lines "A) ...".
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

QTYPE_BY_INDEX = {0: "HE", 1: "HE", 2: "IHC", 3: "IHC", 4: "IHC", 5: "IHC", 6: "HE+IHC",
                  7: "HE+IHC", 8: "HE+IHC", 9: "hematology", 10: "hematology",
                  11: "hematology", 12: "hematology", 13: "outcome", 14: "outcome"}
_OPTION = re.compile(r"^\s*\(?([A-H])\)\s*(.+?)\s*$")
_ANSWER = re.compile(r"^\s*\**\s*\(?([A-H])\)")


@dataclass
class MTBQuestion:
    """One MTBBench question, with its options and ground-truth letter parsed out."""

    qid: str
    patient_id: str
    index: int
    block: int
    qtype: str
    stem: str
    options: dict[str, str]
    answer_letter: str | None
    answer_raw: str
    question_raw: str
    context: list[str] = field(default_factory=list)
    file_paths: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-serialisable dict."""
        return asdict(self)


def parse_options(question: str) -> tuple[str, dict[str, str]]:
    """Split raw question text into (stem, {letter: option text})."""
    lines = [ln for ln in question.split("\n") if ln.strip()]
    options: dict[str, str] = {}
    stem_lines: list[str] = []
    for ln in lines:
        m = _OPTION.match(ln)
        if m and m.group(1) not in options:
            options[m.group(1)] = m.group(2)
        elif not options:
            stem_lines.append(ln.strip())
    return " ".join(stem_lines), options


def parse_answer_letter(answer: str) -> str | None:
    """Extract the option letter from an answer such as 'C) Squamous ...' (None if absent)."""
    m = _ANSWER.match(answer)
    return m.group(1) if m else None


def load_questions(path: str | Path) -> list[MTBQuestion]:
    """Load all questions, attaching the contexts and file paths seen so far for that patient."""
    raw = json.loads(Path(path).read_text())
    out: list[MTBQuestion] = []
    for pid, items in raw.items():
        contexts: list[str] = []
        files: list[str] = []
        qi = 0
        for item in items:
            if "context" in item:
                contexts.append(item["context"])
            elif "file_paths" in item:
                files = list(item["file_paths"])
            elif "question" in item:
                stem, options = parse_options(item["question"])
                out.append(MTBQuestion(
                    qid=f"hancock_{pid}_q{qi:02d}", patient_id=pid, index=qi,
                    block=len(contexts) - 1, qtype=QTYPE_BY_INDEX.get(qi, "unknown"), stem=stem,
                    options=options, answer_letter=parse_answer_letter(item["answer"]),
                    answer_raw=item["answer"], question_raw=item["question"],
                    context=list(contexts), file_paths=files))
                qi += 1
    return out
