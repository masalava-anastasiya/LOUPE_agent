"""HANCOCK and MTBBench loaders on tiny fixtures (no network)."""

from pathlib import Path

from loupe.data.hancock import list_slides, load_records, load_slide_index, local_slide_path, normalize_pid
from loupe.data.mtbbench import load_questions, parse_answer_letter, parse_options

FIX = Path(__file__).parent / "fixtures"


def test_load_records() -> None:
    recs = load_records(FIX / "hancock")
    assert set(recs) == {"001", "002"}
    assert recs["001"].clinical["sex"] == "male"
    assert recs["002"].pathological["pT_stage"] == "pT3"
    assert len(recs["001"].blood) == 2 and recs["002"].blood == []
    assert "patient_id" not in recs["001"].clinical


def test_normalize_pid() -> None:
    assert normalize_pid(7) == "007" and normalize_pid("104") == "104"


def test_list_slides() -> None:
    idx = load_slide_index(FIX / "slide_index.csv")
    assert len(list_slides("2", idx)) == 2
    pt = list_slides("002", idx, kind="PrimaryTumor_HE")
    assert [s.filename for s in pt] == ["PrimaryTumor_HE_002.svs"]
    expected = Path("data/hancock/WSI/PrimaryTumor_HE/PrimaryTumor_HE_002.svs")
    assert local_slide_path(pt[0], "data/hancock/WSI") == expected
    assert list_slides("001", idx) == []


def test_parse_options_and_answer() -> None:
    stem, opts = parse_options("Q text?\nA) one  \nB) two\n")
    assert stem == "Q text?" and opts == {"A": "one", "B": "two"}
    assert parse_answer_letter("C) Squamous") == "C"
    assert parse_answer_letter("**A) Yes**") == "A"
    assert parse_answer_letter("Hemoglobin") is None


def test_load_questions() -> None:
    qs = load_questions(FIX / "mtbbench_questions.json")
    assert [q.qid for q in qs] == ["hancock_001_q00", "hancock_001_q01", "hancock_001_q02"]
    q0, q1, q2 = qs
    assert q0.qtype == "HE" and q0.answer_letter == "B" and q0.options["B"] == "SCC, basaloid"
    assert q0.file_paths == ["data/hancock/cases/001/PrimaryTumor_HE_001.jpg"] and q0.block == 0
    assert q1.answer_letter == "B"
    assert q2.block == 1 and q2.options == {} and q2.answer_letter is None and len(q2.context) == 2
