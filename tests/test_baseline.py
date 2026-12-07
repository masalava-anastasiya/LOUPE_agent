"""Thumbnail-only baseline plumbing with the mock analyzer (no GPU)."""

from pathlib import Path

from PIL import Image

from loupe.baselines.thumbnail_only import build_prompt, predict, single_scc_option
from loupe.tools.image_analyzer import MockAnalyzer

Q = {"qid": "hancock_001_q00", "patient_id": "001", "question_type": "HE_histologic_type",
     "stem": "What is the histologic type?", "answer_letter": "B",
     "options": {"A": "Adenocarcinoma", "B": "Squamous cell carcinoma, basaloid", "C": "Lymphoma"}}


def test_prompt_contains_all_options() -> None:
    p = build_prompt(Q, "thumbnail")
    assert "Question: What is the histologic type?" in p
    assert "A) Adenocarcinoma\nB) Squamous cell carcinoma, basaloid\nC) Lymphoma" in p
    assert p.endswith("Respond with only the letter of the single best option.")


def test_predict_records(tmp_path: Path) -> None:
    img = tmp_path / "t.png"
    Image.new("RGB", (8, 8)).save(img)
    rec = predict(Q, "thumbnail", lambda q: str(img), MockAnalyzer("**(B)** basaloid"))
    assert rec["parsed"] == "B" and rec["parse_ok"] and rec["correct"] and rec["single_scc_option"]
    rec = predict(Q, "text_only", lambda q: str(img), MockAnalyzer("no idea"))
    assert rec["image_path"] is None and not rec["parse_ok"] and not rec["correct"]
    assert len(rec["prompt_hash"]) == 16


def test_single_scc_option() -> None:
    q = dict(Q, options={"A": "SCC, keratinizing", "B": "Squamous cell carcinoma, basaloid"})
    assert single_scc_option(Q) and not single_scc_option(q)
