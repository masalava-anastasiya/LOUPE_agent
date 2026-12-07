"""Analyzer interface: MockAnalyzer, cache behaviour (no GPU), optional real-model test."""

import json
from pathlib import Path

import pytest
from PIL import Image

from loupe.tools.calllog import CallLog
from loupe.tools.image_analyzer import MedGemmaAnalyzer, MockAnalyzer, cache_key


@pytest.fixture
def img(tmp_path: Path) -> Path:
    p = tmp_path / "x.png"
    Image.new("RGB", (32, 32), (200, 100, 150)).save(p)
    return p


def test_mock_interface_and_log(img: Path, tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"
    out = MockAnalyzer("Squamous cell carcinoma", call_log=CallLog(log)).analyze(str(img), "What is this?")
    assert out["answer"] == "Squamous cell carcinoma" and out["model"] == "mock"
    assert {"answer", "model", "latency_s"} <= set(out)
    entry = json.loads(log.read_text().splitlines()[0])
    assert entry["tool"] == "analyze" and entry["inputs"]["question"] == "What is this?"
    assert "error" in MockAnalyzer().analyze(str(tmp_path / "missing.png"), "q")


def test_cache_key_sensitivity() -> None:
    k = cache_key(b"img", "q", {"max_new_tokens": 10})
    assert k == cache_key(b"img", "q", {"max_new_tokens": 10})
    assert k != cache_key(b"img", "q2", {"max_new_tokens": 10})
    assert k != cache_key(b"img2", "q", {"max_new_tokens": 10})
    assert k != cache_key(b"img", "q", {"max_new_tokens": 11})


def test_cache_hit_needs_no_model(img: Path, tmp_path: Path) -> None:
    a = MedGemmaAnalyzer(device="cpu", cache_dir=tmp_path / "cache")
    key = cache_key(img.read_bytes(), "q", a.params)
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / f"{key}.json").write_text(json.dumps({"answer": "cached!", "model": a.model_id}))
    out = a.analyze(str(img), "q")
    assert out["answer"] == "cached!" and out["cached"] is True


def test_missing_image_returns_error(tmp_path: Path) -> None:
    out = MedGemmaAnalyzer(device="cpu", cache_dir=None).analyze(str(tmp_path / "none.png"), "q")
    assert "error" in out


@pytest.mark.gpu
def test_real_medgemma(img: Path, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    out = MedGemmaAnalyzer(cache_dir=tmp_path / "c", max_new_tokens=16).analyze(str(img), "What colour is this image?")
    assert out.get("answer") and out["new_tokens"] > 0
