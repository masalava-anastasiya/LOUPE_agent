"""write_report / loupe.eval.exp_report: strata, McNemar, and (if saved outputs exist) the baseline numbers."""

import subprocess
import sys

import pytest

from loupe.config import REPO_ROOT
from loupe.eval import exp_report as er

MANIFEST = REPO_ROOT / "outputs/subset/subset_manifest_100.json"


@pytest.fixture(scope="module")
def ctx():
    if not MANIFEST.exists():
        pytest.skip("saved outputs not present (run the pipeline first)")
    return er.Ctx(REPO_ROOT / "outputs", MANIFEST, REPO_ROOT, "medgemma_4b")


def test_split_sizes(ctx) -> None:
    assert len(ctx.split["test"]) == 30 and len(ctx.split["dev"]) == 22
    assert not ctx.split["test"] & ctx.split["dev"]


def test_mcnemar() -> None:
    a = {"q1": True, "q2": True, "q3": False, "q4": True}
    b = {"q1": False, "q2": False, "q3": True, "q4": True, "q5": False}
    x, y, p = er.mcnemar(a, b)
    assert (x, y) == (2, 1) and p == pytest.approx(1.0)
    assert er.mcnemar({"q": True}, {"q": True}) == (0, 0, None)


def test_before_numbers_reproduced(ctx) -> None:
    """The baseline table: thumbnail / agent / agent+CONCH 56.7%, CONCH-direct 73.3% (test)."""
    for path, k in [("baseline_thumbnail", 17), ("agent/agent", 17), ("conch_agent/test/agent_conch", 17),
                    ("conch/test/frozen", 22)]:
        preds = er.read_preds(REPO_ROOT / "outputs" / path)
        s = ctx.strata(preds, "test")
        assert s["all"] == [k, 30], path
        assert s["q0"][1] == 15 and s["subtype"][1] == 9 and s["inv_present"][1] + s["inv_absent"][1] == 15
    table = er.main_table(ctx)
    assert "| CONCH-direct (frozen) | 30 | 73.3% [55.6, 85.8] |" in table
    assert "| Old agent | 30 | 56.7%" in table and "Routed, no Gemini (medgemma_4b) | not run" in table


@pytest.mark.parametrize("exp", ["all", "main"])
def test_script_mock(exp, tmp_path) -> None:
    out = tmp_path / "t.md"
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/write_report.py"), "--exp", exp, "--mock",
                        "--out", str(out)], capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "## Main results (test)" in out.read_text()


def test_choose_best_rule(tmp_path) -> None:
    import json

    def put(a, correct, gap, wall):
        d = tmp_path / "vlm_direct" / "dev" / a
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps({"overall": {"correct": correct, "n": 22}, "wall_time_s": wall}))
        r = tmp_path / "replay" / a / "neutral_dev"
        r.mkdir(parents=True)
        (r / "summary.json").write_text(json.dumps({"invasion_yes": {"differences": {"crop": {"difference": gap}}}}))

    put("medgemma_4b", 12, 0.1, 100)
    put("qwen3vl_8b", 14, 0.0, 300)
    put("lingshu_7b", 14, 0.2, 500)   # ties on accuracy with qwen, larger gap -> chosen
    manifest = tmp_path / "manifest.json"  # 30 test + 22 dev qids; only the split matters here
    manifest.write_text(json.dumps({"n_original": 30, "questions": [{"qid": f"q{i}"} for i in range(52)]}))
    ctx = er.Ctx(tmp_path, manifest, REPO_ROOT, "medgemma_4b")
    best, table = er.choose_best(ctx)
    assert best == "lingshu_7b" and "octomed_8b | not run" in table
    put("octomed_8b", 14, 0.2, 400)   # full tie on accuracy and gap -> faster wins
    assert er.choose_best(ctx)[0] == "octomed_8b"
