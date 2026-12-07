"""Shared CONCH-direct implementation and the screen_slide tool (mock CONCH, synthetic slides)."""

import json
from pathlib import Path

import pytest
import yaml

from conftest import HashConch
from loupe.agent.llm import ToolCall
from loupe.agent.tool_schemas import SCREEN_SLIDE
from loupe.agent.toolbox import AgentToolbox
from loupe.baselines import conch_direct as cd
from loupe.config import REPO_ROOT, load_config
from loupe.mock_env import DEV_PIDS, TEST_PIDS, mock_config, mock_questions
from loupe.tools.conch_classifier import MockConch
from loupe.tools.factory import build_localizer

PROMPTS = yaml.safe_load((REPO_ROOT / "configs/conch_prompts.yaml").read_text())
FROZEN = yaml.safe_load((REPO_ROOT / "configs/conch_frozen.yaml").read_text())["conch_direct"]
SNAP = json.loads((Path(__file__).parent / "fixtures/snapshots/conch_direct_mock.json").read_text())


def _script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("conch_direct_script", REPO_ROOT / "scripts/conch_direct.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def loc():
    return build_localizer(mock_config(load_config()))


def _norm(x):
    """Round floats (also inside JSON strings) to 12 significant digits: platforms differ in the last bit."""
    if isinstance(x, float):
        return float(f"{x:.12g}")
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    if isinstance(x, str) and x.startswith("{"):
        try:
            return _norm(json.loads(x))
        except ValueError:
            return x
    return x


def test_script_outputs_unchanged_vs_snapshot(loc) -> None:
    """Snapshot written with the pre-refactor script functions; the script now uses the library."""
    s = _script()
    confs = s.grid(PROMPTS) + [FROZEN]
    for q in mock_questions(TEST_PIDS) + mock_questions(DEV_PIDS):
        raw = s.score_question(q, loc, HashConch(), PROMPTS, [10, 20], 8)
        want = SNAP[q["qid"]]
        names = {m: [Path(p).name for p in r["crops"]] for m, r in raw["by_mag"].items()}
        assert names == {m: r["crops"] for m, r in want["raw"]["by_mag"].items()}
        for c in confs:
            letter, detail = s.predict(q, raw, c, PROMPTS)
            rec = s.record(q, letter, detail, c)
            assert _norm(rec) == _norm(want["preds"][s.conf_name(c) if "magnification" in c else "frozen"])


def test_real_frozen_predictions_reproduced() -> None:
    """The saved CONCH scores of the original 30 still give the saved frozen predictions."""
    scores_f = REPO_ROOT / "outputs/conch/test/crop_scores.json"
    preds_f = REPO_ROOT / "outputs/conch/test/frozen/predictions.jsonl"
    manifest_f = REPO_ROOT / "outputs/subset/subset_manifest.json"
    if not (scores_f.exists() and preds_f.exists() and manifest_f.exists()):
        pytest.skip("saved CONCH-direct outputs not present")
    raw = json.loads(scores_f.read_text())
    saved = {json.loads(x)["qid"]: json.loads(x) for x in preds_f.read_text().splitlines()}
    for q in json.loads(manifest_f.read_text())["questions"]:
        letter, _ = cd.predict(q, raw[q["qid"]], FROZEN, PROMPTS)
        assert letter == saved[q["qid"]]["parsed"]


@pytest.mark.parametrize("qid", [q["qid"] for q in mock_questions(TEST_PIDS)])
def test_screen_matches_frozen_conch_direct(loc, qid: str) -> None:
    q = next(x for x in mock_questions(TEST_PIDS) if x["qid"] == qid)
    raw = cd.score_question(q, loc, HashConch(), PROMPTS, [FROZEN["q0_magnification"], FROZEN["q1_magnification"]],
                            FROZEN["top_k"])
    letter, detail = cd.predict(q, raw, FROZEN, PROMPTS)
    slide = cd.slide_id_of(q)
    if q["question_type"] == "HE_histologic_type":
        res = cd.screen(slide, q["options"], "histologic_type", loc, HashConch(), PROMPTS, FROZEN)
        assert res["top_option"] == letter and res["option_scores"] == detail["scores"]
        best = [c["score"] for c in res["top_crops"]]
        assert best == sorted((c["score"] for c in res["crops"]), reverse=True)[:3]
    else:
        for t, present in detail["decisions"].items():
            res = cd.screen(slide, q["options"], t, loc, HashConch(), PROMPTS, FROZEN)
            assert (res["decision"] == "present") == present
            assert res["p_present"] == [c["probs"]["present"] for c in raw["by_mag"]["20"]["q1"][t]]
            assert [c["score"] for c in res["top_crops"]] == sorted(res["p_present"], reverse=True)[:3]
    assert len(res["top_crops"]) == 3 and len(res["crops"]) == FROZEN["top_k"]


def _toolbox(loc, q: dict, conch=None) -> AgentToolbox:
    return AgentToolbox(None, loc, None, q["patient_id"], cd.slide_id_of(q), conch=conch or HashConch(),
                        extra_tools=[SCREEN_SLIDE], question=q, screen_cfg={"prompts": PROMPTS, "frozen": FROZEN})


def test_screen_slide_tool_registers_image_ids(loc) -> None:
    q = mock_questions(TEST_PIDS)[0]
    tb = _toolbox(loc, q)
    obs, detail = tb.execute(ToolCall("screen_slide", {"finding": "histologic_type"}))
    assert set(obs) == {"finding", "option_scores", "top_option", "top_crops"} and "path" not in json.dumps(obs)
    assert set(obs["option_scores"]) == set(q["options"])
    for c in obs["top_crops"]:
        assert set(c) == {"cell_id", "magnification", "image_id", "score"} and Path(tb.images[c["image_id"]]).exists()
    obs, _ = tb.execute(ToolCall("screen_slide", {"finding": "perineural"}))
    assert obs["decision"] in ("present", "absent") and len(obs["p_present_per_crop"]) == FROZEN["top_k"]
    assert all(c["image_id"] in tb.images for c in obs["top_crops"])


def test_screen_slide_errors(loc) -> None:
    q = mock_questions(TEST_PIDS)[1]
    obs, _ = _toolbox(loc, q).execute(ToolCall("screen_slide", {"finding": "nodal"}))
    assert "must be one of" in obs["error"]
    tb = AgentToolbox(None, loc, None, "001", cd.slide_id_of(q), extra_tools=[SCREEN_SLIDE], question=q)
    assert "not configured" in tb.execute(ToolCall("screen_slide", {"finding": "vascular"}))[0]["error"]
    tb = _toolbox(loc, dict(q, options={}), conch=MockConch())
    assert "needs the question's options" in tb.execute(ToolCall("screen_slide", {"finding": "histologic_type"}))[0][
        "error"]
    old = AgentToolbox(None, loc, None, "001", cd.slide_id_of(q), conch=MockConch())
    assert "unknown tool 'screen_slide'" in old.execute(ToolCall("screen_slide", {"finding": "vascular"}))[0]["error"]
