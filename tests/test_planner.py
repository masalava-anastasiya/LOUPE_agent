"""Planner loop with a scripted LLM and fake tools (no network, no GPU)."""

import json
from pathlib import Path

import pytest
from PIL import Image

from loupe.agent.llm import LLMTurn, ScriptedLLM, ToolCall
from loupe.agent.planner import FORCE, Limits, run_question, system_prompt
from loupe.agent.tool_schemas import declarations, tool_names
from loupe.agent.toolbox import AgentToolbox
from loupe.agent.trace import write_trace
from loupe.tools.image_analyzer import MockAnalyzer

Q = {"qid": "hancock_001_q00", "patient_id": "001", "stem": "What is the histologic type?",
     "options": {"A": "Adenocarcinoma", "B": "SCC, basaloid", "C": "SCC, keratinizing"}}
SLIDE = "PrimaryTumor_HE_001"


class FakeRR:
    def get_patient_record(self, patient_id, fields=None):
        return {"patient_id": patient_id, "pathology": {"primary_tumor_site": "Oropharynx"}, "withheld_fields": []}


class FakeLocalizer:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        Image.new("RGB", (8, 8)).save(tmp / "thumb.png")

    def open_slide(self, slide_id):
        return {"slide_id": slide_id, "thumbnail_path": str(self.tmp / "thumb.png"), "level0_size": [100, 100],
                "mpp": 0.25, "native_magnification": 40.0,
                "grid": {"rows": 8, "cols": 8, "tissue_fraction": {"C4": 0.9}, "tissue_cells": ["C4"]}}

    def get_crop(self, slide_id, cell_id, magnification=None):
        if cell_id != "C4":
            return {"error": f"ValueError: cell id '{cell_id}' outside grid A1..H8"}
        p = self.tmp / f"{cell_id}.png"
        Image.new("RGB", (8, 8)).save(p)
        return {"crop_id": f"{cell_id}_{magnification or 'cell'}x_896", "cell_id": cell_id, "path": str(p),
                "effective_magnification": magnification or 5.0, "field_of_view_um": 896.0,
                "cell_tissue_fraction": 0.9}


@pytest.fixture
def toolbox(tmp_path: Path) -> AgentToolbox:
    return AgentToolbox(FakeRR(), FakeLocalizer(tmp_path), MockAnalyzer("keratin pearls present"), "001", SLIDE)


def turn(*calls: ToolCall, text: str = "") -> LLMTurn:
    return LLMTurn(text=text, calls=list(calls), prompt_tokens=100, output_tokens=10)


def test_normal_finish(toolbox: AgentToolbox) -> None:
    llm = ScriptedLLM([
        turn(ToolCall("open_slide", {"slide_id": SLIDE})),
        turn(ToolCall("get_crop", {"slide_id": SLIDE, "cell_id": "C4", "magnification": 20})),
        turn(ToolCall("analyze_image", {"image_id": "C4_20x_896", "question": "Keratin pearls?"})),
        turn(ToolCall("submit_answer", {"answer": "C", "evidence": ["C4_20x_896: keratin pearls"]})),
    ])
    tr = run_question(Q, SLIDE, llm, toolbox, Limits(max_steps=8))
    assert tr["final"] == {"answer": "C", "evidence": ["C4_20x_896: keratin pearls"], "rationale": None,
                           "source": "submit"}
    c = tr["counts"]
    assert c["turns"] == 4 and c["tool_calls"] == 3 and c["tool_errors"] == 0
    assert c["by_tool"] == {"open_slide": 1, "get_crop": 1, "analyze_image": 1}
    assert tr["steps"][2]["observation"]["answer"] == "keratin pearls present"
    assert tr["tokens"] == {"prompt": 400, "output": 40}
    assert "ground_truth" not in json.dumps(llm.sent, default=str)  # planner never sees the answer


def test_malformed_calls_return_errors_and_continue(toolbox: AgentToolbox) -> None:
    llm = ScriptedLLM([
        turn(ToolCall("open_slide", {})),                                              # missing arg
        turn(ToolCall("open_slide", {"slide_id": SLIDE})),
        turn(ToolCall("get_crop", {"slide_id": SLIDE, "cell_id": "Z9"}),               # tool-level error
             ToolCall("get_crop", {"slide_id": SLIDE, "cell_id": "C4", "magnification": "high"}),  # bad type
             ToolCall("analyze_image", {"image_id": "nope", "question": "?"}),          # unknown image
             ToolCall("delete_slide", {"slide_id": SLIDE}),                             # unknown tool
             ToolCall("get_patient_record", {"patient_id": "999"})),                    # other patient
        turn(ToolCall("submit_answer", {"answer": "Z", "evidence": []})),               # invalid letter
        turn(ToolCall("submit_answer", {"answer": "B", "evidence": ["thumbnail"]})),
    ])
    tr = run_question(Q, SLIDE, llm, toolbox, Limits(max_steps=8))
    assert tr["final"]["answer"] == "B" and tr["final"]["source"] == "submit"
    assert tr["counts"]["tool_errors"] == 6 and tr["counts"]["invalid_submits"] == 1
    errors = [s["observation"]["error"] for s in tr["steps"] if s["observation"].get("error")]
    assert any("missing ['slide_id']" in e for e in errors)
    assert any("must be a number" in e for e in errors)
    assert any("unknown tool 'delete_slide'" in e for e in errors)
    assert any("only patient '001'" in e for e in errors)
    # the planner received the error observations
    sent_obs = [r.response for s in llm.sent for r in (s["tool_results"] or [])]
    assert any("error" in o for o in sent_obs)


def test_max_steps_forces_submit(toolbox: AgentToolbox) -> None:
    looping = [turn(ToolCall("analyze_image", {"image_id": "thumbnail", "question": "?"})) for _ in range(2)]
    llm = ScriptedLLM([turn(ToolCall("open_slide", {"slide_id": SLIDE})), *looping,
                       turn(ToolCall("submit_answer", {"answer": "A", "evidence": ["thumbnail"]}))])
    tr = run_question(Q, SLIDE, llm, toolbox, Limits(max_steps=4))
    assert tr["counts"]["turns"] == 4
    assert llm.sent[-1]["force"] == ["submit_answer"] and FORCE in llm.sent[-1]["text"]
    assert tr["final"]["source"] == "forced_submit" and tr["final"]["answer"] == "A"


def test_cutoff_without_answer_uses_text_fallback_or_none(toolbox: AgentToolbox) -> None:
    llm = ScriptedLLM([turn(text="I think the answer is (C)."), turn(text="still thinking")])
    tr = run_question(Q, SLIDE, llm, toolbox, Limits(max_steps=2))
    assert tr["final"]["source"] == "text_fallback" and tr["final"]["answer"] == "C"
    assert tr["counts"]["no_call_turns"] == 2
    tr = run_question(Q, SLIDE, ScriptedLLM([turn(text="no idea")] * 2), toolbox, Limits(max_steps=2))
    assert tr["final"]["answer"] is None and tr["final"]["source"] == "none"


def test_tool_budget(toolbox: AgentToolbox) -> None:
    calls = [ToolCall("open_slide", {"slide_id": SLIDE})] * 3
    llm = ScriptedLLM([turn(*calls), turn(ToolCall("submit_answer", {"answer": "A", "evidence": []}))])
    tr = run_question(Q, SLIDE, llm, toolbox, Limits(max_steps=5, max_tool_calls=2))
    assert tr["counts"]["tool_calls"] == 2 and tr["counts"]["budget_rejected_calls"] == 1
    assert llm.sent[-1]["force"] == ["submit_answer"]


def test_no_localizer_variant(tmp_path: Path) -> None:
    assert "get_crop" not in tool_names(use_localizer=False) and "get_crop" in tool_names(True)
    assert "get_crop" not in system_prompt(False, Limits())
    enum = declarations(["A", "B"], False)[-1]["parameters"]["properties"]["answer"]["enum"]
    assert enum == ["A", "B"]
    tb = AgentToolbox(FakeRR(), FakeLocalizer(tmp_path), MockAnalyzer(), "001", SLIDE, use_localizer=False)
    obs, _ = tb.execute(ToolCall("get_crop", {"slide_id": SLIDE, "cell_id": "C4"}))
    assert "unknown tool 'get_crop'" in obs["error"]


def test_write_trace(toolbox: AgentToolbox, tmp_path: Path) -> None:
    llm = ScriptedLLM([turn(ToolCall("open_slide", {"slide_id": SLIDE})),
                       turn(ToolCall("get_crop", {"slide_id": SLIDE, "cell_id": "C4", "magnification": 10})),
                       turn(ToolCall("submit_answer", {"answer": "C", "evidence": ["C4_10x_896"]}))])
    tr = run_question(Q, SLIDE, llm, toolbox, Limits())
    tr["evaluation_only"] = {"ground_truth": "C", "correct": True}
    j, m = write_trace(tr, tmp_path / "traces")
    assert json.loads(j.read_text())["final"]["answer"] == "C"
    md = m.read_text()
    assert "✅ correct" in md and "**get_crop**" in md and "![C4_10x_896]" in md


def test_evidence_grounding_proxy() -> None:
    import importlib.util

    script = Path(__file__).parents[1] / "scripts" / "run_agent.py"
    spec = importlib.util.spec_from_file_location("run_agent", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    trace = {"steps": [{"tool": "get_crop", "args": {}, "observation": {"image_id": "C4_20x_896"}},
                       {"tool": "get_crop", "args": {}, "observation": {"image_id": "B4_20x_896"}},
                       {"tool": "get_crop", "args": {}, "observation": {"error": "tool-call budget exhausted"}},
                       {"tool": "analyze_image", "args": {"image_id": "C4_20x_896"}, "observation": {}}],
             "final": {"evidence": ["C4_20x_896: pearls", "B4_20x_896: pearls", "record: pT1"]}}
    assert mod.evidence_grounding(trace) == {"items": 3, "cite_image": 2, "cite_analyzed_image": 1,
                                             "cite_unanalyzed_image": 1}
