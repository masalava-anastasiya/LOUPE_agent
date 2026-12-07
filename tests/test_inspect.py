"""inspect = crop + analyzer in one tool call (fake localizer, MockAnalyzer)."""

from pathlib import Path

import pytest
from PIL import Image

from loupe.agent.llm import ToolCall
from loupe.agent.planner import Limits, run_question
from loupe.agent.tool_schemas import INSPECT
from loupe.agent.toolbox import AgentToolbox
from loupe.tools.image_analyzer import MockAnalyzer

SLIDE = "PrimaryTumor_HE_001"


class FakeLoc:
    def __init__(self, tmp: Path) -> None:
        self.tmp, self.crops = tmp, []
        Image.new("RGB", (8, 8)).save(tmp / "thumb.png")

    def open_slide(self, slide_id):
        return {"thumbnail_path": str(self.tmp / "thumb.png"), "level0_size": [1, 1], "mpp": 0.25,
                "native_magnification": 40.0, "grid": {"rows": 8, "cols": 8, "tissue_fraction": {"C4": 0.9}}}

    def get_crop(self, slide_id, cell_id, magnification=None):
        if cell_id != "C4":
            return {"error": f"ValueError: cell id '{cell_id}' outside grid A1..H8"}
        self.crops.append((cell_id, magnification))
        p = self.tmp / f"{cell_id}_{magnification:g}x.png"
        Image.new("RGB", (8, 8)).save(p)
        return {"crop_id": f"{cell_id}_{magnification:g}x_896", "cell_id": cell_id, "path": str(p),
                "effective_magnification": float(magnification), "field_of_view_um": 448.0,
                "cell_tissue_fraction": 0.9}


class ByWording(MockAnalyzer):
    def analyze(self, image_path, question):
        out = super().analyze(image_path, question)
        out["answer"] = "Nerve encased.\nFINAL: ABSENT" if "free of" in question else "Tumor at nerve.\nFINAL: PRESENT"
        return out


@pytest.fixture
def tb(tmp_path: Path) -> AgentToolbox:
    return AgentToolbox(None, FakeLoc(tmp_path), ByWording(), "001", SLIDE, prompt_mode="neutral",
                        extra_tools=[INSPECT])


def test_inspect_one_call(tb: AgentToolbox) -> None:
    obs, detail = tb.execute(ToolCall("inspect", {"cell_id": "C4", "magnification": 20, "question": "Nerves?"}))
    assert obs == {"image_id": "C4_20x_896", "effective_magnification": 20.0,
                   "answer": "Tumor at nerve.\nFINAL: PRESENT", "verdict": "present"}
    assert tb.images["C4_20x_896"].endswith("C4_20x.png") and "path" not in str(obs)


def test_inspect_polarity(tb: AgentToolbox) -> None:
    obs, _ = tb.execute(ToolCall("inspect", {"cell_id": "C4", "magnification": 20, "question": "q",
                                             "finding": "perineural"}))
    assert obs["verdict"] == "present" and obs["positive_verdict"] == "present" and obs["negative_verdict"] == "absent"


def test_inspect_thumbnail(tb: AgentToolbox) -> None:
    obs, _ = tb.execute(ToolCall("inspect", {"cell_id": "thumbnail", "magnification": 1, "question": "Organ?"}))
    assert obs["image_id"] == "thumbnail" and obs["effective_magnification"] is None and "thumbnail" in tb.images


@pytest.mark.parametrize("args,msg", [
    ({"cell_id": "Z9", "magnification": 20, "question": "q"}, "outside grid"),
    ({"cell_id": "C4", "magnification": 20, "question": "q", "finding": "nodal"}, "must be one of"),
    ({"cell_id": "C4", "magnification": "high", "question": "q"}, "must be a number"),
    ({"cell_id": "C4", "question": "q"}, "missing ['magnification']"),
])
def test_inspect_errors(tb: AgentToolbox, args: dict, msg: str) -> None:
    obs, _ = tb.execute(ToolCall("inspect", args))
    assert msg in obs["error"]


def test_inspect_counts_as_one_tool_call(tb: AgentToolbox) -> None:
    from loupe.agent.llm import LLMTurn, ScriptedLLM

    q = {"qid": "q", "patient_id": "001", "stem": "PNI?", "options": {"A": "Yes", "B": "No"}}
    llm = ScriptedLLM([LLMTurn(calls=[ToolCall("inspect", {"cell_id": "C4", "magnification": 20, "question": "q",
                                                           "finding": "perineural"})]),
                       LLMTurn(calls=[ToolCall("submit_answer", {"answer": "A", "evidence": ["C4_20x_896"]})])])
    tr = run_question(q, SLIDE, llm, tb, Limits())
    assert tr["counts"]["tool_calls"] == 1 and tr["counts"]["by_tool"] == {"inspect": 1}


def test_old_variants_have_no_inspect(tmp_path: Path) -> None:
    old = AgentToolbox(None, FakeLoc(tmp_path), MockAnalyzer(), "001", SLIDE)
    obs, _ = old.execute(ToolCall("inspect", {"cell_id": "C4", "magnification": 20, "question": "q"}))
    assert "unknown tool 'inspect'" in obs["error"]


def test_legacy_mode_inspect(tmp_path: Path) -> None:
    tb = AgentToolbox(None, FakeLoc(tmp_path), MockAnalyzer("Nerves seen."), "001", SLIDE, extra_tools=[INSPECT])
    obs, _ = tb.execute(ToolCall("inspect", {"cell_id": "C4", "magnification": 10, "question": "q"}))
    assert obs["answer"] == "Nerves seen." and obs["verdict"] is None
