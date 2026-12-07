"""CONCH tool + CONCH-direct logic with MockConch (no GPU, no network)."""

import re
from pathlib import Path

import pytest
import yaml
from PIL import Image

from loupe.agent.llm import LLMTurn, ScriptedLLM, ToolCall
from loupe.agent.planner import CONCH_USAGE, Limits, run_question, system_prompt
from loupe.agent.tool_schemas import declarations, tool_names
from loupe.agent.toolbox import AgentToolbox
from loupe.baselines.conch_direct import (
    aggregate_q0,
    choose_option,
    decide_type,
    option_assertions,
    pick_best,
    q0_classes,
    stem_types,
)
from loupe.tools.conch_classifier import CONCH_TEMPLATES, MockConch, as_classes
from loupe.tools.image_analyzer import MockAnalyzer

CFG = yaml.safe_load((Path(__file__).parents[1] / "configs/conch_prompts.yaml").read_text())
SLIDE = "PrimaryTumor_HE_001"


class FakeLoc:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        Image.new("RGB", (8, 8)).save(tmp / "thumb.png")

    def open_slide(self, slide_id):
        return {"thumbnail_path": str(self.tmp / "thumb.png"), "level0_size": [1, 1], "mpp": 0.25,
                "native_magnification": 40.0, "grid": {"rows": 8, "cols": 8, "tissue_fraction": {"C4": 0.9}}}

    def get_crop(self, slide_id, cell_id, magnification=None):
        p = self.tmp / f"{cell_id}_nerve.png"
        Image.new("RGB", (8, 8)).save(p)
        return {"crop_id": "C4_20x_896", "cell_id": "C4", "path": str(p), "effective_magnification": 20,
                "field_of_view_um": 448, "cell_tissue_fraction": 0.9}


class FakeRR:
    def get_patient_record(self, pid, fields=None):
        return {"patient_id": pid}


@pytest.fixture
def tb(tmp_path: Path) -> AgentToolbox:
    t = AgentToolbox(FakeRR(), FakeLoc(tmp_path), MockAnalyzer(), "001", SLIDE, conch=MockConch())
    t.execute(ToolCall("open_slide", {"slide_id": SLIDE}))
    t.execute(ToolCall("get_crop", {"slide_id": SLIDE, "cell_id": "C4", "magnification": 20}))
    return t


def test_variant_tools_and_prompt() -> None:
    assert "classify_crop" in tool_names(True, True) and "classify_crop" not in tool_names(True, False)
    assert CONCH_USAGE in system_prompt(True, Limits(), use_conch=True)
    assert "classify_crop" not in system_prompt(True, Limits())
    decl = {d["name"]: d for d in declarations(["A", "B"], True, True)}
    assert decl["classify_crop"]["parameters"]["required"] == ["image_id", "candidates"]


def test_classify_crop_observation(tb: AgentToolbox) -> None:
    obs, rec = tb.execute(ToolCall("classify_crop", {"image_id": "C4_20x_896",
                                                     "candidates": ["a nerve", "fat", "tumor"]}))
    assert set(obs) == {"image_id", "scores", "top"} and obs["top"] == "a nerve"
    assert abs(sum(obs["scores"].values()) - 1) < 0.01 and "path" not in str(obs)


@pytest.mark.parametrize("args,msg", [
    ({"image_id": "nope", "candidates": ["a", "b"]}, "unknown image_id"),
    ({"image_id": "C4_20x_896", "candidates": ["a"]}, "2 to 8"),
    ({"image_id": "C4_20x_896", "candidates": [f"c{i}" for i in range(9)]}, "2 to 8"),
    ({"image_id": "C4_20x_896", "candidates": ["a", "a"]}, "distinct"),
    ({"image_id": "C4_20x_896", "candidates": "a, b"}, "must be a array"),
    ({"image_id": "C4_20x_896"}, "missing ['candidates']"),
])
def test_classify_crop_errors(tb: AgentToolbox, args: dict, msg: str) -> None:
    obs, _ = tb.execute(ToolCall("classify_crop", args))
    assert msg in obs["error"]


def test_tool_unavailable_without_conch(tmp_path: Path) -> None:
    t = AgentToolbox(FakeRR(), FakeLoc(tmp_path), MockAnalyzer(), "001", SLIDE)
    obs, _ = t.execute(ToolCall("classify_crop", {"image_id": "x", "candidates": ["a", "b"]}))
    assert "unknown tool 'classify_crop'" in obs["error"]


def test_agent_conch_loop(tb: AgentToolbox) -> None:
    q = {"qid": "q", "patient_id": "001", "stem": "Perineural invasion?", "options": {"A": "Yes", "B": "No"}}
    llm = ScriptedLLM([LLMTurn(calls=[ToolCall("classify_crop", {"image_id": "C4_20x_896",
                                                                 "candidates": ["a nerve", "fat"]})]),
                       LLMTurn(calls=[ToolCall("submit_answer", {"answer": "A", "evidence": ["C4_20x_896"]})])])
    tr = run_question(q, SLIDE, llm, tb, Limits(), use_localizer=True, use_conch=True)
    assert tr["variant"] == "agent_conch" and tr["counts"]["by_tool"] == {"classify_crop": 1}
    assert any(d["name"] == "classify_crop" for d in llm.tools)


def test_conch_helpers() -> None:
    assert as_classes(["a", "b"]) == {"a": ["a"], "b": ["b"]} and len(CONCH_TEMPLATES) == 22
    opts = {"A": "Adenocarcinoma, NOS", "B": "SCC, Basaloid Type", "C": "Squamous cell carcinoma, non-keratinizing",
            "D": "SCC_Conventional-Keratinizing"}
    c = q0_classes(opts, CFG["q0_histologic_type"])
    assert c["A"] == ["adenocarcinoma"] and c["B"][0].startswith("basaloid")
    assert c["C"][0].startswith("non-keratinizing") and c["D"][0].startswith("keratinizing")
    crops = [{"probs": {"A": 0.6, "B": 0.4}, "logits": {"A": 0.2, "B": 0.3}, "top": "A"},
             {"probs": {"A": 0.1, "B": 0.9}, "logits": {"A": 0.1, "B": 0.4}, "top": "B"},
             {"probs": {"A": 0.7, "B": 0.3}, "logits": {"A": 0.2, "B": 0.1}, "top": "A"}]
    assert pick_best(aggregate_q0(crops, "mean_prob")) == "B"      # 0.467 vs 0.533
    assert pick_best(aggregate_q0(crops, "majority_vote")) == "A"  # 2 votes vs 1
    assert decide_type([0.2, 0.75, 0.1], ["x", "present", "x"], "max_prob", 0.7)
    assert not decide_type([0.2, 0.75, 0.1], ["x", "present", "x"], "top3_mean_prob", 0.5)
    assert decide_type([0.2, 0.75, 0.1, 0.0], ["x", "present", "x", "x"], "frac_argmax_present", 0.25)


def test_option_parser_and_choice() -> None:
    c1 = CFG["q1_invasion"]
    hedge = re.compile(c1["hedge_words"], re.I)
    asked = stem_types("Is there evidence of vascular, lymphovascular, or perineural invasion?", c1)
    assert set(asked) == {"perineural", "vascular", "lymphovascular"}
    assert option_assertions("Yes, vascular invasion is present", asked, hedge) == \
        {"perineural": None, "vascular": True, "lymphovascular": None}
    assert option_assertions("No, but lymphovascular invasion is present", ["perineural"], hedge) == \
        {"perineural": False, "vascular": None, "lymphovascular": True}
    assert option_assertions("Perineural invasion is equivocal", ["perineural"], hedge) == \
        {"perineural": None, "vascular": None, "lymphovascular": None}
    opts = {"A": "Vascular invasion is present", "B": "Lymphovascular invasion is present",
            "C": "Perineural invasion is present", "D": "None of the above is present",
            "E": "Both vascular and lymphovascular invasion are present"}
    assert choose_option({"perineural": False, "vascular": False, "lymphovascular": False}, opts, asked, c1) == "D"
    assert choose_option({"perineural": False, "vascular": True, "lymphovascular": True}, opts, asked, c1) == "E"
