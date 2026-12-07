"""Neutral analyzer prompts, verdict parsing and the polarity check (MockAnalyzer, no GPU)."""

from pathlib import Path

import pytest
from PIL import Image

from loupe.agent import analyzer_prompts as ap
from loupe.agent.llm import ToolCall
from loupe.agent.toolbox import ANALYZER_SUFFIX, AgentToolbox
from loupe.tools.image_analyzer import MockAnalyzer

PROMPTS = ap.load_prompts()


@pytest.mark.parametrize("answer,verdict", [
    ("Tumor nests around a nerve.\nFINAL: PRESENT", "present"),
    ("No nerves seen.\nFINAL: ABSENT", "absent"),
    ("Too blurry.\nFINAL: CANNOT DETERMINE", "undetermined"),
    ("text\n**FINAL: ABSENT**", "absent"),
    ("text\nFinal: present.", "present"),
    ("text\nFINAL: CANNOT BE DETERMINED", "undetermined"),
    ("text\nFINAL:PRESENT\n\nI hope this helps!", "present"),
    ("Options: FINAL: PRESENT / FINAL: ABSENT\nFINAL: ABSENT", "absent"),  # last FINAL wins
    ("final - absent", "absent"),
    ("There is perineural invasion.", "unparsed"),
    ("", "unparsed"),
    (None, "unparsed"),
])
def test_parse_verdict(answer, verdict) -> None:
    assert ap.parse_verdict(answer) == verdict


@pytest.mark.parametrize("pos,neg,out", [
    ("present", "absent", "present"), ("absent", "present", "absent"),
    ("present", "present", "undetermined"), ("absent", "absent", "undetermined"),
    ("undetermined", "absent", "undetermined"), ("present", "unparsed", "undetermined"),
    ("unparsed", "unparsed", "undetermined"),
])
def test_combine_polarity(pos, neg, out) -> None:
    assert ap.combine_polarity(pos, neg) == out


def test_templates() -> None:
    w = ap.wrap_neutral("Is there a nerve? ", PROMPTS)
    assert w.startswith("Is there a nerve?\n\nFirst describe") and w.endswith("FINAL: CANNOT DETERMINE.")
    assert ap.polarity_questions("perineural", PROMPTS) == ("Is there perineural invasion in this field?",
                                                             "Is this field free of perineural invasion?")
    assert ANALYZER_SUFFIX == ap.LEGACY_SUFFIX


class ScriptedAnalyzer(MockAnalyzer):
    """Answers by question wording (positive / negative polarity)."""

    def __init__(self, pos: str, neg: str) -> None:
        super().__init__()
        self.pos, self.neg, self.questions = pos, neg, []

    def analyze(self, image_path, question):
        self.questions.append(question)
        out = super().analyze(image_path, question)
        out["answer"] = self.neg if "free of" in question else self.pos
        return out


@pytest.fixture
def img(tmp_path: Path) -> str:
    p = tmp_path / "x.png"
    Image.new("RGB", (8, 8)).save(p)
    return str(p)


def test_ask_polarity(img: str) -> None:
    a = ScriptedAnalyzer("Tumor in nerve.\nFINAL: PRESENT", "Nerve involved.\nFINAL: ABSENT")
    obs, detail = ap.ask(a, img, "ignored", PROMPTS, finding="perineural")
    assert obs["verdict"] == "present" and obs["positive_verdict"] == "present" and obs["negative_verdict"] == "absent"
    assert obs["positive_answer"].startswith("Tumor") and obs["negative_answer"].startswith("Nerve")
    assert len(a.questions) == 2 and all(q.endswith("CANNOT DETERMINE.") for q in a.questions)
    a2 = ScriptedAnalyzer("FINAL: PRESENT", "FINAL: PRESENT")  # yes to both = acquiescence -> undetermined
    assert ap.ask(a2, img, "q", PROMPTS, finding="vascular")[0]["verdict"] == "undetermined"
    assert "unknown finding" in ap.ask(a, img, "q", PROMPTS, finding="nodal")[0]["error"]


def test_toolbox_neutral_mode(tmp_path: Path, img: str) -> None:
    class Loc:
        def open_slide(self, slide_id):
            return {"thumbnail_path": img, "level0_size": [1, 1], "mpp": 0.25, "native_magnification": 40.0,
                    "grid": {"rows": 8, "cols": 8, "tissue_fraction": {"C4": 0.9}}}

    a = ScriptedAnalyzer("Keratin pearls.\nFINAL: PRESENT", "")
    tb = AgentToolbox(None, Loc(), a, "001", "S", prompt_mode="neutral")
    tb.execute(ToolCall("open_slide", {"slide_id": "S"}))
    obs, _ = tb.execute(ToolCall("analyze_image", {"image_id": "thumbnail", "question": "Keratin pearls?"}))
    assert obs == {"image_id": "thumbnail", "answer": "Keratin pearls.\nFINAL: PRESENT", "verdict": "present"}
    legacy = AgentToolbox(None, Loc(), a, "001", "S")
    legacy.execute(ToolCall("open_slide", {"slide_id": "S"}))
    obs, _ = legacy.execute(ToolCall("analyze_image", {"image_id": "thumbnail", "question": "Keratin pearls?"}))
    assert set(obs) == {"image_id", "answer"} and a.questions[-1] == "Keratin pearls?" + ANALYZER_SUFFIX
    with pytest.raises(ValueError):
        AgentToolbox(None, Loc(), a, "001", "S", prompt_mode="leading")
