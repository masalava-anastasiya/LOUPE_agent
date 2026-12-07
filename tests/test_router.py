"""Routed agent (ScriptedLLM, mock localizer data, HashConch, scripted analyzer; no GPU, no network)."""

import pytest
import yaml

from conftest import HashConch
from loupe.agent import router
from loupe.agent.llm import LLMTurn, ScriptedLLM, ToolCall
from loupe.agent.tool_schemas import INSPECT, SCREEN_SLIDE
from loupe.agent.toolbox import AgentToolbox
from loupe.baselines.conch_direct import slide_id_of
from loupe.config import REPO_ROOT, load_config
from loupe.mock_env import TEST_PIDS, mock_config, mock_questions
from loupe.tools.factory import build_localizer, build_record_retriever
from loupe.tools.image_analyzer import MockAnalyzer

PROMPTS = yaml.safe_load((REPO_ROOT / "configs/conch_prompts.yaml").read_text())
FROZEN = yaml.safe_load((REPO_ROOT / "configs/conch_frozen.yaml").read_text())["conch_direct"]
Q0, Q1 = mock_questions(TEST_PIDS)[0], mock_questions(TEST_PIDS)[3]  # 001 histologic type; 002 vascular/LVI
RULE = {"family": "conch_only", "tau": 0.5, "m": 1}


class VerdictAnalyzer(MockAnalyzer):
    """Answers 'FINAL: PRESENT' to positive and 'FINAL: ABSENT' to negative wording (verdict present)."""

    def analyze(self, image_path, question):
        out = super().analyze(image_path, question)
        out["answer"] = "Seen.\nFINAL: ABSENT" if "free of" in question else "Seen.\nFINAL: PRESENT"
        return out


@pytest.fixture(scope="module")
def cfg():
    return mock_config(load_config())


@pytest.fixture(scope="module")
def tools(cfg):
    return build_record_retriever(cfg), build_localizer(cfg)


def rcfg(cfg, variant="agent_routed", **kw) -> dict:
    return {**router.routed_config(cfg.raw, variant), **kw}


def toolbox(tools, q) -> AgentToolbox:
    rr, loc = tools
    return AgentToolbox(rr, loc, VerdictAnalyzer(), q["patient_id"], slide_id_of(q), conch=HashConch(),
                        prompt_mode="neutral", extra_tools=[SCREEN_SLIDE, INSPECT], question=q,
                        screen_cfg={"prompts": PROMPTS, "frozen": FROZEN})


def run(cfg, tools, q, llm=None, rule=RULE, variant="agent_routed", **kw) -> dict:
    return router.run_routed(q, slide_id_of(q), llm, toolbox(tools, q), rcfg(cfg, variant, **kw), FROZEN,
                             PROMPTS["q1_invasion"], rule, variant)


def router_calls(tr) -> list[tuple]:
    return [(s["tool"], s["args"].get("finding")) for s in tr["steps"] if s.get("actor") == "router"]


def test_phase1_order_histologic_type(cfg, tools) -> None:
    tr = run(cfg, tools, Q0)
    assert router_calls(tr) == [("get_patient_record", None), ("open_slide", None),
                                ("screen_slide", "histologic_type")] + [("inspect", None)] * 3
    screen = next(s for s in tr["steps"] if s["tool"] == "screen_slide")["observation"]
    assert tr["final"]["answer"] == tr["final"]["rule_answer"] == screen["top_option"]
    assert tr["final"]["source"] == "rule" and tr["counts"]["gemini_requests"] == 0 and tr["turns"] == []
    insp = [s for s in tr["steps"] if s["tool"] == "inspect"]
    assert [s["args"]["cell_id"] for s in insp] == [c["cell_id"] for c in screen["top_crops"]]
    assert "consistent with" in insp[0]["args"]["question"]


def test_phase1_order_invasion(cfg, tools) -> None:
    tr = run(cfg, tools, Q1)
    want = [("get_patient_record", None), ("open_slide", None)]
    for t in ("vascular", "lymphovascular"):
        want += [("screen_slide", t)] + [("inspect", t)] * 3
    assert router_calls(tr) == want
    assert set(tr["final"]["rule_detail"]["decisions"]) == {"vascular", "lymphovascular"}
    assert tr["counts"]["router_calls"] == len(want)


def test_ablation_flags(cfg, tools) -> None:
    tr = run(cfg, tools, Q1, variant="agent_routed_no_record")
    assert ("get_patient_record", None) not in router_calls(tr)
    tr = run(cfg, tools, Q1, variant="agent_routed_no_screen")
    calls = router_calls(tr)
    assert not any(c[0] == "screen_slide" for c in calls) and calls.count(("inspect", "vascular")) == 3
    # without a screen, conch_only falls back to vlm_only: VerdictAnalyzer says present -> both types present
    assert tr["final"]["rule_detail"]["decisions"] == {"vascular": True, "lymphovascular": True}
    tr = run(cfg, tools, Q1, variant="agent_routed_no_zoom")
    insp = [s for s in tr["steps"] if s["tool"] == "inspect"]
    assert len(insp) == 2 and all(s["args"]["cell_id"] == "thumbnail" for s in insp)
    tr = run(cfg, tools, Q0, variant="agent_routed_no_screen", q0_no_screen_proposal="none")
    assert tr["final"]["rule_answer"] is None and tr["final"]["source"] == "rule"  # old behaviour: no proposal


class LetterAnalyzer(MockAnalyzer):
    """Answers the MCQ with scripted letters, one per call."""

    def __init__(self, letters):
        super().__init__()
        self.letters, self.prompts = list(letters), []

    def analyze(self, image_path, question):
        out = super().analyze(image_path, question)
        self.prompts.append(question)
        out["answer"] = f"The answer is {self.letters.pop(0)})."
        return out


@pytest.mark.parametrize("letters, want", [("CCB", "C"), ("BDC", "B"), ("DBD", "D")])
def test_no_screen_histologic_type_mcq_vote(cfg, tools, letters, want) -> None:
    rr, loc = tools
    an = LetterAnalyzer(letters)
    tb = AgentToolbox(rr, loc, an, Q0["patient_id"], slide_id_of(Q0), conch=HashConch(), prompt_mode="neutral",
                      extra_tools=[SCREEN_SLIDE, INSPECT], question=Q0,
                      screen_cfg={"prompts": PROMPTS, "frozen": FROZEN})
    rc = rcfg(cfg, "agent_routed_no_screen")
    assert rc["q0_no_screen_proposal"] == "mcq_vote"
    tr = router.run_routed(Q0, slide_id_of(Q0), None, tb, rc, FROZEN, PROMPTS["q1_invasion"], RULE,
                           "agent_routed_no_screen")
    calls = router_calls(tr)
    assert calls[-3:] == [("mcq_crop", None)] * 3 and not any(c[0] in ("screen_slide", "inspect") for c in calls)
    grid = next(s for s in tr["steps"] if s["tool"] == "open_slide")["observation"]["grid"]["tissue_cells"]
    top3 = sorted(grid, key=lambda c: (-grid[c], c))[:3]
    assert [s["args"]["cell_id"] for s in tr["steps"] if s["tool"] == "mcq_crop"] == top3
    assert all(s["args"]["magnification"] == FROZEN["q0_magnification"] for s in tr["steps"] if s["tool"] == "mcq_crop")
    assert tr["final"]["answer"] == tr["final"]["rule_answer"] == want  # ties -> earliest letter
    assert tr["final"]["rule_detail"] == {"source": "mcq_majority_vote", "votes": list(letters)}
    assert an.prompts[0].startswith("The image is a 10x field of view") and "D) Lymphoma" in an.prompts[0]
    phase1 = {"findings": ["histologic_type"], "screens": {}, "inspections": {"histologic_type": []},
              "mcq_votes": [{"image_id": "C4_10x_896", "parsed": "B", "answer": "B) basaloid"}]}
    assert "- multiple-choice answer on C4_10x_896: parsed B. Answer: B) basaloid" in router.summarize_phase1(phase1)


def test_screen_variants_ignore_mcq_vote(cfg, tools) -> None:
    tr = run(cfg, tools, Q0)  # agent_routed: the screen still decides, no mcq_crop steps
    assert not any(s["tool"] == "mcq_crop" for s in tr["steps"])
    assert tr["final"]["rule_detail"]["source"] == "screen_top_option"


def submit(answer, reason=None):
    args = {"answer": answer, "evidence": ["C4_20x_896"], "rationale": "r"}
    if reason is not None:
        args["override_reason"] = reason
    return LLMTurn(calls=[ToolCall("submit_answer", args)], prompt_tokens=10, output_tokens=2)


def test_override_rejected_then_fallback(cfg, tools) -> None:
    rule_letter = run(cfg, tools, Q1)["final"]["rule_answer"]
    other = next(k for k in Q1["options"] if k != rule_letter)
    llm = ScriptedLLM([submit(other), submit(other)])
    tr = run(cfg, tools, Q1, llm=llm)
    assert tr["final"]["answer"] == rule_letter and tr["final"]["source"] == "rule_fallback"
    assert not tr["final"]["overridden"] and tr["counts"]["invalid_submits"] == 2
    assert "differs from the proposed answer" in llm.sent[1]["tool_results"][0].response["error"]
    assert f"Proposed answer (decision rule conch_only(tau=0.5, m=1)): {rule_letter})" in llm.sent[0]["text"]
    assert {d["name"] for d in llm.tools} == {"inspect", "get_patient_record", "submit_answer"}
    assert "override_reason" in llm.tools[-1]["parameters"]["properties"]


def test_override_with_reason_and_extra_calls(cfg, tools) -> None:
    rule_letter = run(cfg, tools, Q1)["final"]["rule_answer"]
    other = next(k for k in Q1["options"] if k != rule_letter)
    llm = ScriptedLLM([
        LLMTurn(calls=[ToolCall("inspect", {"cell_id": "D4", "magnification": 20, "question": "Vessels?"}),
                       ToolCall("get_crop", {"slide_id": slide_id_of(Q1), "cell_id": "D4"})]),
        submit(other, reason="inspect D4 shows no tumor in vessels")])
    tr = run(cfg, tools, Q1, llm=llm)
    assert tr["final"]["answer"] == other and tr["final"]["overridden"]
    assert tr["final"]["override_reason"].startswith("inspect D4")
    assert tr["counts"]["by_tool"] == {"inspect": 1} and tr["counts"]["tool_errors"] == 1  # get_crop not allowed
    assert tr["counts"]["gemini_requests"] == 2


def test_accept_rule_answer_and_budget(cfg, tools) -> None:
    rule_letter = run(cfg, tools, Q0)["final"]["rule_answer"]
    llm = ScriptedLLM([LLMTurn(calls=[ToolCall("inspect", {"cell_id": "D4", "magnification": 10,
                                                           "question": "q"})]) for _ in range(2)]
                      + [submit(rule_letter)])
    tr = run(cfg, tools, Q0, llm=llm, max_extra_calls=2, max_phase2_turns=4)
    assert tr["final"]["answer"] == rule_letter and tr["final"]["source"] == "forced_submit"
    assert tr["counts"]["tool_calls"] == 2 and tr["counts"]["budget_rejected_calls"] == 0
    assert llm.sent[-1]["force"] == ["submit_answer"] and tr["counts"]["gemini_requests"] == 3
    # a forced turn without a submit ends Phase 2 and keeps the rule's answer
    looping = [LLMTurn(calls=[ToolCall("inspect", {"cell_id": "D4", "magnification": 10, "question": "q"})])] * 5
    tr = run(cfg, tools, Q0, llm=ScriptedLLM(looping), max_extra_calls=2, max_phase2_turns=4)
    assert tr["final"]["source"] == "rule_fallback" and tr["final"]["answer"] == rule_letter
    assert tr["counts"]["gemini_requests"] == 3


@pytest.mark.parametrize("family,score,verdicts,want", [
    ("conch_only", 0.6, ["absent"] * 3, True), ("conch_only", 0.4, ["present"] * 3, False),
    ("vlm_only", 0.9, ["absent", "present", "undetermined"], True), ("vlm_only", 0.9, ["absent"] * 3, False),
    ("and", 0.6, ["present"], True), ("and", 0.6, ["absent"], False), ("and", 0.4, ["present"], False),
    ("or", 0.4, ["present"], True), ("or", 0.6, ["absent"], True), ("or", 0.4, ["absent"], False),
    ("vote", 0.6, ["absent", "absent", "present"], False), ("vote", 0.6, ["absent", "present"], True),
    ("vote", 0.4, ["present", "present", "absent"], False),
    ("vote", 0.4, ["present"] * 3, True), ("vote", 0.4, ["undetermined"], False),
    ("conch_only", None, ["present"], True), ("and", None, ["absent"], False),
])
def test_decide_invasion(family, score, verdicts, want) -> None:
    assert router.decide_invasion(score, verdicts, {"family": family, "tau": 0.5, "m": 1}) is want


def test_decide_invasion_m_and_errors() -> None:
    assert not router.decide_invasion(0.9, ["present"], {"family": "vlm_only", "tau": 0.5, "m": 2})
    with pytest.raises(ValueError):
        router.decide_invasion(0.9, [], {"family": "max", "tau": 0.5, "m": 1})


def test_presets_and_rule_file(cfg, tmp_path) -> None:
    assert set(cfg.raw["agent"]["routed_presets"]) == {"agent_routed", "agent_routed_no_screen",
                                                       "agent_routed_no_record", "agent_routed_no_zoom"}
    with pytest.raises(ValueError):
        router.routed_config(cfg.raw, "agent_routed_fast")
    rule, src = router.load_rule({"rule": RULE, "rule_file": "nope.yaml"}, tmp_path)
    assert rule == RULE and src == "config default"
    (tmp_path / "frozen.yaml").write_text(yaml.safe_dump({"rule": {"family": "and", "tau": 0.3, "m": 2}}))
    assert router.load_rule({"rule": RULE, "rule_file": "frozen.yaml"}, tmp_path)[0]["family"] == "and"


def test_planner_mode_none_script(tmp_path) -> None:
    """run_agent.py --mock --planner-mode none writes <variant>_noplanner without any LLM."""
    import subprocess
    import sys

    out = tmp_path / "agent"
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts/run_agent.py"), "--mock", "--variants",
                        "agent_routed", "--planner-mode", "none", "--out-root", str(out), "--limit", "2"],
                       capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    import json

    m = json.loads((out / "agent_routed_noplanner/metrics.json").read_text())
    assert m["routing"]["mean_gemini_requests"] == 0 and m["planner_model"] == "none"
