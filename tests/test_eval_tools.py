"""Option shift, Fleiss' kappa, VLM-direct parsing, replay summary, stability, router fitting, record_only."""

import importlib.util
import json
from pathlib import Path

import pytest

from loupe.baselines.vlm_direct import crop_prompt, majority_vote, parse_answer
from loupe.config import REPO_ROOT, load_config
from loupe.eval.metrics import fleiss_kappa
from loupe.eval.option_shift import shift_options, unshift_letter
from loupe.eval.replay import collect_pairs, parse_image_id, resolve_image, summarize
from loupe.eval.stability import majority, stability
from loupe.mock_env import MOCK_ROOT, TEST_PIDS, mock_config, mock_questions, write_mock_traces

Q = {"qid": "q1", "patient_id": "001", "question_type": "HE_histologic_type", "stem": "Type?",
     "options": {"A": "Adeno", "B": "SCC basaloid", "C": "SCC keratinizing", "D": "Lymphoma"},
     "answer_letter": "B", "answer_text": "SCC basaloid", "answer_raw": "B) SCC basaloid"}


def script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), REPO_ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- option shift
@pytest.mark.parametrize("k", [1, 2, 3])
def test_shift_preserves_answer_text(k: int) -> None:
    s = shift_options(Q, k)
    assert s["options"][s["answer_letter"]] == Q["answer_text"] == s["answer_text"]
    assert sorted(s["options"].values()) == sorted(Q["options"].values()) and list(s["options"]) == list("ABCD")
    assert s["option_shift"] == k and s["answer_raw"] == f"{s['answer_letter']}) SCC basaloid"
    for letter, text in s["options"].items():
        orig = unshift_letter(letter, k, list("ABCD"))
        assert Q["options"][orig] == text


def test_shift_by_n_is_identity() -> None:
    s = shift_options(Q, len(Q["options"]))
    assert s["options"] == Q["options"] and s["answer_letter"] == Q["answer_letter"]
    assert shift_options(Q, 0) == Q and Q["answer_letter"] == "B"  # input untouched
    two = dict(Q, options={"A": "Yes", "B": "No"}, answer_letter="A", answer_text="Yes")
    assert shift_options(two, 1)["options"] == {"A": "No", "B": "Yes"} and shift_options(two, 1)["answer_letter"] == "B"


# ---------------------------------------------------------------- kappa, vlm direct
def test_fleiss_kappa() -> None:
    assert fleiss_kappa([["A", "A"], ["B", "B"], ["A", "B"]]) == pytest.approx(1 / 3)
    assert fleiss_kappa([["A", "A", "A"], ["B", "B", "B"]]) == pytest.approx(1.0)
    assert fleiss_kappa([["A", "A"], ["A", "A"]]) is None and fleiss_kappa([["A", "B"]]) is None
    with pytest.raises(ValueError):
        fleiss_kappa([["A", "A"], ["A"]])


def test_vlm_direct_parse_and_vote() -> None:
    assert parse_answer("<think>..</think> so \\boxed{C}", list("ABCD")) == "C"
    assert parse_answer("\\boxed{A} then \\boxed{(D) Lymphoma}", list("ABCD")) == "D"
    assert parse_answer("B) SCC basaloid", list("ABCD")) == "B" and parse_answer("unsure", list("AB")) is None
    assert majority_vote(["B", "C", "C", None]) == "C" and majority_vote(["C", "B"]) == "B"
    assert majority_vote([None, None]) is None
    p = crop_prompt(Q, 10, "A {magnification}x field.")
    assert p.startswith("A 10x field.") and "D) Lymphoma" in p


# ---------------------------------------------------------------- replay
def test_replay_pairs_and_regeneration() -> None:
    cfg = mock_config(load_config())
    from loupe.tools.factory import build_localizer

    tdir = write_mock_traces(MOCK_ROOT, cfg)
    pairs = collect_pairs([tdir])
    assert len(pairs) == 3 * len(mock_questions(TEST_PIDS))  # the failed step is skipped
    assert parse_image_id("C4_20x_896") == ("C4", 20.0, 896) and parse_image_id("B2_cell_512") == ("B2", None, 512)
    assert parse_image_id("thumbnail") is None
    loc = build_localizer(cfg)
    missing = next(p for p in pairs if p["image_id"] == "E5_10x_896")
    path, how = resolve_image(missing, loc)
    assert how == "regenerated" and Path(path).exists() and path.endswith("E5_10x_896.png")
    assert resolve_image(next(p for p in pairs if p["image_id"] == "thumbnail"), loc)[1] == "recorded"
    assert resolve_image(dict(missing, image_id="weird"), loc)[1].startswith("error")


def _call(qid, img, answer, gt_q, rewording="none", sample=None, mode="legacy", verdict=None, step=0):
    return {"source": "s", "qid": qid, "step": step, "image_type": img,
            "base_question": "Is there perineural invasion?", "rewording": rewording, "sample": sample,
            "prompt_mode": mode, "answer": answer, "verdict": verdict,
            "error": None}


def test_replay_summary() -> None:
    man = {"p": {"question_type": "HE_invasion", "answer_text": "Yes"},
           "a": {"question_type": "HE_invasion", "answer_text": "No"}}
    calls = [_call("p", "crop", "Yes, present.", 0, step=1), _call("p", "crop", "Yes.", 0, step=2),
             _call("a", "crop", "Yes, tumor in nerve.", 0, step=3), _call("a", "crop", "No.", 0, step=4),
             _call("a", "crop", "No, not seen.", 0, rewording="prefix", step=3),
             _call("a", "crop", "Yes.", 0, sample=0, step=4),
             _call("a", "thumbnail", "This is colon tissue.", 0, step=5)]
    s = summarize(calls, man)
    d = s["invasion_yes"]["differences"]["crop"]
    assert (d["yes_rate_present"], d["yes_rate_absent"], d["difference"]) == (1.0, 0.5, 0.5)
    assert 0 < d["fisher_exact_p"] <= 1
    assert s["thumbnail_other_organ"] == {"thumbnail_answers": 1, "names_other_organ": 1, "rate": 1.0}
    assert s["flip_rate"]["rewording"] == {"flips": 1, "pairs": 1, "rate": 1.0}
    assert s["flip_rate"]["sample"] == {"flips": 1, "pairs": 1, "rate": 1.0}
    neutral = [_call("p", "crop", "x\nFINAL: PRESENT", 0, mode="neutral", verdict="present")]
    assert summarize(neutral, man)["invasion_yes"]["rates"]["crop_present"] == 1.0


# ---------------------------------------------------------------- stability
def test_stability_maps_shifted_letters() -> None:
    base = [{"qid": q, "patient_id": p, "parsed": "B", "ground_truth": "B", "correct": True, "n_options": 4}
            for q, p in (("q1", "1"), ("q2", "2"))]
    shifted = [dict(r, parsed="C", ground_truth="C", option_shift=1) for r in base]  # same text, shifted letters
    wrong = [dict(base[0], parsed="A", correct=False), base[1]]
    r = stability({"a": base, "b": shifted, "c": wrong})
    assert r["n_questions"] == 2 and r["accuracy_by_run"] == {"a": 1.0, "b": 1.0, "c": 0.5}
    assert r["same_answer_all_runs"] == 0.5 and r["majority_vote_accuracy"] == 1.0
    assert majority(["B", "A", "NONE"]) == "A" and majority(["NONE"]) == "NONE"


# ---------------------------------------------------------------- router fitting
def test_fit_router_selection_ties_go_first() -> None:
    fit = script("fit_router.py")
    res = [{"rule": {"family": "and"}, "correct": 3}, {"rule": {"family": "or"}, "correct": 5},
           {"rule": {"family": "vote"}, "correct": 5}]
    assert fit.select(res)["rule"]["family"] == "or"
    import yaml

    from loupe.agent.router import rule_grid

    grid = yaml.safe_load((REPO_ROOT / "configs/router_grid.yaml").read_text())
    rules = rule_grid(grid)
    assert rules[0] == {"family": "conch_only", "tau": 0.3, "m": 1} and len(rules) == 75


# ---------------------------------------------------------------- record_only
def test_record_only_toolbox_and_prompt(tmp_path) -> None:
    from loupe.agent.llm import LLMTurn, ScriptedLLM, ToolCall
    from loupe.agent.planner import Limits, record_only_prompt, run_question
    from loupe.agent.tool_schemas import RECORD, submit_answer
    from loupe.agent.toolbox import AgentToolbox

    class RR:
        def get_patient_record(self, pid, fields=None):
            return {"patient_id": pid, "withheld_fields": ["histologic_type"]}

    tb = AgentToolbox(RR(), None, None, "001", "S", only_tools=["get_patient_record"])
    assert set(tb.schemas) == {"get_patient_record", "submit_answer"}
    assert "unknown tool 'open_slide'" in tb.execute(ToolCall("open_slide", {"slide_id": "S"}))[0]["error"]
    sp = record_only_prompt(Limits(12, 16))
    assert "No images are available" in sp and "analyze_image" not in sp and "12 model turns" in sp
    llm = ScriptedLLM([LLMTurn(calls=[ToolCall("get_patient_record", {"patient_id": "001"})]),
                       LLMTurn(calls=[ToolCall("submit_answer", {"answer": "B", "evidence": ["record"]})])])
    tr = run_question(Q, "S", llm, tb, Limits(), system=sp, tools=[RECORD, submit_answer(list("ABCD"))],
                      variant="record_only")
    assert tr["variant"] == "record_only" and tr["final"]["answer"] == "B" and tr["system_prompt"] == sp
    assert [d["name"] for d in llm.tools] == ["get_patient_record", "submit_answer"]


# ---------------------------------------------------------------- every script end to end with --mock
@pytest.mark.parametrize("argv", [
    ["run_baseline.py", "--mock", "--analyzer", "octomed_8b", "--option-shift", "1"],
    ["run_baseline.py", "--mock", "--analyzer", "lingshu_7b", "--modes", "thumbnail", "text_only", "--limit", "2"],
    ["run_agent.py", "--mock", "--variants", "record_only", "agent_routed_no_zoom", "--option-shift", "1"],
    ["conch_direct.py", "--mock", "--split", "dev", "--grid"],
    ["conch_direct.py", "--mock", "--split", "test", "--grid", "--prompts", "configs/conch_sensitivity.yaml",
     "--limit", "2"],
    ["replay_analyzer.py", "--mock", "--prompt-mode", "neutral", "--perturb", "framing", "--samples", "1",
     "--split", "test"],
    ["vlm_direct.py", "--mock", "--split", "test", "--analyzer", "lingshu_7b", "--option-shift", "1"],
    ["fit_router.py", "--mock", "--limit", "2"],
    ["stability.py", "--mock"],
])
def test_scripts_run_with_mock(argv: list[str], tmp_path) -> None:
    import subprocess
    import sys

    extra = {"run_baseline.py": ["--out-root", str(tmp_path)],
             "run_agent.py": ["--out-root", str(tmp_path)], "replay_analyzer.py": ["--out-root", str(tmp_path)],
             "fit_router.py": ["--out", str(tmp_path / "frozen.yaml")],
             "stability.py": ["--out", str(tmp_path / "s.json")]}.get(argv[0], [])
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / argv[0]), *argv[1:], *extra],
                       capture_output=True, text=True, cwd=REPO_ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    assert not (REPO_ROOT / "configs/router_frozen.yaml").exists() or "mock: true" not in \
        (REPO_ROOT / "configs/router_frozen.yaml").read_text()
    if argv[0] == "run_agent.py":  # new variants never write the old variants' comparison.json
        assert not (tmp_path / "comparison.json").exists()
    if argv[0] == "run_baseline.py" and "--modes" in argv:  # per-analyzer comparison file, never the shared one
        assert (tmp_path / "baseline_comparison_lingshu_7b.json").exists()
        assert not (tmp_path / "baseline_comparison.json").exists()
    if argv[0] == "stability.py":
        assert json.loads((tmp_path / "s.json").read_text())["n_runs"] == 4
