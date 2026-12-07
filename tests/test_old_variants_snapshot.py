"""Old variants must not change: prompts, tool schemas, analyzer params and cache keys vs snapshots.

tests/fixtures/snapshots/old_variants.json was written before the routed agent and the
new analyzers were added. The saved traces in outputs/ were checked against it: every agent / agent_no_localizer /
agent_conch trace's system_prompt equals the snapshot's `config_limits` prompt.
"""

import json
from pathlib import Path

import pytest

from loupe.agent.planner import Limits, system_prompt, task_message
from loupe.agent.tool_schemas import declarations, tool_names
from loupe.agent.toolbox import ANALYZER_SUFFIX
from loupe.baselines.thumbnail_only import PREAMBLE, build_prompt
from loupe.config import REPO_ROOT, load_config

SNAP = json.loads((Path(__file__).parent / "fixtures/snapshots/old_variants.json").read_text())
VARIANTS = {"agent": (True, False), "agent_no_localizer": (False, False), "agent_conch": (True, True)}
Q = {"qid": "hancock_001_q01", "patient_id": "001", "stem": "Is there perineural invasion?",
     "options": {"A": "Yes", "B": "No", "C": "Cannot be determined"}}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_system_prompt_and_declarations(variant: str, cfg) -> None:
    loc, conch = VARIANTS[variant]
    a = cfg.raw["agent"]
    lim = Limits(a["max_steps"], a["max_tool_calls"], a["max_total_tokens"])
    assert system_prompt(loc, lim, conch) == SNAP["system_prompt"][variant]["config_limits"]
    assert system_prompt(loc, Limits(), conch) == SNAP["system_prompt"][variant]["default_limits"]
    assert declarations(["A", "B", "C"], loc, conch) == SNAP["declarations"][variant]["ABC"]
    assert declarations(list("ABCDE"), loc, conch) == SNAP["declarations"][variant]["ABCDE"]
    assert tool_names(loc, conch) == SNAP["tool_names"][variant]


def test_task_message_suffix_and_baseline_prompts() -> None:
    assert task_message(Q, "PrimaryTumor_HE_001") == SNAP["task_message"]
    assert ANALYZER_SUFFIX == SNAP["analyzer_suffix"]
    for mode in PREAMBLE:
        assert build_prompt(dict(Q, question_type="HE_invasion"), mode) == SNAP["thumbnail_prompts"][mode]


def test_medgemma_params(cfg) -> None:
    from loupe.tools.factory import build_analyzer

    an = build_analyzer(cfg, device="cpu")
    assert an.params == SNAP["medgemma_params"]["default"]
    for n in ("32", str(cfg.raw["agent"]["analyzer_max_new_tokens"])):
        an.max_new_tokens = int(n)
        assert an.params == SNAP["medgemma_params"][n]
        # byte-identical serialisation -> identical analyzer cache keys
        assert json.dumps(an.params, sort_keys=True) == json.dumps(SNAP["medgemma_params"][n], sort_keys=True)


def test_planner_cache_key(cfg) -> None:
    pytest.importorskip("google.genai")
    from google.genai import types

    from loupe.agent.llm import GeminiLLM

    llm = GeminiLLM(cfg.planner_model, "fake-key", 60, 0, None)
    s = llm.start(SNAP["system_prompt"]["agent"]["config_limits"], SNAP["declarations"]["agent"]["ABC"])
    s.contents.append(types.Content(role="user", parts=[types.Part(text=SNAP["task_message"])]))
    assert s._cache_key(None) == SNAP["planner_cache_key"]["seed0"]
    assert s._cache_key(["submit_answer"]) == SNAP["planner_cache_key"]["seed0_force"]
    llm.seed = 3
    assert s._cache_key(None) == SNAP["planner_cache_key"]["seed3"]


def test_record_retriever_default_output() -> None:
    from loupe.data.hancock import load_records
    from loupe.tools.record_retriever import RecordRetriever

    fix = Path(__file__).parent / "fixtures/hancock"
    rr = RecordRetriever(load_records(fix), json.loads((fix / "blood_data_reference_ranges.json").read_text()))
    for pid, want in SNAP["record_retriever"].items():
        assert rr.get_patient_record(pid) == want


def test_saved_traces_match_snapshot() -> None:
    """The committed traces were produced with exactly the snapshot prompts (skipped if outputs are absent)."""
    dirs = {"agent": "outputs/agent/agent/traces", "agent_no_localizer": "outputs/agent/agent_no_localizer/traces",
            "agent_conch": "outputs/conch_agent/test/agent_conch/traces"}
    for v, d in dirs.items():
        files = sorted((REPO_ROOT / d).glob("*.json"))
        if not files:
            pytest.skip(f"no saved traces in {d}")
        for f in files[:5]:
            assert json.loads(f.read_text())["system_prompt"] == SNAP["system_prompt"][v]["config_limits"]


def test_saved_trace_markdown_unchanged() -> None:
    """render_markdown reproduces the committed .md of old-variant traces byte for byte."""
    from loupe.agent.trace import render_markdown

    d = REPO_ROOT / "outputs/agent/agent/traces"
    files = sorted(d.glob("*.json"))[:6]
    if not files:
        pytest.skip("no saved traces")
    for f in files:
        assert render_markdown(json.loads(f.read_text()), d) == f.with_suffix(".md").read_text()
