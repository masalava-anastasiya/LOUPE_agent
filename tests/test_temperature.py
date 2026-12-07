"""Planner temperature in the Gemini cache key and output-directory naming (no network)."""

import json
from pathlib import Path

import pytest

from loupe.runs import run_dir_name

SNAP = json.loads((Path(__file__).parent / "fixtures/snapshots/old_variants.json").read_text())


def _key(temperature: float, seed: int) -> str:
    pytest.importorskip("google.genai")
    from google.genai import types

    from loupe.agent.llm import GeminiLLM

    llm = GeminiLLM("gemini-3.5-flash-lite", "fake-key", 60, seed, None, temperature=temperature)
    s = llm.start(SNAP["system_prompt"]["agent"]["config_limits"], SNAP["declarations"]["agent"]["ABC"])
    s.contents.append(types.Content(role="user", parts=[types.Part(text=SNAP["task_message"])]))
    return s._cache_key(None)


def test_cache_key_unchanged_at_zero() -> None:
    assert _key(0.0, 0) == SNAP["planner_cache_key"]["seed0"]
    assert _key(0.0, 3) == SNAP["planner_cache_key"]["seed3"]


def test_cache_key_differs_by_temperature_and_seed() -> None:
    assert _key(1.0, 0) != _key(0.0, 0)
    assert _key(1.0, 0) != _key(0.7, 0)
    assert len({_key(1.0, s) for s in (0, 1, 2)}) == 3


def test_gemini_config_uses_temperature() -> None:
    pytest.importorskip("google.genai")
    from loupe.agent.llm import GeminiLLM

    assert GeminiLLM("m", "fake-key").temperature == 0.0
    assert GeminiLLM("m", "fake-key", temperature=1).temperature == 1.0


def test_run_dir_name() -> None:
    assert run_dir_name("agent", temperature=0.0, seed=0, default_seed=0) == "agent"
    assert run_dir_name("agent", temperature=1.0, seed=3, default_seed=0) == "agent_t1_s3"
    assert run_dir_name("agent", temperature=0.0, seed=2, default_seed=0) == "agent_t0_s2"
    assert run_dir_name("agent", temperature=0.5, seed=0) == "agent_t0.5_s0"
    assert run_dir_name("agent", analyzer="medgemma_4b") == "agent"
    assert run_dir_name("agent", analyzer="qwen3vl_8b", option_shift=1) == "agent_qwen3vl_8b_shift1"
