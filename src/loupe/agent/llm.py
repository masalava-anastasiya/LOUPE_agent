"""LLM session interface for the planner, with a Gemini implementation and a scripted fake.

The planner talks to an `LLMSession`: `send(text=..., tool_results=..., force=...)` returns an
`LLMTurn` (text, tool calls, token usage). GeminiSession keeps the full `contents` history
(including thought signatures, which Gemini 3 models require to be sent back), disables
automatic function calling, retries 5xx / 429 / timeouts with exponential backoff, and caches
each request/response pair on disk (keyed by the full request) so reruns are free and
deterministic.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)


@dataclass
class ToolCall:
    """One function call requested by the model."""

    name: str
    args: dict[str, Any]
    id: str | None = None


@dataclass
class ToolResult:
    """Our response to one ToolCall."""

    name: str
    response: dict[str, Any]
    id: str | None = None


@dataclass
class LLMTurn:
    """One model response."""

    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    cached: bool = False
    retries: int = 0


class LLMSession(Protocol):
    """A multi-turn conversation with tool use."""

    def send(self, text: str | None = None, tool_results: list[ToolResult] | None = None,
             force: list[str] | None = None) -> LLMTurn: ...


class LLM(Protocol):
    """Factory for sessions."""

    model: str

    def start(self, system: str, tools: list[dict]) -> LLMSession: ...


# ------------------------------------------------------------------ Gemini
class GeminiLLM:
    """Gemini via google-genai, seeded, cached, with retries (temperature 0 unless configured).

    `temperature` comes from `models.planner_temperature` (default 0.0). It enters the cache key only when
    it is not 0.0, so caches written before the setting existed still hit at the default.
    """

    def __init__(self, model: str, api_key: str, timeout_s: int = 60, seed: int = 0,
                 cache_dir: str | Path | None = "cache/planner", max_retries: int = 5,
                 temperature: float = 0.0) -> None:
        from google import genai
        from google.genai import types

        self.model, self.seed, self.max_retries = model, seed, max_retries
        self.temperature = float(temperature)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_s * 1000))

    def start(self, system: str, tools: list[dict]) -> GeminiSession:
        return GeminiSession(self, system, tools)


class GeminiSession:
    """One conversation; see module docstring."""

    def __init__(self, llm: GeminiLLM, system: str, tools: list[dict]) -> None:
        self.llm, self.system, self.tools = llm, system, tools
        self.contents: list[Any] = []

    def send(self, text: str | None = None, tool_results: list[ToolResult] | None = None,
             force: list[str] | None = None) -> LLMTurn:
        from google.genai import types

        parts = [types.Part.from_function_response(name=r.name, response=r.response) for r in tool_results or []]
        if text:
            parts.append(types.Part(text=text))
        self.contents.append(types.Content(role="user", parts=parts))
        mode = types.FunctionCallingConfig(mode="ANY", allowed_function_names=force) if force else \
            types.FunctionCallingConfig(mode="AUTO")
        config = types.GenerateContentConfig(
            system_instruction=self.system, temperature=self.llm.temperature, seed=self.llm.seed,
            tools=[types.Tool(function_declarations=self.tools)],
            tool_config=types.ToolConfig(function_calling_config=mode),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        resp, latency, cached, retries = self._generate(config, force)
        cand = resp.candidates[0] if resp.candidates else None
        content = cand.content if cand and cand.content else types.Content(role="model", parts=[])
        self.contents.append(content)
        calls = [ToolCall(p.function_call.name, dict(p.function_call.args or {}), p.function_call.id)
                 for p in content.parts or [] if p.function_call]
        texts = [p.text for p in content.parts or [] if p.text and not p.thought]
        u = resp.usage_metadata
        return LLMTurn(text="\n".join(texts), calls=calls,
                       prompt_tokens=(u.prompt_token_count or 0) if u else 0,
                       output_tokens=((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0,
                       latency_s=latency, cached=cached, retries=retries)

    def _cache_key(self, force: list[str] | None) -> str:
        payload = {"model": self.llm.model, "seed": self.llm.seed, "system": self.system, "tools": self.tools,
                   "force": force, "contents": [c.model_dump(mode="json", exclude_none=True) for c in self.contents]}
        if self.llm.temperature != 0.0:  # only non-default temperatures enter the key (old caches stay valid)
            payload["temperature"] = self.llm.temperature
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def _generate(self, config, force: list[str] | None):
        from google.genai import errors, types

        key = self._cache_key(force)
        cfile = self.llm.cache_dir / f"{key}.json" if self.llm.cache_dir else None
        if cfile and cfile.exists():
            return types.GenerateContentResponse.model_validate(json.loads(cfile.read_text())), 0.0, True, 0
        for attempt in range(self.llm.max_retries + 1):
            t0 = time.time()
            try:
                resp = self.llm.client.models.generate_content(model=self.llm.model, contents=self.contents,
                                                               config=config)
                latency = time.time() - t0
                break
            except Exception as e:  # retry transient failures only
                transient = isinstance(e, errors.ServerError) or \
                    (isinstance(e, errors.ClientError) and getattr(e, "code", None) == 429) or \
                    "timeout" in type(e).__name__.lower()
                if not transient or attempt == self.llm.max_retries:
                    raise
                wait = min(2 ** (attempt + 1), 60)
                logger.warning("planner call failed (%s); retry %d in %ds", str(e)[:120], attempt + 1, wait)
                time.sleep(wait)
        if cfile:
            cfile.parent.mkdir(parents=True, exist_ok=True)
            cfile.write_text(json.dumps(resp.model_dump(mode="json", exclude_none=True)))
        return resp, latency, False, attempt


# ------------------------------------------------------------------ scripted fake (tests)
class ScriptedLLM:
    """Replays a fixed list of LLMTurns (one per send); records what it was sent."""

    model = "scripted"

    def __init__(self, turns: list[LLMTurn]) -> None:
        self.turns = list(turns)
        self.sent: list[dict] = []

    def start(self, system: str, tools: list[dict]) -> ScriptedLLM:
        self.system, self.tools = system, tools
        return self

    def send(self, text: str | None = None, tool_results: list[ToolResult] | None = None,
             force: list[str] | None = None) -> LLMTurn:
        self.sent.append({"text": text, "tool_results": tool_results, "force": force})
        return self.turns.pop(0) if self.turns else LLMTurn(text="(script exhausted)")


class MockPlannerLLM:
    """Rule-based fake planner for `--mock` runs (no network): investigates once, then submits.

    First turn: open_slide + get_patient_record (if offered) with the ids parsed from the task message.
    Next turn: submit_answer with the proposed answer from a routed task message ("Proposed answer ...: X)"),
    else the first option letter. Deterministic; records what it was sent.
    """

    model = "mock-planner"

    def __init__(self) -> None:
        self.sent: list[dict] = []

    def start(self, system: str, tools: list[dict]) -> MockPlannerLLM:
        import re

        s = MockPlannerLLM()
        s.system, s.tools, s.sent, s._re = system, tools, self.sent, re
        s._ids: dict = {}
        s._turn = 0
        return s

    def send(self, text: str | None = None, tool_results: list[ToolResult] | None = None,
             force: list[str] | None = None) -> LLMTurn:
        self.sent.append({"text": text, "tool_results": tool_results, "force": force})
        names = {t["name"] for t in self.tools}
        if text and not self._ids:
            pid = self._re.search(r"Patient ID: (\S+)", text)
            sid = self._re.search(r"Slide ID: (\S+)", text)
            prop = self._re.search(r"Proposed answer[^:]*: ([A-Z])\)", text)
            self._ids = {"patient_id": pid.group(1) if pid else "", "slide_id": sid.group(1) if sid else "",
                         "proposal": prop.group(1) if prop else None}
        self._turn += 1
        if self._turn == 1 and not force:
            calls = []
            if "open_slide" in names:
                calls.append(ToolCall("open_slide", {"slide_id": self._ids.get("slide_id", "")}))
            if "get_patient_record" in names:
                calls.append(ToolCall("get_patient_record", {"patient_id": self._ids.get("patient_id", "")}))
            if calls:
                return LLMTurn(text="Investigating.", calls=calls, prompt_tokens=10, output_tokens=5)
        submit = next(t for t in self.tools if t["name"] == "submit_answer")
        letters = submit["parameters"]["properties"]["answer"]["enum"]
        answer = self._ids.get("proposal") or letters[0]
        return LLMTurn(text="Submitting.", calls=[ToolCall("submit_answer", {
            "answer": answer, "evidence": ["thumbnail: mock"], "rationale": "mock planner"})],
            prompt_tokens=10, output_tokens=5)
