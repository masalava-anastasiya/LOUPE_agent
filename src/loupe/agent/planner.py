"""Planner loop: the LLM calls tools until it submits an answer (or a budget forces it to).

Design decision (identical for all agent variants): the planner NEVER receives images. Image
content reaches it only through MedGemma's text answers (analyze_image). This keeps MedGemma the
only vision component, so agent-vs-baseline differences measure the tool pipeline rather than
Gemini's own vision.

Budgets per question: `max_steps` model turns, `max_tool_calls` tool executions,
`max_total_tokens` (prompt + output, summed over turns). When a budget is reached, or on the
last allowed turn, the next turn is forced to call submit_answer only.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

from loupe.agent.llm import LLM, ToolCall, ToolResult
from loupe.agent.tool_schemas import declarations
from loupe.agent.toolbox import AgentToolbox
from loupe.eval.metrics import parse_letter

SYSTEM_PROMPT = """You are a pathology assistant agent helping a clinician answer one multiple-choice question about a head and neck cancer patient's H&E-stained primary tumor resection slide.

You cannot see images yourself. You learn about the slide and the patient only through tools:
{tool_lines}

Policy:
{policy}
- Ground every claim in tool outputs. Only cite findings that a tool output actually stated; never describe image features that no analyze_image answer reported. Prefer evidence from the tools over assumptions about what is typical for this kind of tumor. If the evidence is inconclusive, say so in the rationale and choose the option best supported by what the tools reported.
- You may make several tool calls in the same turn (for example, two analyze_image calls) to save turns.
- Do not repeat the same call with the same arguments.
- Budget: at most {max_steps} model turns and {max_tool_calls} tool calls for this question.
- Finish by calling submit_answer exactly once with the option letter and a short evidence list; each evidence item must cite an image id (e.g. "{evidence_example}") or a record field."""

TOOL_LINES = {
    "open_slide": "- open_slide: open the whole-slide image; returns a tissue grid (cells A1..H8) and registers the image id 'thumbnail'.",
    "get_crop": "- get_crop: zoom into one grid cell at a chosen magnification; returns a new image id.",
    "analyze_image": "- analyze_image: ask the MedGemma pathology vision model a focused question about one image id.",
    "get_patient_record": "- get_patient_record: structured clinical and pathology data (answer-revealing fields are withheld).",
    "classify_crop": "- classify_crop: score one image id against 2-8 explicit candidate descriptions with the CONCH pathology image-text model; returns probabilities.",
}
CONCH_USAGE = "- Use classify_crop to choose between explicit alternatives (for example the answer options, or 'tumor cells invading a nerve' vs 'a nerve without tumor'); it returns probabilities, not explanations."
POLICY_LOCALIZER = """- Start with open_slide, then ask analyze_image about the 'thumbnail' for an overview (where is the tumor, what does it look like at low power).
- Then zoom into the tissue cells most relevant to the question (prefer cells with high tissue fraction; for invasion questions also look at the tumor periphery / invasive front) and ask analyze_image focused questions about each crop. Examine several different regions before concluding: a finding absent in one crop may be present elsewhere."""
POLICY_NO_LOCALIZER = """- Start with open_slide, then ask analyze_image focused questions about the 'thumbnail' (the only image available). Ask several specific questions, one finding at a time."""

TASK_TEMPLATE = """Patient ID: {patient_id}
Slide ID: {slide_id}

Question: {stem}

Options:
{options}

Investigate with the tools, then call submit_answer."""

RECORD_ONLY_SYSTEM = """You are a pathology assistant agent helping a clinician answer one multiple-choice question about a head and neck cancer patient's H&E-stained primary tumor resection slide.

No images are available in this task: you cannot see or analyze the slide. You can only read the patient's structured record through one tool:
- get_patient_record: structured clinical and pathology data (answer-revealing fields are withheld).

Policy:
- Ground every claim in the record. If the record does not settle the question, say so in the rationale and choose the option best supported by the record.
- Do not repeat the same call with the same arguments.
- Budget: at most {max_steps} model turns and {max_tool_calls} tool calls for this question.
- Finish by calling submit_answer exactly once with the option letter and a short evidence list; each evidence item must cite a record field."""

NUDGE = "Continue investigating with the tools, or call submit_answer if you have enough evidence."
FORCE = "Budget reached. Call submit_answer now with the best-supported option and your evidence."


@dataclass
class Limits:
    """Per-question budgets."""

    max_steps: int = 8
    max_tool_calls: int = 16
    max_total_tokens: int = 200_000


def system_prompt(use_localizer: bool, limits: Limits, use_conch: bool = False) -> str:
    """The planner's system prompt for a variant (tool list and policy depend on use_localizer / use_conch).

    With use_conch=False the text is byte-identical to the original agent (cache hits for the original variants).
    """
    names = ["open_slide"] + (["get_crop"] if use_localizer else []) + ["analyze_image"]
    names += (["classify_crop"] if use_conch else []) + ["get_patient_record"]
    policy = POLICY_LOCALIZER if use_localizer else POLICY_NO_LOCALIZER
    if use_conch:
        policy = policy + "\n" + CONCH_USAGE
    return SYSTEM_PROMPT.format(tool_lines="\n".join(TOOL_LINES[n] for n in names),
                                policy=policy,
                                max_steps=limits.max_steps, max_tool_calls=limits.max_tool_calls,
                                evidence_example="C4_20x_896: keratin pearls present" if use_localizer
                                else "thumbnail: tumor occupies most of the section")


def record_only_prompt(limits: Limits) -> str:
    """System prompt of the record_only baseline: record tool only, no images."""
    return RECORD_ONLY_SYSTEM.format(max_steps=limits.max_steps, max_tool_calls=limits.max_tool_calls)


def task_message(q: dict, slide_id: str) -> str:
    """The first user message for a manifest question (no ground truth)."""
    options = "\n".join(f"{k}) {v}" for k, v in q["options"].items())
    return TASK_TEMPLATE.format(patient_id=q["patient_id"], slide_id=slide_id, stem=q["stem"], options=options)


def run_question(q: dict, slide_id: str, llm: LLM, toolbox: AgentToolbox, limits: Limits,
                 use_localizer: bool = True, use_conch: bool = False, system: str | None = None,
                 tools: list[dict] | None = None, variant: str | None = None) -> dict:
    """Run the agent on one question; returns the full trace dict (without ground truth).

    system / tools / variant override the default prompt, declarations and name (used by record_only);
    left at None they are exactly the old ones.
    """
    letters = list(q["options"])
    system = system if system is not None else system_prompt(use_localizer, limits, use_conch)
    first = task_message(q, slide_id)
    session = llm.start(system, tools if tools is not None else declarations(letters, use_localizer, use_conch))
    variant = variant or ("agent_conch" if use_conch else ("agent" if use_localizer else "agent_no_localizer"))
    trace: dict = {"qid": q["qid"], "patient_id": q["patient_id"], "slide_id": slide_id,
                   "variant": variant, "planner_model": llm.model,
                   "question": {"stem": q["stem"], "options": q["options"]}, "system_prompt": system,
                   "task_message": first, "limits": vars(limits), "turns": [], "steps": []}
    counts: Counter = Counter()
    tokens = {"prompt": 0, "output": 0}
    final: dict = {"answer": None, "evidence": [], "rationale": None, "source": "none"}
    text, results, force = first, None, None
    t_start = time.time()
    for turn_no in range(1, limits.max_steps + 1):
        if turn_no == limits.max_steps or counts["tool_calls"] >= limits.max_tool_calls or \
                tokens["prompt"] + tokens["output"] >= limits.max_total_tokens:
            force, text = ["submit_answer"], (FORCE if not text else f"{text}\n\n{FORCE}")
        try:
            turn = session.send(text=text, tool_results=results, force=force)
        except Exception as e:
            counts["llm_errors"] += 1
            trace["turns"].append({"turn": turn_no, "error": f"{type(e).__name__}: {e}"[:500], "forced": bool(force)})
            break
        tokens["prompt"] += turn.prompt_tokens
        tokens["output"] += turn.output_tokens
        trace["turns"].append({"turn": turn_no, "text": turn.text, "calls": [{"name": c.name, "args": c.args}
                               for c in turn.calls], "prompt_tokens": turn.prompt_tokens,
                               "output_tokens": turn.output_tokens, "latency_s": round(turn.latency_s, 3),
                               "cached": turn.cached, "retries": turn.retries, "forced": bool(force)})
        text, results = None, []
        submits = [c for c in turn.calls if c.name == "submit_answer"]
        if submits:
            done, err = _accept_submit(submits[0], letters, final, forced=bool(force))
            if done:
                break
            counts["invalid_submits"] += 1
            results.append(ToolResult("submit_answer", {"error": err}, submits[0].id))
        for call in [c for c in turn.calls if c.name != "submit_answer"]:
            results.append(_run_call(call, toolbox, counts, limits, trace, turn_no))
        if not turn.calls:
            counts["no_call_turns"] += 1
            text = NUDGE
        if force:  # forced turn produced no valid answer: stop
            break
    if final["answer"] is None:  # most recent turn whose text states a parseable option letter
        for t in reversed(trace["turns"]):
            letter = parse_letter(t.get("text") or "", letters)
            if letter:
                final.update(answer=letter, source="text_fallback")
                break
    trace.update(final=final, tokens=tokens, wall_s=round(time.time() - t_start, 2),
                 counts={"turns": len(trace["turns"]), "tool_calls": counts["tool_calls"],
                         "by_tool": {k[5:]: v for k, v in counts.items() if k.startswith("tool:")},
                         "tool_errors": counts["tool_errors"], "invalid_submits": counts["invalid_submits"],
                         "no_call_turns": counts["no_call_turns"], "llm_errors": counts["llm_errors"],
                         "budget_rejected_calls": counts["budget_rejected"]})
    return trace


def _accept_submit(call: ToolCall, letters: list[str], final: dict, forced: bool) -> tuple[bool, str | None]:
    answer = str(call.args.get("answer", "")).strip().upper()
    if answer not in letters:
        return False, f"answer must be one of {letters}"
    ev = call.args.get("evidence") or []
    final.update(answer=answer, evidence=[str(e) for e in ev] if isinstance(ev, list) else [str(ev)],
                 rationale=call.args.get("rationale"), source="forced_submit" if forced else "submit")
    return True, None


def _run_call(call: ToolCall, toolbox: AgentToolbox, counts: Counter, limits: Limits, trace: dict,
              turn_no: int) -> ToolResult:
    if counts["tool_calls"] >= limits.max_tool_calls:
        counts["budget_rejected"] += 1
        obs, rec = {"error": "tool-call budget exhausted; call submit_answer"}, {"tool": call.name, "args": call.args}
    else:
        counts["tool_calls"] += 1
        counts[f"tool:{call.name}"] += 1
        obs, rec = toolbox.execute(call)
        if obs.get("error"):
            counts["tool_errors"] += 1
    trace["steps"].append({"turn": turn_no, **rec, "observation": obs})
    return ToolResult(call.name, obs, call.id)
