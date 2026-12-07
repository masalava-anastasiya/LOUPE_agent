"""Routed agent: a fixed Phase 1 pipeline run by code, then an optional short Gemini review (Phase 2).

Phase 1 (no Gemini; every step is logged in the trace with "actor": "router"):
  1. get_patient_record                      (skipped if use_record: false)
  2. open_slide
  3. findings: ["histologic_type"] for histologic-type questions; stem_types(stem) for invasion questions
  4. screen_slide(f) for each finding        (use_screen: false -> the top-3 tissue cells by tissue fraction)
     use_screen: false + q0_no_screen_proposal: mcq_vote -> for histologic type, the analyzer answers the MCQ on
     each of those crops (VLM-direct prompt, vlm_direct.crop_preamble) instead of the inspect step; the rule's
     proposal is their majority vote (ties -> earliest letter, as VLM-direct)
  5. inspect the top-3 crops of each finding with neutral prompts, with the polarity check for invasion types
                                             (use_zoom: false -> inspect the thumbnail only)
  6. rule decision: histologic type -> the screen's top option (no screen: the MCQ vote, if any); invasion -> per-type present/absent from the
     configured rule family (conch_only | vlm_only | and | or | vote, threshold tau, minimum VLM-present count m),
     then choose_option(decisions, options, asked, cfg)
Phase 2 (planner_mode "gemini"): Gemini gets the task, a compact summary of every Phase 1 observation and the
rule's proposed answer, may make up to max_extra_calls inspect / get_patient_record calls, and must submit with
override_reason when it changes the proposed answer (rejected once; a second time the rule's answer is used).
planner_mode "none" skips Phase 2 and outputs the rule's answer (a fixed CONCH + VLM pipeline, no Gemini calls).
"""

from __future__ import annotations

import json
import time
from collections import Counter

from loupe.agent.llm import LLM, ToolCall, ToolResult
from loupe.agent.planner import Limits, _run_call, task_message
from loupe.agent.tool_schemas import INSPECT, RECORD
from loupe.agent.toolbox import AgentToolbox
from loupe.baselines.conch_direct import TYPES, choose_option, stem_types

RULE_FAMILIES = ("conch_only", "vlm_only", "and", "or", "vote")

ROUTED_SYSTEM = """You are a pathology assistant agent reviewing one multiple-choice question about a head and neck cancer patient's H&E-stained primary tumor resection slide.

You cannot see images yourself. A fixed pipeline has already examined the slide{record_clause}: a CONCH whole-slide screen and focused questions to a pathology vision model about the most relevant crops. Its observations and the answer proposed by its decision rule are given in the task.

Tools:
{tool_lines}

Policy:
- Keep the proposed answer unless the observations clearly contradict it. If you choose a different option, give override_reason citing the specific observations that contradict the proposal.
- Only cite findings that an observation actually stated.
- Budget: at most {max_extra_calls} additional tool calls and {max_turns} model turns.
- Finish by calling submit_answer exactly once with the option letter, a short evidence list (each item citing an image id or a record field), a rationale and, if you change the proposed answer, override_reason."""

ROUTED_TOOL_LINES = {
    "inspect": "- inspect: zoom into one grid cell and ask the pathology vision model one question (optionally the two-wording check for an invasion type); returns its answer and a verdict.",
    "get_patient_record": "- get_patient_record: structured clinical and pathology data (answer-revealing fields are withheld).",
}

ROUTED_TASK = """{task}

Observations from the fixed pipeline:
{summary}

Proposed answer (decision rule {rule_name}): {proposal}

Review the observations, optionally make a few more tool calls, then call submit_answer."""

REJECT = ("Your answer differs from the proposed answer {rule}. Either give override_reason citing the observations "
          "that contradict the proposal, or submit {rule}.")
FORCE = "Budget reached. Call submit_answer now."


def routed_submit(option_letters: list[str]) -> dict:
    """submit_answer for the routed variant: adds override_reason."""
    return {
        "name": "submit_answer",
        "description": "Submit the final answer exactly once, with the evidence it is based on.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {"type": "string", "enum": list(option_letters),
                           "description": "The letter of the single best option."},
                "evidence": {"type": "array", "items": {"type": "string"},
                             "description": "Short items, each citing an image id or a record field."},
                "rationale": {"type": "string", "description": "One or two sentences."},
                "override_reason": {"type": "string",
                                    "description": "Required if answer differs from the proposed answer."},
            },
            "required": ["answer", "evidence"],
        },
    }


def phase2_tools(use_record: bool) -> list[dict]:
    """Investigation tools Gemini may call in Phase 2."""
    return [INSPECT] + ([RECORD] if use_record else [])


def routed_system_prompt(rcfg: dict, use_record: bool) -> str:
    names = [t["name"] for t in phase2_tools(use_record)]
    return ROUTED_SYSTEM.format(record_clause=" and the patient record" if use_record else "",
                                tool_lines="\n".join(ROUTED_TOOL_LINES[n] for n in names),
                                max_extra_calls=rcfg["max_extra_calls"], max_turns=rcfg["max_phase2_turns"])


# ------------------------------------------------------------------ rule
def decide_invasion(conch_score: float | None, verdicts: list[str], rule: dict) -> bool:
    """Present/absent for one invasion type.

    conch_score: the screen's aggregated P(present) score (None without screen); verdicts: inspect verdicts of the
    inspected crops. present_conch = conch_score > tau; present_vlm = (#verdicts == present) >= m.
    conch_only / vlm_only / and / or combine these; without a screen every family falls back to vlm_only.
    vote: +1 per present verdict, -1 per absent verdict, +1/-1 for present_conch; present iff the sum > 0 (m unused).
    """
    family, tau, m = rule["family"], float(rule["tau"]), int(rule["m"])
    if family not in RULE_FAMILIES:
        raise ValueError(f"unknown rule family '{family}'; valid: {RULE_FAMILIES}")
    n_present = sum(v == "present" for v in verdicts)
    present_vlm = n_present >= m
    if conch_score is None:
        return present_vlm
    present_conch = conch_score > tau
    if family == "conch_only":
        return present_conch
    if family == "vlm_only":
        return present_vlm
    if family == "and":
        return present_conch and present_vlm
    if family == "or":
        return present_conch or present_vlm
    return n_present - sum(v == "absent" for v in verdicts) + (1 if present_conch else -1) > 0


def rule_answer(q: dict, phase1: dict, rule: dict, q1_cfg: dict) -> tuple[str | None, dict]:
    """The rule's proposed letter from Phase 1 results (None if it cannot propose one)."""
    if q["question_type"] == "HE_histologic_type":
        screen = phase1["screens"].get("histologic_type")
        if screen:
            return screen["top_option"], {"source": "screen_top_option"}
        votes = [v["parsed"] for v in phase1.get("mcq_votes") or []]
        if votes:
            from loupe.baselines.vlm_direct import majority_vote

            return majority_vote(votes), {"source": "mcq_majority_vote", "votes": votes}
        return None, {"source": "none"}
    decisions = {}
    for t in phase1["findings"]:
        screen = phase1["screens"].get(t)
        verdicts = [x["verdict"] for x in phase1["inspections"].get(t, [])]
        decisions[t] = decide_invasion(screen["aggregated_score"] if screen else None, verdicts, rule)
    return choose_option(decisions, q["options"], phase1["findings"], q1_cfg), {"decisions": decisions}


def rule_name(rule: dict) -> str:
    return f"{rule['family']}(tau={rule['tau']}, m={rule['m']})"


# ------------------------------------------------------------------ phase 1
def findings_for(q: dict, q1_cfg: dict) -> list[str]:
    """Findings to screen: histologic_type for Q0, the asked invasion types for Q1."""
    if q["question_type"] == "HE_histologic_type":
        return ["histologic_type"]
    return [t for t in stem_types(q["stem"], q1_cfg) if t in TYPES]


def run_phase1(q: dict, toolbox: AgentToolbox, rcfg: dict, frozen: dict, q1_cfg: dict, trace: dict,
               counts: Counter) -> dict:
    """Run the fixed pipeline; logs router steps into trace['steps']; returns the Phase 1 results."""
    res: dict = {"record": None, "grid": None, "findings": findings_for(q, q1_cfg), "screens": {},
                 "inspections": {}}

    def call(name: str, args: dict) -> dict:
        obs, rec = toolbox.execute(ToolCall(name, args))
        counts["router_calls"] += 1
        counts[f"router:{name}"] += 1
        counts["router_errors"] += bool(obs.get("error"))
        trace["steps"].append({"turn": 0, "actor": "router", **rec, "observation": obs})
        return obs

    if rcfg["use_record"]:
        res["record"] = call("get_patient_record", {"patient_id": toolbox.patient_id})
    opened = call("open_slide", {"slide_id": toolbox.slide_id})
    res["grid"] = opened.get("grid")
    frac = (opened.get("grid") or {}).get("tissue_cells") or {}
    n = rcfg["n_inspect"]
    for f in res["findings"]:
        mag = frozen["q0_magnification"] if f == "histologic_type" else frozen["q1_magnification"]
        if rcfg["use_screen"]:
            s = call("screen_slide", {"finding": f})
            if not s.get("error"):
                res["screens"][f] = s
            targets = [(c["cell_id"], c["magnification"]) for c in s.get("top_crops", [])][:n]
        else:
            targets = [(c, mag) for c in sorted(frac, key=lambda c: (-frac[c], c))[:n]]
        if not rcfg["use_zoom"]:
            targets = [("thumbnail", 1)]
        if f == "histologic_type" and not rcfg["use_screen"] and rcfg.get("q0_no_screen_proposal") == "mcq_vote":
            res["mcq_votes"] = [mcq_crop(q, toolbox, cell, m, rcfg, trace, counts) for cell, m in targets]
            res["inspections"][f] = []
            continue
        question = inspect_question(q, f, res["screens"].get(f), rcfg)
        out = []
        for cell, m in targets:
            args = {"cell_id": cell, "magnification": m, "question": question}
            if f != "histologic_type":
                args["finding"] = f
            obs = call("inspect", args)
            if not obs.get("error"):
                out.append(obs)
        res["inspections"][f] = out
    return res


def mcq_crop(q: dict, toolbox: AgentToolbox, cell: str, mag: float, rcfg: dict, trace: dict,
             counts: Counter) -> dict:
    """Router-only step (no Gemini tool): the analyzer answers the MCQ on one crop; logged as tool 'mcq_crop'."""
    from loupe.baselines.vlm_direct import crop_prompt, parse_answer

    prompt = crop_prompt(q, mag, rcfg["mcq_preamble"])
    if cell == "thumbnail":
        opened = toolbox.loc.open_slide(toolbox.slide_id)
        image_id, path, err = "thumbnail", opened.get("thumbnail_path"), opened.get("error")
    else:
        crop = toolbox.loc.get_crop(toolbox.slide_id, cell, magnification=mag)
        image_id, path, err = crop.get("crop_id"), crop.get("path"), crop.get("error")
    out = {"error": err} if err else toolbox.analyzer.analyze(path, prompt)
    if path and not err:
        toolbox.images[image_id] = path
    obs = {"image_id": image_id, "error": out["error"]} if "error" in out else \
        {"image_id": image_id, "answer": out["answer"], "parsed": parse_answer(out["answer"], list(q["options"]))}
    counts["router_calls"] += 1
    counts["router:mcq_crop"] += 1
    counts["router_errors"] += "error" in obs
    trace["steps"].append({"turn": 0, "actor": "router", "tool": "mcq_crop",
                           "args": {"cell_id": cell, "magnification": mag}, "observation": obs,
                           "detail": {"prompt": prompt, "image_path": path, "analyzer": out}})
    return {"image_id": image_id, "parsed": obs.get("parsed"), "answer": obs.get("answer"), "error": obs.get("error")}


def inspect_question(q: dict, finding: str, screen: dict | None, rcfg: dict) -> str:
    """Phase 1 inspect question (histologic type: is the field consistent with the screen's top option)."""
    if finding != "histologic_type":
        return rcfg["q1_inspect_question"].format(finding=finding)
    if screen:
        return rcfg["q0_inspect_question"].format(option=q["options"][screen["top_option"]])
    return rcfg["q0_inspect_question_no_screen"].format(
        options="; ".join(f"{k}) {v}" for k, v in q["options"].items()))


def routed_config(raw: dict, variant: str) -> dict:
    """agent.routed merged with the variant's preset (agent.routed_presets)."""
    presets = raw["agent"]["routed_presets"]
    if variant not in presets:
        raise ValueError(f"unknown routed variant '{variant}'; presets: {sorted(presets)}")
    rc = {**raw["agent"]["routed"], **presets[variant]}
    rc.setdefault("mcq_preamble", raw.get("vlm_direct", {}).get("crop_preamble"))
    return rc


def load_rule(rcfg: dict, repo_root) -> tuple[dict, str]:
    """The frozen rule (rule_file, if it exists) or the config default; returns (rule, source)."""
    import yaml

    f = repo_root / rcfg["rule_file"] if rcfg.get("rule_file") else None
    if f is not None and f.exists():
        return dict(yaml.safe_load(f.read_text())["rule"]), str(rcfg["rule_file"])
    return dict(rcfg["rule"]), "config default"


def build_toolbox(q: dict, slide_id: str, rr, loc, analyzer, conch, rcfg: dict, screen_cfg: dict) -> AgentToolbox:
    """The routed variants' toolbox: neutral prompts, screen_slide + inspect, the question's options."""
    from loupe.agent.tool_schemas import SCREEN_SLIDE

    return AgentToolbox(rr, loc, analyzer, q["patient_id"], slide_id, conch=conch,
                        prompt_mode=rcfg["analyzer_prompt_mode"], extra_tools=[SCREEN_SLIDE, INSPECT], question=q,
                        screen_cfg=screen_cfg)


def rule_grid(grid: dict) -> list[dict]:
    """configs/router_grid.yaml -> rules in enumeration order (family, then tau, then m)."""
    return [{"family": f, "tau": t, "m": m} for f in grid["families"] for t in grid["tau"] for m in grid["m"]]


def summarize_phase1(phase1: dict, max_answer_chars: int = 300) -> str:
    """Compact text summary of every Phase 1 observation for the Phase 2 prompt."""
    lines = []
    rec = phase1.get("record")
    if rec and not rec.get("error"):
        compact = {k: v for k, v in rec.items() if k in ("demographics", "pathology", "withheld_fields")}
        lines.append(f"- Patient record: {json.dumps(compact, separators=(',', ':'))}")
    grid = phase1.get("grid") or {}
    lines.append(f"- Slide grid {grid.get('rows')}x{grid.get('cols')}, {len(grid.get('tissue_cells') or {})} tissue cells.")
    for f in phase1["findings"]:
        s = phase1["screens"].get(f)
        if s and f == "histologic_type":
            lines.append(f"- CONCH screen (histologic type): option scores {s['option_scores']}, top option "
                         f"{s['top_option']}.")
        elif s:
            lines.append(f"- CONCH screen ({f}): aggregated P(present) {s['aggregated_score']} (rule {s['rule']}, "
                         f"threshold {s['threshold']}) -> {s['decision']}.")
        if f == "histologic_type" and phase1.get("mcq_votes"):
            for v in phase1["mcq_votes"]:
                ans = (v.get("answer") or v.get("error") or "").replace("\n", " ")[:max_answer_chars]
                lines.append(f"- multiple-choice answer on {v['image_id']}: parsed {v['parsed']}. Answer: {ans}")
        for x in phase1["inspections"].get(f, []):
            ans = (x.get("positive_answer") or x.get("answer") or "").replace("\n", " ")[:max_answer_chars]
            pol = f" (positive {x['positive_verdict']}, negative {x['negative_verdict']})" if "positive_verdict" in x \
                else ""
            lines.append(f"- inspect {x['image_id']} [{f}]: verdict {x.get('verdict')}{pol}. Answer: {ans}")
    return "\n".join(lines)


# ------------------------------------------------------------------ full question
def run_routed(q: dict, slide_id: str, llm: LLM | None, toolbox: AgentToolbox, rcfg: dict, frozen: dict,
               q1_cfg: dict, rule: dict, variant: str = "agent_routed") -> dict:
    """Phase 1 + (if llm is not None) Phase 2 for one question; returns a trace compatible with run_question's."""
    letters = list(q["options"])
    use_record = rcfg["use_record"]
    system = routed_system_prompt(rcfg, use_record)
    limits = Limits(rcfg["max_phase2_turns"], rcfg["max_extra_calls"], rcfg.get("max_total_tokens", 200_000))
    trace: dict = {"qid": q["qid"], "patient_id": q["patient_id"], "slide_id": slide_id, "variant": variant,
                   "planner_model": llm.model if llm else "none", "question": {"stem": q["stem"],
                                                                               "options": q["options"]},
                   "system_prompt": system if llm else None, "task_message": None, "limits": vars(limits),
                   "routing": {k: rcfg[k] for k in ("use_record", "use_screen", "use_zoom", "n_inspect",
                                                    "max_extra_calls")} | {"rule": rule},
                   "turns": [], "steps": []}
    counts: Counter = Counter()
    tokens = {"prompt": 0, "output": 0}
    t_start = time.time()
    phase1 = run_phase1(q, toolbox, rcfg, frozen, q1_cfg, trace, counts)
    proposal, rule_detail = rule_answer(q, phase1, rule, q1_cfg)
    summary = summarize_phase1(phase1)
    final: dict = {"answer": proposal, "evidence": [], "rationale": None, "source": "rule",
                   "rule_answer": proposal, "rule_detail": rule_detail, "overridden": False, "override_reason": None}
    if llm is not None:
        first = ROUTED_TASK.format(task=task_message(q, slide_id), summary=summary, rule_name=rule_name(rule),
                                   proposal=f"{proposal}) {q['options'][proposal]}" if proposal else
                                   "none (the rule could not decide)")
        trace["task_message"] = first
        _phase2(q, llm, toolbox, letters, system, first, limits, use_record, final, trace, counts, tokens)
    trace["phase1_summary"] = summary
    trace.update(final=final, tokens=tokens, wall_s=round(time.time() - t_start, 2),
                 counts={"turns": len(trace["turns"]), "tool_calls": counts["tool_calls"],
                         "by_tool": {k[5:]: v for k, v in counts.items() if k.startswith("tool:")},
                         "router_calls": counts["router_calls"],
                         "router_by_tool": {k[7:]: v for k, v in counts.items() if k.startswith("router:")},
                         "router_errors": counts["router_errors"], "gemini_requests": counts["gemini_requests"],
                         "tool_errors": counts["tool_errors"], "invalid_submits": counts["invalid_submits"],
                         "no_call_turns": counts["no_call_turns"], "llm_errors": counts["llm_errors"],
                         "budget_rejected_calls": counts["budget_rejected"]})
    return trace


def _phase2(q, llm, toolbox, letters, system, first, limits, use_record, final, trace, counts, tokens) -> None:
    allowed = {t["name"] for t in phase2_tools(use_record)}
    session = llm.start(system, phase2_tools(use_record) + [routed_submit(letters)])
    proposal = final["rule_answer"]
    text, results, force, rejected = first, None, None, False
    for turn_no in range(1, limits.max_steps + 1):
        if turn_no == limits.max_steps or counts["tool_calls"] >= limits.max_tool_calls or \
                tokens["prompt"] + tokens["output"] >= limits.max_total_tokens:
            force, text = ["submit_answer"], (FORCE if not text else f"{text}\n\n{FORCE}")
        try:
            counts["gemini_requests"] += 1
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
        text, results, rejected_now = None, [], False
        submits = [c for c in turn.calls if c.name == "submit_answer"]
        if submits:
            c = submits[0]
            ans = str(c.args.get("answer", "")).strip().upper()
            reason = str(c.args.get("override_reason") or "").strip()
            if ans not in letters:
                counts["invalid_submits"] += 1
                results.append(ToolResult("submit_answer", {"error": f"answer must be one of {letters}"}, c.id))
            elif proposal and ans != proposal and not reason:
                counts["invalid_submits"] += 1
                if rejected:  # second unjustified override: keep the rule's answer
                    final.update(source="rule_fallback", rationale=c.args.get("rationale"))
                    return
                rejected = rejected_now = True
                results.append(ToolResult("submit_answer", {"error": REJECT.format(rule=proposal)}, c.id))
            else:
                ev = c.args.get("evidence") or []
                final.update(answer=ans, evidence=[str(e) for e in ev] if isinstance(ev, list) else [str(ev)],
                             rationale=c.args.get("rationale"), override_reason=reason or None,
                             overridden=bool(proposal) and ans != proposal,
                             source="forced_submit" if force else "submit")
                return
        for call in [c for c in turn.calls if c.name != "submit_answer"]:
            if call.name not in allowed:
                obs = {"error": f"unknown tool '{call.name}'; available: {sorted(allowed)}"}
                counts["tool_errors"] += 1
                trace["steps"].append({"turn": turn_no, "tool": call.name, "args": call.args, "observation": obs,
                                       "error": obs["error"]})
                results.append(ToolResult(call.name, obs, call.id))
            else:
                results.append(_run_call(call, toolbox, counts, limits, trace, turn_no))
        if not turn.calls:
            counts["no_call_turns"] += 1
            text = "Call submit_answer, or make one of the allowed tool calls."
        if force and not rejected_now:  # forced turn without an accepted answer (a first rejection gets one more turn)
            break
    if final["source"] == "rule":  # Phase 2 ended without an accepted submit: keep the rule's answer
        final["source"] = "rule_fallback" if proposal is not None else "none"
