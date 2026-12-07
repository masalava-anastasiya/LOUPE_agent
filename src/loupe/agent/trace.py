"""Write agent traces as JSON and as a human-readable Markdown rendering."""

from __future__ import annotations

import json
import os
from pathlib import Path

from loupe.tools.calllog import json_safe


def write_trace(trace: dict, out_dir: str | Path) -> tuple[Path, Path]:
    """Write <out_dir>/<qid>.json and <qid>.md; returns both paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jpath, mpath = out / f"{trace['qid']}.json", out / f"{trace['qid']}.md"
    jpath.write_text(json.dumps(json_safe(trace), indent=2))
    mpath.write_text(render_markdown(trace, out))
    return jpath, mpath


def local_path(path: str) -> Path:
    """Map a path recorded on another machine to this checkout via its 'outputs/...' suffix."""
    from loupe.config import REPO_ROOT

    i = path.find("outputs/")
    return REPO_ROOT / path[i:] if i >= 0 else Path(path)


def _short(v, n: int = 400) -> str:
    s = v if isinstance(v, str) else json.dumps(json_safe(v))
    return s if len(s) <= n else s[:n] + " …"


def render_markdown(trace: dict, md_dir: Path | None = None) -> str:
    """Readable trace: question, each turn's reasoning text and tool calls with observations, final answer."""
    q, f, c = trace["question"], trace.get("final", {}), trace.get("counts", {})
    lines = [f"# Trace {trace['qid']} ({trace['variant']}, {trace['planner_model']})", "",
             f"**Patient** {trace['patient_id']} · **Slide** {trace['slide_id']}", "",
             f"**Question:** {q['stem']}", ""]
    lines += [f"- {k}) {v}" for k, v in q["options"].items()]
    ev = trace.get("evaluation_only")
    lines += ["", f"**Final answer:** {f.get('answer')} (source: {f.get('source')})"
              + (f" · ground truth {ev['ground_truth']} → " + ("✅ correct" if ev["correct"] else "❌ wrong")
                 if ev else ""),
              ""]
    if f.get("rationale"):
        lines += [f"**Rationale:** {f['rationale']}", ""]
    lines += ["**Evidence:**"] + [f"- {e}" for e in f.get("evidence", [])] + [""]
    lines += [f"**Counts:** {c.get('turns')} turns, {c.get('tool_calls')} tool calls {c.get('by_tool')}, "
              f"{c.get('tool_errors')} tool errors, tokens {trace.get('tokens')}, wall {trace.get('wall_s')} s", "",
              "---", ""]
    steps_by_turn: dict[int, list[dict]] = {}
    for s in trace.get("steps", []):
        steps_by_turn.setdefault(s["turn"], []).append(s)
    router = [s for s in trace.get("steps", []) if s.get("actor") == "router"]
    if router:  # routed variants only (older traces have no router steps, so their rendering is unchanged)
        lines += ["## Phase 1 (router)", ""]
        for s in router:
            mark = " ⚠️" if s.get("error") else ""
            lines.append(f"- **{s['tool']}**{mark} `{_short(s.get('args'), 300)}` ({s.get('latency_s', '?')} s)")
            lines.append(f"  - → {_short(s.get('observation'), 600)}")
        f = trace.get("final", {})
        lines += ["", f"**Rule answer:** {f.get('rule_answer')} · overridden {f.get('overridden')}"
                  + (f" ({f.get('override_reason')})" if f.get("override_reason") else ""), ""]
    for t in trace.get("turns", []):
        lines.append(f"## Turn {t['turn']}{' (forced submit)' if t.get('forced') else ''}")
        if t.get("error"):
            lines += [f"**LLM error:** {t['error']}", ""]
            continue
        if t.get("text"):
            lines += ["", f"> {_short(t['text'], 800)}", ""]
        for call in t.get("calls", []):
            if call["name"] == "submit_answer":
                lines.append(f"- **submit_answer** `{_short(call['args'], 600)}`")
        for s in steps_by_turn.get(t["turn"], []):
            mark = " ⚠️" if s.get("error") else ""
            lines.append(f"- **{s['tool']}**{mark} `{_short(s.get('args'), 300)}` ({s.get('latency_s', '?')} s)")
            lines.append(f"  - → {_short(s.get('observation'), 600)}")
            path = (s.get("detail") or {}).get("path") or (s.get("detail") or {}).get("image_path")
            if path and md_dir is not None and s["tool"] == "get_crop":
                rel = os.path.relpath(local_path(path).resolve(), Path(md_dir).resolve())
                alt = (s.get("observation") or {}).get("image_id") or Path(path).stem
                lines.append(f"  - ![{alt}]({rel})")
        lines.append("")
    return "\n".join(lines)
