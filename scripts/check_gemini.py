"""Verify Gemini API access: list models, one text call, one function-calling call.

Requires GEMINI_API_KEY in the environment (or .env). Raw requests/responses are written
to outputs/checks/gemini_check.json.

Usage: python scripts/check_gemini.py [--config ...] [--models m1 m2 ...]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from loupe.config import load_config, set_seed

logger = logging.getLogger("check_gemini")


def add(a: float, b: float) -> float:
    """Dummy tool: add two numbers."""
    return a + b


ADD_DECL = {
    "name": "add",
    "description": "Add two numbers and return the sum.",
    "parameters": {
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
    },
}


def text_call(client, model: str) -> dict:
    """One short text generation; returns text + latency."""
    t0 = time.time()
    r = client.models.generate_content(model=model, contents="Reply with exactly the word: ready")
    return {"ok": True, "text": r.text, "latency_s": round(time.time() - t0, 2)}


def tool_call(client, model: str) -> dict:
    """Ask the model to use `add`; execute it and send the result back."""
    from google.genai import types

    tools = [types.Tool(function_declarations=[ADD_DECL])]
    cfg = types.GenerateContentConfig(
        tools=tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    prompt = "What is 17 + 25? Use the add tool."
    contents = [types.Content(role="user", parts=[types.Part(text=prompt)])]
    t0 = time.time()
    r1 = client.models.generate_content(model=model, contents=contents, config=cfg)
    calls = r1.function_calls or []
    if not calls:
        return {"ok": False, "reason": "no function call returned", "text": r1.text}
    fc = calls[0]
    result = add(**fc.args)
    contents.append(r1.candidates[0].content)
    contents.append(types.Content(role="user", parts=[
        types.Part.from_function_response(name=fc.name, response={"result": result})]))
    r2 = client.models.generate_content(model=model, contents=contents, config=cfg)
    return {"ok": True, "call": {"name": fc.name, "args": dict(fc.args)}, "tool_result": result,
            "final_text": r2.text, "latency_s": round(time.time() - t0, 2)}


def try_model(client, model: str) -> dict:
    """Run text + tool checks for one model, capturing errors verbatim."""
    out: dict = {"model": model}
    for name, fn in [("text", text_call), ("tool", tool_call)]:
        try:
            out[name] = fn(client, model)
        except Exception as e:  # record exact error (rate limit, 404, auth...)
            out[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:1000]}
        logger.info("%s %s -> %s", model, name, out[name])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="max models to try from --models")
    ap.add_argument("--models", nargs="*", default=None,
                    help="model names to try (default: planner_model from config)")
    ap.add_argument("--timeout-s", type=int, default=60, help="per-request HTTP timeout (seconds)")
    ap.add_argument("--out", default="outputs/checks/gemini_check.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    set_seed(args.seed if args.seed is not None else cfg.seed)
    if not cfg.gemini_api_key:
        logger.error("GEMINI_API_KEY is not set (env or .env). Blocked.")
        sys.exit(2)

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=cfg.gemini_api_key,
                          http_options=types.HttpOptions(timeout=args.timeout_s * 1000))
    available = [m.name for m in client.models.list()
                 if "generateContent" in (getattr(m, "supported_actions", None) or [])]
    logger.info("models supporting generateContent (%d): %s", len(available), available)
    models = (args.models or [cfg.planner_model])[: args.limit]
    report = {"available_generateContent": available, "results": [try_model(client, m) for m in models]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, default=str))
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
