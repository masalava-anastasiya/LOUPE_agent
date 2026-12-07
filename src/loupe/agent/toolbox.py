"""Executes the planner's tool calls against the real tools for ONE question.

Responsibilities:
- validate arguments (required keys, types, unknown keys, this question's patient/slide only);
- keep a registry of image ids -> files ('thumbnail', crop ids) so the planner never handles paths;
- return compact, path-free observations to the planner, and full records for the trace;
- turn every failure into {"error": ...} (counted), never an exception.
"""

from __future__ import annotations

import time
from typing import Any

from loupe.agent import analyzer_prompts as ap
from loupe.agent.llm import ToolCall
from loupe.agent.tool_schemas import declarations
from loupe.baselines import conch_direct

ANALYZER_SUFFIX = "\n\nAnswer concisely in at most three sentences."


class AgentToolbox:
    """Tool executor bound to one question's patient and slide."""

    def __init__(self, record_retriever, localizer, analyzer, patient_id: str, slide_id: str,
                 use_localizer: bool = True, conch=None, prompt_mode: str = "legacy",
                 prompts: dict | None = None, extra_tools: list[dict] | None = None, question: dict | None = None,
                 screen_cfg: dict | None = None, only_tools: list[str] | None = None) -> None:
        """extra_tools: declarations added for new variants (screen_slide, inspect); question: the manifest
        question (options for screen_slide); screen_cfg: {"prompts": conch_prompts.yaml, "frozen": conch_direct
        block of conch_frozen.yaml}; only_tools: keep only these tool names (record_only). With the defaults the
        toolbox is exactly the original one."""
        self.rr, self.loc, self.analyzer, self.conch = record_retriever, localizer, analyzer, conch
        self.patient_id, self.slide_id, self.use_localizer = patient_id, slide_id, use_localizer
        if prompt_mode not in ap.PROMPT_MODES:
            raise ValueError(f"prompt_mode must be one of {ap.PROMPT_MODES}")
        self.prompt_mode = prompt_mode
        self.prompts = prompts if prompts is not None else (ap.load_prompts() if prompt_mode == "neutral" else {})
        self.images: dict[str, str] = {}
        self.schemas = {d["name"]: d for d in declarations(["A"], use_localizer, use_conch=conch is not None)}
        for d in extra_tools or []:
            self.schemas[d["name"]] = d
        if only_tools is not None:
            self.schemas = {k: v for k, v in self.schemas.items() if k in set(only_tools) | {"submit_answer"}}
        self.question, self.screen_cfg = question, screen_cfg

    def execute(self, call: ToolCall) -> tuple[dict, dict]:
        """Run one call -> (observation for the planner, full record for the trace)."""
        t0 = time.time()
        err = self._validate(call)
        if err:
            obs, full = {"error": err}, {}
        else:
            obs, full = getattr(self, f"_{call.name}")(**call.args)
        rec = {"tool": call.name, "args": call.args, "observation": obs, "detail": full,
               "error": obs.get("error"), "latency_s": round(time.time() - t0, 3)}
        return obs, rec

    # ---------------- validation
    def _validate(self, call: ToolCall) -> str | None:
        if call.name not in self.schemas or call.name == "submit_answer":
            return f"unknown tool '{call.name}'; available: {[n for n in self.schemas if n != 'submit_answer']}"
        params = self.schemas[call.name]["parameters"]
        props, required = params["properties"], params.get("required", [])
        missing = [k for k in required if k not in call.args]
        unknown = [k for k in call.args if k not in props]
        if missing or unknown:
            return f"bad arguments for {call.name}: missing {missing}, unknown {unknown}; expected {list(props)}"
        for k, v in call.args.items():
            want = props[k]["type"]
            ok = {"string": isinstance(v, str), "number": isinstance(v, int | float) and not isinstance(v, bool),
                  "array": isinstance(v, list)}.get(want, True)
            if not ok:
                return f"argument '{k}' of {call.name} must be a {want}, got {type(v).__name__}"
            if "enum" in props[k] and v not in props[k]["enum"]:  # (no top-level enums in the original tools)
                return f"argument '{k}' of {call.name} must be one of {props[k]['enum']}, got {v!r}"
        if "patient_id" in call.args and str(call.args["patient_id"]).lstrip("0") != self.patient_id.lstrip("0"):
            return f"only patient '{self.patient_id}' is available in this task"
        if "slide_id" in call.args and call.args["slide_id"] != self.slide_id:
            return f"only slide '{self.slide_id}' is available in this task"
        return None

    # ---------------- tools
    def _get_patient_record(self, patient_id: str, fields: list[str] | None = None) -> tuple[dict, dict]:
        out = self.rr.get_patient_record(patient_id, fields or ["all"])
        return out, {}

    def _open_slide(self, slide_id: str) -> tuple[dict, dict]:
        out = self.loc.open_slide(slide_id)
        if "error" in out:
            return {"error": out["error"]}, out
        self.images["thumbnail"] = out["thumbnail_path"]
        g = out["grid"]
        obs = {"slide_id": slide_id, "level0_size_px": out["level0_size"], "mpp": out["mpp"],
               "native_magnification": out["native_magnification"],
               "grid": {"rows": g["rows"], "cols": g["cols"], "tissue_cells": g["tissue_fraction"]},
               "available_image_ids": sorted(self.images)}
        return obs, out

    def _get_crop(self, slide_id: str, cell_id: str, magnification: float | None = None) -> tuple[dict, dict]:
        if "thumbnail" not in self.images:
            return {"error": "call open_slide first"}, {}
        out = self.loc.get_crop(slide_id, cell_id, magnification=magnification)
        if "error" in out:
            return {"error": out["error"]}, out
        self.images[out["crop_id"]] = out["path"]
        obs = {"image_id": out["crop_id"], "cell_id": out["cell_id"],
               "effective_magnification": out["effective_magnification"],
               "field_of_view_um": out["field_of_view_um"], "cell_tissue_fraction": out["cell_tissue_fraction"]}
        return obs, out

    def _analyze_image(self, image_id: str, question: str) -> tuple[dict, dict]:
        path = self.images.get(image_id)
        if path is None:
            return {"error": f"unknown image_id '{image_id}'; available: {sorted(self.images)}"}, {}
        if self.prompt_mode == "neutral":
            obs, detail = ap.ask(self.analyzer, path, question, self.prompts)
            if "error" in obs:
                return obs, detail
            return {"image_id": image_id, **obs}, {**detail, "image_path": path}
        out = self.analyzer.analyze(path, question + ANALYZER_SUFFIX)
        if "error" in out:
            return {"error": out["error"]}, out
        return {"image_id": image_id, "answer": out["answer"]}, {**out, "image_path": path}

    def _classify_crop(self, image_id: str, candidates: list) -> tuple[dict, dict]:
        path = self.images.get(image_id)
        if path is None:
            return {"error": f"unknown image_id '{image_id}'; available: {sorted(self.images)}"}, {}
        cands = [c.strip() for c in candidates if isinstance(c, str) and c.strip()]
        if len(cands) != len(candidates) or len(set(cands)) != len(cands):
            return {"error": "candidates must be distinct non-empty strings"}, {}
        if not 2 <= len(cands) <= 8:
            return {"error": f"give 2 to 8 candidates (got {len(cands)})"}, {}
        res = self.conch.classify([path], cands)[0]
        scores = {c: round(float(p), 3) for c, p in res["probs"].items()}
        return {"image_id": image_id, "scores": scores, "top": res["top"]}, {**res, "image_path": path}

    def _screen_slide(self, finding: str) -> tuple[dict, dict]:
        if self.conch is None or self.screen_cfg is None:
            return {"error": "screen_slide is not configured for this variant"}, {}
        if finding == "histologic_type" and not (self.question or {}).get("options"):
            return {"error": "screen_slide(histologic_type) needs the question's options"}, {}
        try:
            res = conch_direct.screen(self.slide_id, (self.question or {}).get("options", {}), finding, self.loc,
                                      self.conch, self.screen_cfg["prompts"], self.screen_cfg["frozen"])
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}, {}
        for c in res["crops"]:  # every screened crop becomes a usable image id
            self.images[c["image_id"]] = c["path"]
        top = [{k: (round(v, 3) if k == "score" else v) for k, v in c.items() if k != "path"} for c in res["top_crops"]]
        if finding == "histologic_type":
            obs = {"finding": finding, "option_scores": {k: round(v, 3) for k, v in res["option_scores"].items()},
                   "top_option": res["top_option"], "top_crops": top}
        else:
            obs = {"finding": finding,
                   "p_present_per_crop": {c["image_id"]: round(c["score"], 3) for c in res["crops"]},
                   "aggregated_score": round(res["aggregated_score"], 3), "rule": res["rule"],
                   "threshold": res["threshold"], "decision": res["decision"], "top_crops": top}
        return obs, res

    def _inspect(self, cell_id: str, magnification: float, question: str,
                 finding: str | None = None) -> tuple[dict, dict]:
        """Crop + analyzer question in one tool call; the prompt follows self.prompt_mode."""
        if cell_id.strip().lower() == "thumbnail":
            if "thumbnail" not in self.images:
                opened = self.loc.open_slide(self.slide_id)
                if "error" in opened:
                    return {"error": opened["error"]}, opened
                self.images["thumbnail"] = opened["thumbnail_path"]
            image_id, path, eff, crop = "thumbnail", self.images["thumbnail"], None, {}
        else:
            crop = self.loc.get_crop(self.slide_id, cell_id, magnification=magnification)
            if "error" in crop:
                return {"error": crop["error"]}, crop
            image_id, path, eff = crop["crop_id"], crop["path"], crop["effective_magnification"]
            self.images[image_id] = path
        if self.prompt_mode == "neutral" or finding is not None:
            fields, detail = ap.ask(self.analyzer, path, question, self.prompts or ap.load_prompts(), finding)
        else:
            out = self.analyzer.analyze(path, question + ANALYZER_SUFFIX)
            fields = {"error": out["error"]} if "error" in out else {"answer": out["answer"], "verdict": None}
            detail = out
        if "error" in fields:
            return {"error": fields["error"], "image_id": image_id}, {"crop": crop, "analyzer": detail}
        obs = {"image_id": image_id, "effective_magnification": eff, **fields}
        return obs, {"crop": crop, "analyzer": detail, "image_path": path}

    def _submit_answer(self, **kwargs: Any) -> tuple[dict, dict]:  # never executed (handled by planner)
        return {"error": "submit_answer is handled by the planner"}, {}
