"""Build the tools from the project config (shared by scripts, baselines and the agent)."""

from __future__ import annotations

import json

import yaml

from loupe.config import REPO_ROOT, Config
from loupe.data.hancock import load_records
from loupe.tools.calllog import CallLog
from loupe.tools.image_analyzer import MockAnalyzer, VLMAnalyzer
from loupe.tools.image_localizer import ImageLocalizer
from loupe.tools.record_retriever import RecordRetriever


def call_log(cfg: Config) -> CallLog:
    """The shared JSONL tool-call log."""
    return CallLog(cfg.paths.get("tool_log"))


def build_record_retriever(cfg: Config, log: CallLog | None = None, humanize: bool | None = None) -> RecordRetriever:
    """RecordRetriever over HANCOCK StructuredData with the configured leakage exclusions.

    humanize (default tools.humanize_record_codes, false): reword coded values per tools.record_codes.
    """
    d = cfg.paths["hancock_dir"] / "StructuredData"
    ranges_file = d / "blood_data_reference_ranges.json"
    ranges = json.loads(ranges_file.read_text()) if ranges_file.exists() else None
    t = cfg.raw["tools"]
    humanize = t.get("humanize_record_codes", False) if humanize is None else humanize
    wording = yaml.safe_load((REPO_ROOT / t.get("record_codes", "configs/record_codes.yaml")).read_text()) \
        if humanize else None
    return RecordRetriever(load_records(d), ranges, t["excluded_fields"], log or call_log(cfg), code_wording=wording)


def build_localizer(cfg: Config, log: CallLog | None = None) -> ImageLocalizer:
    """ImageLocalizer with the configured thumbnail/grid/crop settings."""
    t = cfg.raw["tools"]
    return ImageLocalizer(cfg.paths["slides_dir"], cfg.paths["crops_dir"], t["thumb_max"], t["grid_rows"],
                          t["grid_cols"], t["crop_size"], t["tissue_min_frac"], call_log=log or call_log(cfg))


def analyzer_registry(cfg: Config) -> dict[str, dict]:
    """configs/analyzers.yaml (path from models.analyzer_registry)."""
    path = REPO_ROOT / cfg.raw["models"].get("analyzer_registry", "configs/analyzers.yaml")
    return yaml.safe_load(path.read_text())


def default_analyzer_name(cfg: Config) -> str:
    """models.analyzer (default medgemma_4b)."""
    return cfg.raw["models"].get("analyzer", "medgemma_4b")


def build_analyzer(cfg: Config, mock: bool = False, device: str = "cuda", use_cache: bool = True,
                   log: CallLog | None = None, name: str | None = None,
                   seed: int = 0) -> VLMAnalyzer | MockAnalyzer:
    """VLMAnalyzer for registry entry `name` (default models.analyzer = medgemma_4b), or MockAnalyzer if mock."""
    name = name or default_analyzer_name(cfg)
    reg = analyzer_registry(cfg)
    if name not in reg:
        raise ValueError(f"unknown analyzer '{name}'; registered: {sorted(reg)}")
    if mock:
        m = MockAnalyzer(call_log=log or call_log(cfg))
        m.model_id = "mock" if name == default_analyzer_name(cfg) else f"mock:{name}"
        return m
    return VLMAnalyzer(name, reg[name], device, cfg.paths["analyzer_cache_dir"] if use_cache else None,
                       cfg.hf_token, log or call_log(cfg), seed=seed)
