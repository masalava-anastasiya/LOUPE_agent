"""Tool 3: a vision-language model answers a question about one image (thumbnail or crop).

`VLMAnalyzer(name, cfg)` serves every model in configs/analyzers.yaml, with one loader per `family`; each
loader follows its model card:
- gemma3 (google/medgemma-4b-it, "Run the model directly"): AutoProcessor + AutoModelForImageTextToText in
  bfloat16, a system turn plus a user turn with [text, image], processor.apply_chat_template(..., return_dict=True,
  return_tensors="pt") moved to the model device in bfloat16, greedy generate, decode only the new tokens. The
  card states images are normalised to 896x896 (256 tokens), which is why crops default to 896 px. This path is
  unchanged from the original version, and so is its `params` dict (the analyzer cache key).
- qwen3_vl (Qwen3-VL-8B-Instruct, OctoMed-8B): Qwen3VLForConditionalGeneration + AutoProcessor (min/max pixels
  passed to from_pretrained, as on the OctoMed card); a user turn [image, text]; apply_chat_template(tokenize=True,
  add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device); trim the prompt tokens and
  batch_decode(skip_special_tokens=True, clean_up_tokenization_spaces=False).
- qwen2_5_vl (Lingshu-7B): the same with Qwen2_5_VLForConditionalGeneration.
- internvl (Lingshu-I-8B): AutoProcessor + AutoModelForMultimodalLM (the card's transformers snippet).

Thinking models (`thinking: true`): everything up to and including the last `</think>` is stripped from the
answer; the raw text is kept in the cache file and the result. Without `</think>` the result is
{"error": "thinking truncated", ...}. max_new_tokens = think_budget + answer_budget.
Sampling (`generation.do_sample: true`): torch is seeded per call from the cache key, so reruns are deterministic;
the sampling settings and `seed` are part of `params` (and so of the key).

One model is loaded per process (lazy; loading another model frees the previous one). Results are cached on
disk keyed by sha256(image bytes + question + params), where params holds everything else that changes the
output. Every fresh result records the effective input image size after processor resizing.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Protocol

from loupe.tools.calllog import CallLog

DEFAULT_SYSTEM_PROMPT = "You are an expert pathologist."
THINK_END = "</think>"
FAMILIES = ("gemma3", "qwen3_vl", "qwen2_5_vl", "internvl")
_LOADED: dict[tuple, tuple[Any, Any]] = {}


class Analyzer(Protocol):
    """Interface shared by VLMAnalyzer and MockAnalyzer."""

    model_id: str

    def analyze(self, image_path: str | None, question: str) -> dict: ...


def cache_key(image_bytes: bytes, question: str, params: dict) -> str:
    """Deterministic cache key over image content, question and generation parameters."""
    h = hashlib.sha256(image_bytes)
    h.update(question.encode())
    h.update(json.dumps(params, sort_keys=True).encode())
    return h.hexdigest()


def strip_thinking(raw: str) -> str | None:
    """Text after the last </think> (None if the model never closed its reasoning)."""
    i = raw.rfind(THINK_END)
    return None if i < 0 else raw[i + len(THINK_END):].strip()


def _model_class(family: str):
    import transformers

    return {"gemma3": transformers.AutoModelForImageTextToText,
            "qwen3_vl": transformers.Qwen3VLForConditionalGeneration,
            "qwen2_5_vl": transformers.Qwen2_5_VLForConditionalGeneration,
            "internvl": transformers.AutoModelForMultimodalLM}[family]


PATCH_EMBEDS = ("Qwen3VLVisionPatchEmbed", "Qwen2_5_VisionPatchEmbed")


def _linear_patch_forward(self, hidden_states):
    """Qwen-VL patch embedding as one matmul. The Conv3d has kernel == stride over inputs that are already single
    patches, so it is exactly a linear map of the flattened patch; equal up to bf16 rounding (both are as close to
    the fp32 result), but ~10^5 x faster: torch 2.9's bf16 Conv3d takes ~10 s per image on an L4."""
    import torch.nn.functional as F

    w = self.proj.weight
    x = hidden_states.reshape(-1, w[0].numel()).to(dtype=w.dtype)
    return F.linear(x, w.reshape(w.shape[0], -1), self.proj.bias)


def use_linear_patch_embed(model: Any) -> int:
    """Swap every Qwen-VL vision patch embedding to the linear form; returns how many were swapped (must be > 0)."""
    import types

    n = 0
    for m in model.modules():
        if type(m).__name__ in PATCH_EMBEDS and tuple(m.proj.kernel_size) == tuple(m.proj.stride):
            m.forward = types.MethodType(_linear_patch_forward, m)
            n += 1
    if n == 0:
        raise RuntimeError("patch_embed: linear requested but no Qwen-VL patch embedding was found")
    return n


def _load_model(model_id: str, device: str, dtype: str, token: str | None, family: str = "gemma3",
                processor_kwargs: dict | None = None, patch_embed: str = "conv") -> tuple[Any, Any]:
    """Load (processor, model) once; only one model stays in memory per process."""
    key = (model_id, device, dtype, family, json.dumps(processor_kwargs or {}, sort_keys=True), patch_embed)
    if key not in _LOADED:
        import torch
        from transformers import AutoProcessor

        if _LOADED:  # one model per process: free the previous one first
            _LOADED.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        processor = AutoProcessor.from_pretrained(model_id, token=token, **(processor_kwargs or {}))
        model = _model_class(family).from_pretrained(model_id, dtype=getattr(torch, dtype), device_map=device,
                                                     token=token)
        model.eval()
        if patch_embed == "linear":
            use_linear_patch_embed(model)
        _LOADED[key] = (processor, model)
    return _LOADED[key]


def _input_size(inputs: Any, processor: Any) -> dict | None:
    """Effective image size the model sees, from the processed inputs."""
    try:
        if "image_grid_thw" in inputs:
            _, h, w = (int(x) for x in inputs["image_grid_thw"][0])
            patch = int(processor.image_processor.patch_size)
            return {"height": h * patch, "width": w * patch}
        if "pixel_values" in inputs:
            pv = inputs["pixel_values"]
            if pv.dim() == 4 and pv.shape[0] > 1:  # InternVL dynamic tiles
                return {"tiles": int(pv.shape[0]), "tile_height": int(pv.shape[-2]), "tile_width": int(pv.shape[-1])}
            return {"height": int(pv.shape[-2]), "width": int(pv.shape[-1])}
    except Exception:  # size is metadata only; never fail a call over it
        return None
    return None


class VLMAnalyzer:
    """Image + question -> text answer for one registry entry, with disk cache and call logging."""

    def __init__(self, name: str, cfg: dict, device: str = "cuda", cache_dir: str | Path | None = "cache/analyzer",
                 hf_token: str | None = None, call_log: CallLog | None = None, seed: int = 0) -> None:
        if cfg.get("family") not in FAMILIES:
            raise ValueError(f"analyzer '{name}': family must be one of {FAMILIES}, got {cfg.get('family')!r}")
        self.name, self.cfg = name, dict(cfg)
        self.model_id, self.family = cfg["model_id"], cfg["family"]
        self.dtype = cfg.get("dtype", "bfloat16")
        self.system_prompt = cfg.get("system_prompt")
        self.thinking = bool(cfg.get("thinking", False))
        self.think_budget = int(cfg.get("think_budget", 4096)) if self.thinking else 0
        self.answer_budget = int(cfg.get("answer_budget", 256))
        self.generation = dict(cfg.get("generation") or {"do_sample": False})
        self.min_pixels, self.max_pixels = cfg.get("min_pixels"), cfg.get("max_pixels")
        self.patch_embed = cfg.get("patch_embed", "conv")
        if self.patch_embed not in ("conv", "linear"):
            raise ValueError(f"analyzer '{name}': patch_embed must be conv or linear, got {self.patch_embed!r}")
        self.device, self.hf_token, self.seed = device, hf_token, seed
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.log = call_log or CallLog(None)

    # Scripts set `max_new_tokens`; it is the ANSWER budget (thinking tokens come on top).
    @property
    def max_new_tokens(self) -> int:
        return self.answer_budget

    @max_new_tokens.setter
    def max_new_tokens(self, n: int) -> None:
        self.answer_budget = int(n)

    @property
    def sampling(self) -> bool:
        return bool(self.generation.get("do_sample", False))

    @property
    def legacy(self) -> bool:
        """The original MedGemma configuration, whose params dict must not change."""
        return self.family == "gemma3" and not self.thinking and not self.sampling and \
            self.min_pixels is None and self.max_pixels is None

    @property
    def params(self) -> dict:
        """Everything besides image+question that changes the output."""
        if self.legacy:
            return {"model": self.model_id, "dtype": self.dtype, "max_new_tokens": self.max_new_tokens,
                    "do_sample": False, "system_prompt": self.system_prompt}
        p = {"model": self.model_id, "family": self.family, "dtype": self.dtype, "system_prompt": self.system_prompt,
             "min_pixels": self.min_pixels, "max_pixels": self.max_pixels, "thinking": self.thinking,
             "think_budget": self.think_budget, "max_new_tokens": self.answer_budget,
             "generation": self.generation}
        if self.patch_embed != "conv":
            p["patch_embed"] = self.patch_embed
        if self.sampling:
            p["seed"] = self.seed
        return p

    def analyze(self, image_path: str | None, question: str) -> dict:
        """Answer `question` about the image at `image_path` (None = text only); errors -> {'error': ...}."""
        t0 = time.time()
        try:
            out = self._analyze(Path(image_path) if image_path else None, question)
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {e}", "model": self.model_id}
        self.log.record("analyze", {"image_path": str(image_path), "question": question}, out, time.time() - t0)
        return out

    def _analyze(self, path: Path | None, question: str) -> dict:
        data = path.read_bytes() if path else b""
        key = cache_key(data, question, self.params)
        cfile = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if cfile and cfile.exists():
            return self._finish({**json.loads(cfile.read_text()), "cached": True})
        gen_seed = int(key[:8], 16) if self.sampling else None
        raw, n_new, latency, size = self._generate(path, question, gen_seed)
        out = {"answer": raw, "model": self.model_id, "latency_s": round(latency, 3), "new_tokens": n_new,
               "image_path": str(path) if path else None, "cache_key": key, "cached": False,
               "input_image_size": size}
        if self.thinking:
            out["raw_answer"] = raw
        if gen_seed is not None:
            out["generator_seed"] = gen_seed
        if cfile:
            cfile.parent.mkdir(parents=True, exist_ok=True)
            cfile.write_text(json.dumps({**out, "question": question, "params": self.params}))
        return self._finish(out)

    def _finish(self, rec: dict) -> dict:
        """Cache record -> result (thinking models: strip the reasoning, or report truncation)."""
        if not self.thinking:
            return rec
        raw = rec.get("raw_answer", rec.get("answer", ""))
        answer = strip_thinking(raw)
        if answer is None:
            return {**{k: v for k, v in rec.items() if k != "answer"}, "error": "thinking truncated", "raw_answer": raw}
        return {**rec, "answer": answer, "raw_answer": raw}

    def _generate(self, path: Path | None, question: str, gen_seed: int | None) -> tuple[str, int, float, Any]:
        import torch
        from PIL import Image

        pk = {k: v for k, v in (("min_pixels", self.min_pixels), ("max_pixels", self.max_pixels)) if v is not None}
        processor, model = _load_model(self.model_id, self.device, self.dtype, self.hf_token, self.family, pk,
                                       self.patch_embed)
        image = Image.open(path).convert("RGB") if path is not None else None
        messages = [{"role": "system", "content": [{"type": "text", "text": self.system_prompt}]}] \
            if self.system_prompt else []
        if self.family == "gemma3":  # MedGemma card: [text, image], inputs cast to the model dtype
            user: list[dict] = [{"type": "text", "text": question}]
            if image is not None:
                user.append({"type": "image", "image": image})
            messages.append({"role": "user", "content": user})
            inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                   return_dict=True, return_tensors="pt"
                                                   ).to(model.device, dtype=getattr(torch, self.dtype))
        else:  # Qwen-VL / InternVL cards: [image, text], inputs moved to the model device
            user = ([{"type": "image", "image": image}] if image is not None else []) + \
                [{"type": "text", "text": question}]
            messages.append({"role": "user", "content": user})
            inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt").to(model.device)
        n_in = inputs["input_ids"].shape[-1]
        kwargs: dict[str, Any] = {"max_new_tokens": self.think_budget + self.answer_budget,
                                  "do_sample": self.sampling}
        if self.sampling:
            kwargs.update({k: self.generation[k] for k in ("temperature", "top_p", "top_k") if k in self.generation})
            torch.manual_seed(gen_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(gen_seed)
        t0 = time.time()
        with torch.inference_mode():
            gen = model.generate(**inputs, **kwargs)
        latency = time.time() - t0
        new = gen[0][n_in:]
        if self.family == "gemma3":
            text = processor.decode(new, skip_special_tokens=True)
        else:
            text = processor.batch_decode([new], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return text.strip(), int(new.shape[-1]), latency, _input_size(inputs, processor)


class MedGemmaAnalyzer(VLMAnalyzer):
    """Backward-compatible alias: the original constructor, now a VLMAnalyzer of family gemma3."""

    def __init__(self, model_id: str = "google/medgemma-4b-it", device: str = "cuda",
                 dtype: str = "bfloat16", max_new_tokens: int = 256,
                 system_prompt: str = DEFAULT_SYSTEM_PROMPT, cache_dir: str | Path | None = "cache/analyzer",
                 hf_token: str | None = None, call_log: CallLog | None = None) -> None:
        super().__init__("medgemma_4b", {"model_id": model_id, "family": "gemma3", "dtype": dtype,
                                         "system_prompt": system_prompt, "answer_budget": max_new_tokens,
                                         "generation": {"do_sample": False}},
                         device, cache_dir, hf_token, call_log)


class MockAnalyzer:
    """GPU-free stand-in with the same interface; answers deterministically."""

    def __init__(self, answer: str = "mock answer", call_log: CallLog | None = None) -> None:
        self.model_id, self.answer = "mock", answer
        self.log = call_log or CallLog(None)

    def analyze(self, image_path: str | None, question: str) -> dict:
        """Return a fixed answer (or an error dict if the image does not exist)."""
        t0 = time.time()
        if image_path is not None and not Path(image_path).exists():
            out = {"error": f"image not found: {image_path}", "model": self.model_id}
        else:
            out = {"answer": self.answer, "model": self.model_id, "latency_s": 0.0, "new_tokens": 0,
                   "image_path": str(image_path), "cached": False}
        self.log.record("analyze", {"image_path": str(image_path), "question": question}, out, time.time() - t0)
        return out
