"""CONCH zero-shot image classification (forced choice between candidate texts).

CONCH (MahmoodLab/CONCH, `conch_ViT-B-16`) is an image-text encoder: it cannot generate text; it
scores an image against candidate texts. We follow the CONCH zero-shot protocol from the official
repo (commit 141cc09, `conch/downstream/zeroshot_path.py::zero_shot_classifier`): for each class,
encode every (synonym x template) text, L2-normalise, average over synonyms and templates, renormalise;
image embeddings via `model.encode_image(x, proj_contrast=True, normalize=True)`; probabilities =
softmax(image @ class_weights * logit_scale.exp()).

Compatibility note: CONCH's `tokenize()` calls `tokenizer.batch_encode_plus`, which transformers 5.x
removed. `_tokenize` below calls the tokenizer directly with the identical arguments (max_length 127,
special tokens, truncation, max-length padding, then one <pad> appended for the CLS slot).

Results are cached on disk per image, keyed by sha256(image bytes + classes + templates + model).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Protocol

# Official zero-shot templates from the CONCH repo (prompts/*_prompts_all_per_class.json, commit 141cc09).
CONCH_TEMPLATES = [
    "CLASSNAME.", "a photomicrograph showing CLASSNAME.", "a photomicrograph of CLASSNAME.",
    "an image of CLASSNAME.", "an image showing CLASSNAME.", "an example of CLASSNAME.", "CLASSNAME is shown.",
    "this is CLASSNAME.", "there is CLASSNAME.", "a histopathological image showing CLASSNAME.",
    "a histopathological image of CLASSNAME.", "a histopathological photograph of CLASSNAME.",
    "a histopathological photograph showing CLASSNAME.", "shows CLASSNAME.", "presence of CLASSNAME.",
    "CLASSNAME is present.", "an H&E stained image of CLASSNAME.", "an H&E stained image showing CLASSNAME.",
    "an H&E image showing CLASSNAME.", "an H&E image of CLASSNAME.", "CLASSNAME, H&E stain.", "CLASSNAME, H&E.",
]
MODEL_CFG, HUB_ID = "conch_ViT-B-16", "hf_hub:MahmoodLab/conch"
_LOADED: dict[str, Any] = {}

Candidates = dict[str, list[str]] | list[str]


def as_classes(candidates: Candidates) -> dict[str, list[str]]:
    """{class name: [synonyms]}; a plain list means one synonym per class (the text itself)."""
    if isinstance(candidates, dict):
        return {str(k): [str(s) for s in v] for k, v in candidates.items()}
    return {str(c): [str(c)] for c in candidates}


class ConchLike(Protocol):
    """Interface shared by ConchClassifier and MockConch."""

    def classify(self, image_paths: list[str], candidates: Candidates,
                 templates: list[str] | None = None) -> list[dict]: ...


class ConchClassifier:
    """Lazy-loaded CONCH zero-shot classifier with a per-image disk cache."""

    def __init__(self, device: str = "cuda", hf_token: str | None = None, cache_dir: str | Path | None = "cache/conch",
                 hub_cache: str | Path | None = "cache/huggingface/hub") -> None:
        self.device, self.hf_token = device, hf_token
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.hub_cache = str(hub_cache) if hub_cache else None
        self._weights: dict[str, Any] = {}
        self.load_s: float | None = None

    # ------------------------------------------------------------- model
    def _model(self):
        if "model" not in _LOADED:
            from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer

            t0 = time.time()
            model, preprocess = create_model_from_pretrained(MODEL_CFG, HUB_ID, device=self.device,
                                                             hf_auth_token=self.hf_token, cache_dir=self.hub_cache)
            model.eval()
            _LOADED.update(model=model, preprocess=preprocess, tokenizer=get_tokenizer(), load_s=time.time() - t0)
        self.load_s = _LOADED["load_s"]
        return _LOADED["model"], _LOADED["preprocess"], _LOADED["tokenizer"]

    def _tokenize(self, tokenizer, texts: list[str]):
        import torch.nn.functional as F

        ids = tokenizer(texts, max_length=127, add_special_tokens=True, return_token_type_ids=False,
                        truncation=True, padding="max_length", return_tensors="pt")["input_ids"]
        return F.pad(ids, (0, 1), value=tokenizer.pad_token_id)

    def class_weights(self, classes: dict[str, list[str]], templates: list[str]):
        """[dim, n_classes] text weights (synonym x template average), memoised."""
        import torch
        import torch.nn.functional as F

        key = json.dumps([classes, templates], sort_keys=True)
        if key not in self._weights:
            model, _, tok = self._model()
            cols = []
            with torch.inference_mode():
                for syns in classes.values():
                    embs = []
                    for s in syns:
                        ids = self._tokenize(tok, [t.replace("CLASSNAME", s) for t in templates]).to(self.device)
                        embs.append(F.normalize(model.encode_text(ids), dim=-1))
                    e = torch.stack(embs).mean(dim=(0, 1))
                    cols.append(e / e.norm())
            self._weights[key] = torch.stack(cols, dim=1)
        return self._weights[key]

    # ------------------------------------------------------------- public
    def classify(self, image_paths: list[str], candidates: Candidates,
                 templates: list[str] | None = None) -> list[dict]:
        """Per image: {"probs": {class: p}, "logits": {class: cosine}, "top": class, "cached": bool}."""
        classes, templates = as_classes(candidates), templates or CONCH_TEMPLATES
        meta = json.dumps({"classes": classes, "templates": templates, "model": f"{HUB_ID}@{MODEL_CFG}"},
                          sort_keys=True).encode()
        out: list[dict | None] = []
        todo = []
        for i, p in enumerate(image_paths):
            key = hashlib.sha256(Path(p).read_bytes() + meta).hexdigest()
            cfile = self.cache_dir / f"{key}.json" if self.cache_dir else None
            if cfile and cfile.exists():
                out.append({**json.loads(cfile.read_text()), "cached": True})
            else:
                out.append(None)
                todo.append((i, p, cfile))
        if todo:
            for (i, _, cfile), res in zip(todo, self._run([p for _, p, _ in todo], classes, templates), strict=True):
                if cfile:
                    cfile.parent.mkdir(parents=True, exist_ok=True)
                    cfile.write_text(json.dumps(res))
                out[i] = {**res, "cached": False}
        return out  # type: ignore[return-value]

    def _run(self, paths: list[str], classes: dict[str, list[str]], templates: list[str]) -> list[dict]:
        import torch
        from PIL import Image

        model, preprocess, _ = self._model()
        W = self.class_weights(classes, templates)
        names = list(classes)
        results = []
        with torch.inference_mode():
            for b in range(0, len(paths), 32):
                x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[b:b + 32]]).to(self.device)
                feats = model.encode_image(x, proj_contrast=True, normalize=True)
                cos = feats @ W
                probs = (cos * model.logit_scale.exp()).softmax(-1)
                for c, pr in zip(cos.cpu().tolist(), probs.cpu().tolist(), strict=True):
                    results.append({"probs": dict(zip(names, pr, strict=True)),
                                    "logits": dict(zip(names, c, strict=True)),
                                    "top": names[max(range(len(names)), key=lambda k: pr[k])]})
        return results


class MockConch:
    """GPU-free stand-in: deterministic scores (first class wins unless a class name occurs in the file name)."""

    def classify(self, image_paths: list[str], candidates: Candidates,
                 templates: list[str] | None = None) -> list[dict]:
        names = list(as_classes(candidates))
        out = []
        for p in image_paths:
            hit = next((n for n in names if n.lower().replace(" ", "_") in Path(p).stem.lower()), names[0])
            probs = {n: (0.7 if n == hit else 0.3 / max(1, len(names) - 1)) for n in names}
            out.append({"probs": probs, "logits": dict(probs), "top": hit, "cached": False})
        return out
