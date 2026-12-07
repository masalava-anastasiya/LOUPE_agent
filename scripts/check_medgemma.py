"""MedGemma 4B smoke test: load in bfloat16, ask one question about a synthetic image.

Requires HF_TOKEN with the model license accepted at https://huggingface.co/google/medgemma-4b-it.
Reports load time, latency, and peak GPU memory; writes outputs/checks/medgemma_check.json.

Usage: python scripts/check_medgemma.py [--config ...] [--image path.png] [--device cuda]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from loupe.config import load_config, set_seed

logger = logging.getLogger("check_medgemma")


def synthetic_image():
    """A 448x448 pink/purple blob image loosely resembling H&E colours (no real data)."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    img = np.full((448, 448, 3), (235, 200, 220), dtype=np.uint8)
    for _ in range(300):
        y, x = rng.integers(10, 438, size=2)
        img[y - 4 : y + 4, x - 4 : x + 4] = (90, 50, 140)
    return Image.fromarray(img)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="unused; kept for CLI consistency")
    ap.add_argument("--image", default=None, help="optional local image; default synthetic")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/checks/medgemma_check.json")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    set_seed(args.seed if args.seed is not None else cfg.seed)

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_id = cfg.analyzer_model
    image = Image.open(args.image).convert("RGB") if args.image else synthetic_image()
    question = "Describe the colours and structures visible in this image in one sentence."

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_id, token=cfg.hf_token)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=args.device, token=cfg.hf_token)
    load_s = time.time() - t0

    messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": question}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=cfg.raw["models"]["max_new_tokens"], do_sample=False)
    latency_s = time.time() - t1
    n_in = inputs["input_ids"].shape[-1]
    answer = processor.decode(out[0][n_in:], skip_special_tokens=True)

    report = {
        "model": model_id, "dtype": "bfloat16", "device": args.device,
        "image": args.image or "synthetic", "question": question, "answer": answer,
        "load_s": round(load_s, 1), "latency_s": round(latency_s, 2),
        "new_tokens": int(out.shape[-1] - n_in),
        "peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
        if args.device.startswith("cuda") else None,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    logger.info("medgemma check: %s", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
