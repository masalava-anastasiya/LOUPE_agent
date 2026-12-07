"""VLMAnalyzer with a mocked processor/model (no weights, no GPU)."""

import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

torch = pytest.importorskip("torch")

from loupe.config import REPO_ROOT, load_config  # noqa: E402
from loupe.tools import image_analyzer as ia  # noqa: E402
from loupe.tools.factory import analyzer_registry, build_analyzer  # noqa: E402
from loupe.tools.image_analyzer import MedGemmaAnalyzer, VLMAnalyzer, cache_key, strip_thinking  # noqa: E402

REG = yaml.safe_load((REPO_ROOT / "configs/analyzers.yaml").read_text())


class FakeInputs(dict):
    def to(self, *args, **kwargs):
        return self


class FakeProcessor:
    class image_processor:  # noqa: N801
        patch_size = 16

    def __init__(self, reply: str) -> None:
        self.reply, self.messages = reply, None

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return FakeInputs(input_ids=torch.zeros((1, 5), dtype=torch.long),
                          image_grid_thw=torch.tensor([[1, 32, 32]]))

    def batch_decode(self, seqs, **kwargs):
        return [self.reply]

    def decode(self, seq, **kwargs):
        return self.reply


class FakeModel:
    device = "cpu"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate(self, input_ids, max_new_tokens, **kwargs):
        self.calls.append({"max_new_tokens": max_new_tokens, **kwargs, "rand": float(torch.rand(1))})
        return torch.cat([input_ids, torch.ones((1, 7), dtype=torch.long)], dim=1)


@pytest.fixture
def img(tmp_path: Path) -> Path:
    p = tmp_path / "crop.png"
    Image.new("RGB", (64, 64), (200, 100, 150)).save(p)
    return p


def fake(monkeypatch, reply: str) -> tuple[FakeProcessor, FakeModel]:
    proc, model = FakeProcessor(reply), FakeModel()
    monkeypatch.setattr(ia, "_load_model", lambda *a, **k: (proc, model))
    return proc, model


def test_think_stripping_and_raw_cache(monkeypatch, img: Path, tmp_path: Path) -> None:
    proc, model = fake(monkeypatch, "<think>looks like nerves</think>\nFINAL: PRESENT")
    a = VLMAnalyzer("octomed_8b", REG["octomed_8b"], device="cpu", cache_dir=tmp_path / "c")
    out = a.analyze(str(img), "Nerve invasion?")
    assert out["answer"] == "FINAL: PRESENT" and out["raw_answer"].startswith("<think>")
    assert out["input_image_size"] == {"height": 512, "width": 512}
    assert model.calls[0]["max_new_tokens"] == 4096 + 256  # think budget + answer budget
    assert model.calls[0]["do_sample"] and model.calls[0]["temperature"] == 0.6 and model.calls[0]["top_p"] == 0.95
    cached = json.loads(next((tmp_path / "c").glob("*.json")).read_text())
    assert cached["answer"].startswith("<think>") and cached["params"]["generation"]["temperature"] == 0.6
    again = a.analyze(str(img), "Nerve invasion?")
    assert again["cached"] and again["answer"] == "FINAL: PRESENT" and len(model.calls) == 1
    assert proc.messages[0]["content"][0]["text"] == "You are a helpful assistant."  # OctoMed card default


def test_thinking_truncated(monkeypatch, img: Path) -> None:
    fake(monkeypatch, "<think>still reasoning about the")
    out = VLMAnalyzer("octomed_8b", REG["octomed_8b"], device="cpu", cache_dir=None).analyze(str(img), "q")
    assert out["error"] == "thinking truncated" and out["raw_answer"].startswith("<think>")
    assert strip_thinking("a</think>b</think> c") == "c" and strip_thinking("none") is None


def test_sampling_seed_from_cache_key(monkeypatch, img: Path) -> None:
    _, model = fake(monkeypatch, "<think>x</think>A")
    a = VLMAnalyzer("octomed_8b", REG["octomed_8b"], device="cpu", cache_dir=None)
    o1, o2 = a.analyze(str(img), "q"), a.analyze(str(img), "q")
    assert o1["generator_seed"] == o2["generator_seed"] == int(o1["cache_key"][:8], 16)
    assert model.calls[0]["rand"] == model.calls[1]["rand"]  # torch seeded identically per call
    b = VLMAnalyzer("octomed_8b", REG["octomed_8b"], device="cpu", cache_dir=None, seed=1)
    assert b.params["seed"] == 1 and b.analyze(str(img), "q")["cache_key"] != o1["cache_key"]


def test_qwen_message_order_and_budget(monkeypatch, img: Path) -> None:
    proc, model = fake(monkeypatch, "Squamous cell carcinoma.")
    a = VLMAnalyzer("qwen3vl_8b", REG["qwen3vl_8b"], device="cpu", cache_dir=None)
    a.max_new_tokens = 32  # scripts set the answer budget
    out = a.analyze(str(img), "What is this?")
    assert out["answer"] == "Squamous cell carcinoma." and "raw_answer" not in out
    assert [c["type"] for c in proc.messages[1]["content"]] == ["image", "text"]
    assert model.calls[0]["max_new_tokens"] == 32 and model.calls[0]["do_sample"] is False
    assert "temperature" not in model.calls[0] and "seed" not in a.params


def test_cache_keys_differ_by_model_and_settings() -> None:
    keys = {n: cache_key(b"img", "q", VLMAnalyzer(n, REG[n], device="cpu").params) for n in REG}
    assert len(set(keys.values())) == len(REG)
    a = VLMAnalyzer("qwen3vl_8b", REG["qwen3vl_8b"], device="cpu")
    k0 = cache_key(b"img", "q", a.params)
    a.max_new_tokens = 64
    assert cache_key(b"img", "q", a.params) != k0
    b = VLMAnalyzer("qwen3vl_8b", {**REG["qwen3vl_8b"], "max_pixels": 1_000_000}, device="cpu")
    assert cache_key(b"img", "q", b.params) != k0


def test_medgemma_params_unchanged_and_alias() -> None:
    snap = json.loads((Path(__file__).parent / "fixtures/snapshots/old_variants.json").read_text())
    assert MedGemmaAnalyzer(device="cpu").params == snap["medgemma_params"]["default"]
    assert VLMAnalyzer("medgemma_4b", REG["medgemma_4b"], device="cpu").params == snap["medgemma_params"]["default"]
    cfg = load_config()
    m = cfg.raw["models"]
    e = REG["medgemma_4b"]
    assert (e["model_id"], e["dtype"]) == (m["analyzer_model"], m["analyzer_dtype"])
    assert e["answer_budget"] == m["max_new_tokens"]
    assert e["system_prompt"] == cfg.raw["tools"]["analyzer_system_prompt"]


def test_factory(monkeypatch) -> None:
    cfg = load_config()
    assert set(analyzer_registry(cfg)) >= {"medgemma_4b", "qwen3vl_8b", "octomed_8b", "lingshu_7b"}
    assert build_analyzer(cfg, device="cpu").model_id == "google/medgemma-4b-it"
    assert build_analyzer(cfg, device="cpu", name="lingshu_7b").family == "qwen2_5_vl"
    assert build_analyzer(cfg, mock=True, name="qwen3vl_8b").model_id == "mock:qwen3vl_8b"
    with pytest.raises(ValueError, match="unknown analyzer"):
        build_analyzer(cfg, name="nope")
    with pytest.raises(ValueError, match="family"):
        VLMAnalyzer("x", {"model_id": "x", "family": "llava"})


def test_linear_patch_embed_matches_conv3d() -> None:
    import torch

    from loupe.tools import image_analyzer as ia

    class Qwen3VLVisionPatchEmbed(torch.nn.Module):  # same structure as transformers' class
        def __init__(self):
            super().__init__()
            self.in_channels, self.temporal_patch_size, self.patch_size, self.embed_dim = 3, 2, 4, 8
            self.proj = torch.nn.Conv3d(3, 8, kernel_size=[2, 4, 4], stride=[2, 4, 4], bias=True)

        def forward(self, h):
            h = h.view(-1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size)
            return self.proj(h.to(dtype=self.proj.weight.dtype)).view(-1, self.embed_dim)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = Qwen3VLVisionPatchEmbed()

    torch.manual_seed(0)
    m, x = Model(), torch.randn(5, 3 * 2 * 4 * 4)
    want = m.patch_embed(x)
    assert ia.use_linear_patch_embed(m) == 1
    assert torch.allclose(m.patch_embed(x), want, atol=1e-5)
    with pytest.raises(RuntimeError):
        ia.use_linear_patch_embed(torch.nn.Linear(2, 2))


def test_patch_embed_in_params_only_for_qwen() -> None:
    import yaml

    from loupe.config import REPO_ROOT
    from loupe.tools.image_analyzer import VLMAnalyzer

    reg = yaml.safe_load((REPO_ROOT / "configs/analyzers.yaml").read_text())
    for name in ("qwen3vl_8b", "octomed_8b", "lingshu_7b"):
        assert VLMAnalyzer(name, reg[name], cache_dir=None).params["patch_embed"] == "linear"
    med = VLMAnalyzer("medgemma_4b", reg["medgemma_4b"], cache_dir=None)
    assert "patch_embed" not in med.params and med.legacy
