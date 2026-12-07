"""A self-contained fake dataset for `--mock` runs and tests: synthetic slides, records and manifests.

`build_mock_env()` writes (once) under cache/mock/ (gitignored):
- slides/PrimaryTumor_HE/PrimaryTumor_HE_<pid>.tiff  synthetic tiled pyramidal TIFFs (OpenSlide generic-tiff),
                                                      2048 px at 0.25 mpp (native 40x), with an irregular tissue blob
- hancock/StructuredData/*.json                        the test fixture records (tests/fixtures/hancock), plus
                                                      patients 003 and 004 copied from 001 and 002
- manifest.json (test split: patients 001, 002) and manifest_100.json (n_original = 4; dev: 003, 004), each with
  one histologic-type and one invasion question per patient in the real manifest format.
`mock_config(cfg)` returns a copy of the config whose paths point into that directory, so mock runs never touch
real data, caches or outputs (default mock out-root: cache/mock/outputs).
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import numpy as np

from loupe.config import REPO_ROOT, Config

MOCK_ROOT = REPO_ROOT / "cache" / "mock"
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "hancock"
SIZE, MPP = 2048, 0.25
Q0_OPTIONS = {"A": "Adenocarcinoma", "B": "Squamous cell carcinoma, basaloid",
              "C": "Squamous cell carcinoma, keratinizing", "D": "Lymphoma"}
Q1_STEMS = {"001": ("Is there evidence of perineural invasion on the H&E slides from the primary tumor site?",
                    {"A": "Yes", "B": "No"}, "B"),
            "002": ("Is there evidence of vascular or lymphovascular invasion in the primary tumor?",
                    {"A": "Yes, vascular invasion is present", "B": "Yes, lymphovascular invasion is present",
                     "C": "No, there is no vascular or lymphovascular invasion"}, "A")}
Q0_ANSWER = {"001": "B", "002": "C"}
TEST_PIDS, DEV_PIDS = ("001", "002"), ("003", "004")
SOURCE = {"001": "001", "002": "002", "003": "001", "004": "002"}


def _write_slide(path: Path, seed: int) -> None:
    import tifffile

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    cx, cy = SIZE * (0.45 + 0.05 * seed), SIZE * 0.5
    r = np.hypot(xx - cx, yy - cy)
    theta = np.arctan2(yy - cy, xx - cx)
    blob = r < SIZE * (0.33 + 0.06 * np.sin(3 * theta + seed))
    img = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
    noise = rng.integers(0, 40, (SIZE, SIZE, 3), dtype=np.uint8)
    img[blob] = (np.array([200, 110, 170], dtype=np.uint8) + noise // 2)[blob]
    res = 10000.0 / MPP
    path.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(path) as tw:
        for ds in (1, 4, 16):
            tw.write(np.ascontiguousarray(img[::ds, ::ds]), tile=(256, 256), photometric="rgb",
                     resolution=(res / ds, res / ds), resolutionunit="CENTIMETER", subfiletype=0 if ds == 1 else 1)


def _question(pid: str, idx: int) -> dict:
    src = SOURCE[pid]
    if idx == 0:
        stem, options, ans, qtype = ("Based on the histologic type observed in the H&E images, what type of "
                                     "carcinoma is most likely present in this case?", Q0_OPTIONS, Q0_ANSWER[src],
                                     "HE_histologic_type")
    else:
        stem, options, ans = Q1_STEMS[src]
        qtype = "HE_invasion"
    return {"qid": f"hancock_{pid}_q{idx:02d}", "patient_id": pid, "question_index": idx, "question_type": qtype,
            "stem": stem, "options": dict(options), "answer_letter": ans, "answer_text": options[ans],
            "slide": {"kind": "PrimaryTumor_HE", "filename": f"PrimaryTumor_HE_{pid}.svs"}}


def mock_questions(pids: tuple[str, ...] = TEST_PIDS) -> list[dict]:
    """Two questions (histologic type, invasion) per mock patient."""
    return [_question(p, i) for p in pids for i in (0, 1)]


def build_mock_env(root: str | Path = MOCK_ROOT) -> Path:
    """Write the mock dataset under `root` (idempotent); returns root."""
    root = Path(root)
    for i, pid in enumerate(TEST_PIDS + DEV_PIDS):
        p = root / "slides" / "PrimaryTumor_HE" / f"PrimaryTumor_HE_{pid}.tiff"
        if not p.exists():
            _write_slide(p, i)
    sd = root / "hancock" / "StructuredData"
    sd.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / "blood_data_reference_ranges.json", sd)
    for name in ("clinical_data.json", "pathological_data.json", "blood_data.json"):
        rows = json.loads((FIXTURES / name).read_text())
        extra = [dict(r, patient_id=new) for new, old in SOURCE.items() if new != old
                 for r in rows if str(r["patient_id"]).zfill(3) == old]
        (sd / name).write_text(json.dumps(rows + extra))
    test, dev = mock_questions(TEST_PIDS), mock_questions(DEV_PIDS)
    (root / "manifest.json").write_text(json.dumps({"questions": test}, indent=1))
    (root / "manifest_100.json").write_text(json.dumps({"n_original": len(test), "questions": test + dev}, indent=1))
    return root


def mock_config(cfg: Config, root: str | Path = MOCK_ROOT) -> Config:
    """Copy of `cfg` whose data/cache/output paths point into the mock environment."""
    root = build_mock_env(root)
    c = copy.deepcopy(cfg)
    c.paths.update({"hancock_dir": root / "hancock", "slides_dir": root / "slides", "crops_dir": root / "crops",
                    "analyzer_cache_dir": root / "cache" / "analyzer", "tool_log": root / "logs" / "tool_calls.jsonl",
                    "outputs_dir": root / "outputs", "mtbbench_dir": root / "mtbbench"})
    c.raw = copy.deepcopy(cfg.raw)
    c.raw["agent"]["planner_cache_dir"] = str(root / "cache" / "planner")
    return c


def write_mock_traces(root: str | Path = MOCK_ROOT, cfg: Config | None = None) -> Path:
    """Minimal agent traces (open_slide, analyze_image on the thumbnail and on two crops) for the mock test split.

    One crop's recorded path deliberately does not exist, so replay scripts must regenerate it from the slide id
    and image id. Returns the trace directory.
    """
    from loupe.config import load_config
    from loupe.tools.factory import build_localizer

    root = build_mock_env(root)
    cfg = cfg or mock_config(load_config(), root)
    loc = build_localizer(cfg)
    out = root / "traces" / "agent"
    out.mkdir(parents=True, exist_ok=True)
    for q in mock_questions(TEST_PIDS):
        slide = f"PrimaryTumor_HE_{q['patient_id']}"
        thumb = loc.open_slide(slide)["thumbnail_path"]
        crop = loc.get_crop(slide, "D4", magnification=20)
        ask = "Is there tumor inside or around a nerve?" if q["question_type"] == "HE_invasion" else \
            "Are there keratin pearls?"
        steps = [{"turn": 1, "tool": "open_slide", "args": {"slide_id": slide}, "observation": {"slide_id": slide}},
                 {"turn": 2, "tool": "analyze_image",
                  "args": {"image_id": "thumbnail", "question": "What organ is this?"},
                  "observation": {"image_id": "thumbnail", "answer": "This looks like colon tissue."},
                  "detail": {"image_path": thumb}},
                 {"turn": 3, "tool": "analyze_image", "args": {"image_id": crop["crop_id"], "question": ask},
                  "observation": {"image_id": crop["crop_id"], "answer": "Yes, there is."},
                  "detail": {"image_path": crop["path"]}},
                 {"turn": 4, "tool": "analyze_image", "args": {"image_id": "E5_10x_896", "question": ask},
                  "observation": {"image_id": "E5_10x_896", "answer": "No."},
                  "detail": {"image_path": str(root / "missing" / "E5_10x_896.png")}},
                 {"turn": 5, "tool": "analyze_image", "args": {"image_id": "Z9_10x_896", "question": ask},
                  "observation": {"error": "unknown image_id"}}]
        trace = {"qid": q["qid"], "patient_id": q["patient_id"], "slide_id": slide, "variant": "agent", "steps": steps}
        (out / f"{q['qid']}.json").write_text(json.dumps(trace, indent=1))
    return out
