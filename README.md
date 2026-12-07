# LOUPE: an agent that screens, zooms and cites evidence on head and neck cancer slides

LOUPE answers MTBBench tumor-board questions about a patient's HANCOCK H&E whole-slide image and record, and
points to the slide regions behind each answer so a doctor can check them instead of searching the slide.

It is a **routed agent**:
1. A fixed pipeline reads the record, screens the whole slide with a pathology model (CONCH) and zooms into the most
   relevant regions with a medical vision-language model (Lingshu-7B).
2. A decision rule proposes an answer.
3. A language model (Gemini) reviews the evidence and may override the rule, with a reason.

The repository also holds the earlier **unrouted agent**, in which Gemini picks every tool call itself, plus all the
baselines and analyses.

CS286 / BIODS276 final project (Stanford, December 2026).

## How the agent works

```mermaid
flowchart LR
    Q["Question + options<br/>(e.g. Is there vascular invasion?)"] --> R

    subgraph P1["Phase 1: fixed pipeline (router)"]
        direction TB
        R["Router<br/>question type → finding to check"] --> T1["1. Patient record<br/>answer fields withheld"]
        T1 --> T2["2. Open slide<br/>8×8 grid, keep the 8 most tissue-rich cells"]
        T2 --> T3["3. CONCH screen<br/>score the 8 crops (10× type / 20× invasion)<br/>top option or P(present)"]
        T3 --> T4["4. Lingshu inspects the top-3 crops<br/>invasion: asked both ways<br/>(Is there X? / Is this field free of X?)"]
    end

    T4 --> D["Decision rule (frozen on dev)<br/>conch_only, τ = 0.7<br/>→ proposed answer"]

    subgraph P2["Phase 2: Gemini review (text only)"]
        direction TB
        G["Gemini 3.5 Flash-Lite reads the summary<br/>≤ 4 turns, ≤ 4 extra tool calls<br/>(record / inspect)"] --> S{"Agree with<br/>the rule?"}
        S -- yes --> K["keep the proposed answer"]
        S -- "no (reason required)" --> O["override"]
    end

    D --> G
    K --> A["Answer + evidence<br/>cited crops and CONCH score"]
    O --> A
```

- **Gemini never sees images.** Image content reaches it only as text from the tools.
- On the last allowed turn Gemini is forced to call `submit_answer`.
- Code: `src/loupe/agent/router.py` (phases 1–2, rule), `src/loupe/agent/analyzer_prompts.py` (neutral prompts,
  the two-way question), `src/loupe/tools/` (record, slide, CONCH, analyzers).

## Data and setup of the evaluation
- **HANCOCK** (Dörrich et al., 2025): 763 head and neck cancer patients, with clinical, pathology and blood data and
  709 H&E whole slides of the primary tumor.
- **MTBBench** (Vasilev et al., 2025): multiple-choice tumor-board questions on HANCOCK patients. MTBBench ships only
  small preview images, so we use HANCOCK's original slides.
- **Our questions:** the 52 H&E-only questions, 26 on histologic type and 26 on invasion (perineural / vascular /
  lymphovascular).
  - **Dev:** 22 questions, used for every choice (model, rule, threshold).
  - **Test:** 30 questions from 15 patients, report only. No patient is in both sets.

## Baselines

| Method | Gemini | VLM | CONCH | Zoom | Record | What it tests |
|---|---|---|---|---|---|---|
| Majority answer (most common letter on dev) | | | | | | How far does guessing get? |
| VLM on thumbnail (+ blank image, text only) | | ✓ | | | | Does the VLM use the image? |
| Record only | ✓ | | | | ✓ | What does the record reveal? |
| VLM on fixed crops (same 8 crops, majority vote) | | ✓ | | ✓ | | Does zooming help without an agent? |
| CONCH on fixed crops | | | ✓ | ✓ | | How far does a pathology model get? |
| Unrouted agent (Gemini picks every tool) | ✓ | ✓ | | ✓ | ✓ | The earlier design |
| **LOUPE** (routed + Gemini review) | ✓ | ✓ | ✓ | ✓ | ✓ | Does choosing where to look help? |
| LOUPE ablations | | | | | | Which part does the work? |

The VLM rows were run with MedGemma-4B, Qwen3-VL-8B and Lingshu-7B. Lingshu was chosen on dev.

## Results (test, 30 questions)

| Method | Accuracy [95% Wilson CI] | Histologic type (15) | Invasion present (6) | Invasion absent (9) |
|---|---|---|---|---|
| Majority answer (always B) | 56.7% [39.2, 72.6] | 9/15 | 1/6 | 7/9 |
| Record only (Gemini) | 53.3% [36.1, 69.8] | 11/15 | 0/6 | 5/9 |
| VLM, text only (Lingshu, no image) | 70.0% [52.1, 83.3] | 12/15 | 0/6 | 9/9 |
| VLM on thumbnail (Lingshu) | 73.3% [55.6, 85.8] | 13/15 | 0/6 | 9/9 |
| VLM on fixed crops (Lingshu; best of 3 VLMs) | 73.3% [55.6, 85.8] | 11/15 | 2/6 | 9/9 |
| CONCH on fixed crops | 73.3% [55.6, 85.8] | 12/15 | 1/6 | 9/9 |
| Unrouted agent (before) | 56.7% [39.2, 72.6] | 10/15 | 5/6 | 2/9 |
| **LOUPE, seed 0** | **80.0% [62.7, 90.5]** | 12/15 | 6/6 | 6/9 |
| **LOUPE, mean ± SD over 3 Gemini seeds** | **75.6% ± 3.8** | | | |
| LOUPE − Gemini review (rule's answer only) | 73.3% [55.6, 85.8] | 12/15 | 1/6 | 9/9 |
| LOUPE − CONCH screen (regions chosen by tissue amount) | 63.3% [45.5, 78.1] | 12/15 | 2/6 | 5/9 |

**Paired tests** (exact McNemar), LOUPE seed 0:
- vs the unrouted agent: +9/−2, p = 0.065;
- vs LOUPE without Gemini: +5/−3, p = 0.73.

**Stability over 3 Gemini seeds (temperature 1):**
- the same answer in all 3 seeds on 87% of questions;
- Fleiss κ 0.87;
- majority-vote accuracy 76.7%.

`python scripts/final_tables.py` writes the full tables (all three VLMs, text-only and blank-image controls, forced
answers, tool use) to `outputs/tables/final_tables.md` (LaTeX: `final_tables.tex`) and every number to
`outputs/tables/final_numbers.json`.

![Test accuracy with 95% CIs](figures/final_main_accuracy.png)

| Invasion present vs absent per method | "Present" answers: legacy vs neutral prompts |
|---|---|
| ![](figures/final_invasion_present_absent.png) | ![](figures/final_yes_rate_gap.png) |

![Tool use before vs after](figures/final_tool_use.png)

## Analysis and takeaways
1. **Fixed structure beats freedom.** LOUPE scores 75.6% (3 seeds) vs 56.7% for the unrouted agent, which picks its
   own tools.
2. **Most of the gain comes from the pathology foundation model (CONCH).**
   - Without Gemini, LOUPE gives CONCH's answer on all 30 questions.
   - Without the CONCH screen, it drops to 63.3%.
3. **Gemini's review adds little.**
   - Over 3 seeds it overrode the rule 21 times: 11 overrides were right, 9 wrong, and once both answers were wrong.
   - The same 3 invasion-absent questions were wrongly overridden in every seed.
4. **The vision-language models rely more on the question text than on the image.**
   - Lingshu gets 70.0% with no image at all and 73.3% with one.
   - With the answer options rotated, it still gets 20–22 of 30 (partial run), so its prior comes from the option
     wording, not the letter position.
5. **Neutral prompts reduce the yes-bias but don't solve the problem.**
   - On crops from slides without invasion, MedGemma's "present" rate falls from 68.6% to 49.0%, and its wrong-organ
     answers fall from 44.4% to 25.9%.
   - Still, no model reliably tells invasion-present from invasion-absent cases on test.

**Overall:** LOUPE's fixed workflow, built around a pathology-specific model, beats a free-form agent. Its remaining
errors come from vision-language models that still can't reliably read the slide.

### Failure example: why Gemini's overrides are a coin flip

![A wrong override](figures/final_routed_trace_failure.png)

The question is about perineural invasion, which is absent on this slide.
1. CONCH said "absent", but Lingshu said "present" on region E4.
2. Gemini called Lingshu on E4 again. With a fixed finding the tool asks the same two questions, so it returned the
   identical cached answer.
3. Gemini treated the repeat as confirmation and switched to the wrong answer, A) present. This happened in all 3
   seeds.

The same move fixes the answer on another question
([success example](figures/final_routed_trace_success.png)). The trace review found two causes:
- **Repeats:** in seed 0, 25 of Gemini's 36 re-inspections returned a cached answer.
- **The two-way question tilts toward "present":** Lingshu answers "Is this field free of X?" as if it were "Is there
  X?". Only 2 of 29 "absent" readings survive as "absent", while 16 of 21 "present" readings stay "present".

## Limitations and future work
- **Small test set:** 30 questions from 15 patients, so most differences are not statistically significant.
- **Narrow scope:** two H&E question types, one cancer type.
- **Settings tuned on few examples look better than they are:** Lingshu fell from 86.4% (dev) to 73.3% (test).
- **Future work:**
  - more patients, seeds and MTBBench question types (immunohistochemistry, outcome);
  - fine-tune a VLM on labeled pathology crops to separate invasion present from absent;
  - pass Gemini's actual question to the image model, and flag repeated answers so Gemini doesn't treat them as new
    evidence.

## Setup
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env   # fill in GEMINI_API_KEY and HF_TOKEN (never commit .env)
pytest -q && ruff check src scripts tests   # no GPU, network or data needed
```
- MedGemma, CONCH, Qwen3-VL and Lingshu weights come from Hugging Face; MedGemma and CONCH are gated, so accept both
  licenses with the account behind `HF_TOKEN`.
- Running the image models needs a CUDA GPU (we used one NVIDIA L4, 24 GB). The planner runs on Gemini through
  `GEMINI_API_KEY`; the free tier allows a limited number of requests per day, so run Gemini jobs one at a time.
- `python scripts/check_env.py`, `check_gemini.py` and `check_medgemma.py` check the hardware, the Gemini key and
  the model download.

## Reproducing the results
Each script's docstring gives its full usage. Every script accepts `--limit N` for a quick run and `--mock` (where
available) for a run without GPU, network or data. Model outputs are cached under `cache/`, so reruns are cheap.

| Step | Command |
|---|---|
| 1. Questions and slides | `python scripts/select_subset.py && python scripts/build_manifest.py && python scripts/download_slides.py` |
| 2. Unrouted agent (before), all 52 questions | `python scripts/run_agent.py --variants agent --manifest outputs/subset/subset_manifest_100.json --out-root outputs/scale100/agent` |
| 3. VLM on thumbnail / blank image / text only | `python scripts/run_baseline.py --analyzer <model> --modes thumbnail blank_image text_only --manifest outputs/subset/subset_manifest_100.json --out-root outputs/controls` |
| 4. Old prompts replayed (legacy vs neutral) | `python scripts/replay_analyzer.py --traces outputs/scale100/agent/agent/traces --analyzer <model> --prompt-mode {legacy,neutral} --split {dev,test}` |
| 5. CONCH on fixed crops (frozen prompts) | `python scripts/conch_direct.py --split test --frozen configs/conch_frozen.yaml` |
| 6. VLM on fixed crops | `python scripts/vlm_direct.py --split {dev,test} --analyzer <model>` |
| 7. Decision rule, fit on dev only | `python scripts/fit_router.py` (writes `configs/router_frozen.yaml`) |
| 8. LOUPE without / with Gemini | `python scripts/run_agent.py --variants agent_routed --analyzer lingshu_7b [--planner-mode none \| --temperature 1.0 --seed S]` |
| 9. Ablation (no CONCH screen) and record-only | `python scripts/run_agent.py --variants agent_routed_no_screen --planner-mode none --analyzer lingshu_7b`; `python scripts/run_agent.py --variants record_only` |
| 10. Stability across seeds | `python scripts/stability.py --name routed_gemini_seeds --runs outputs/agent/agent_routed_t1_s{0,1,2}_lingshu_7b` |
| 11. Option shift | add `--option-shift K` to steps 3, 5, 6 and 8 (`--out-root outputs/option_shift` for step 3) |
| 12. Tables, error labels, figures | `python scripts/final_tables.py && python scripts/final_figures.py` |
| 13. Example traces | `python scripts/trace_figure.py --qid <qid> --trace-dir outputs/agent/agent_routed_t1_s0_lingshu_7b/traces --out figures/trace_<qid>` |
| Any table | `python scripts/write_report.py --exp {replay,controls,vlm_direct,router,main,record_only,stability,summary}` |

`<model>` is one of `medgemma_4b`, `qwen3vl_8b`, `lingshu_7b` (`configs/analyzers.yaml`). Dev = the 22 questions
after the first 30 in `subset_manifest_100.json`; test = the first 30. Every choice (model, rule, CONCH prompts) is
made on dev; test is only reported.

## Layout
- `src/loupe/`: the package: `data` (HANCOCK records, MTBBench questions), `tools` (record, slide localizer, CONCH,
  VLM analyzers), `agent` (Gemini planner, routed agent, prompts), `baselines`, `eval`.
- `scripts/`: command-line entry points.
- `configs/`: settings, frozen CONCH prompts, analyzer prompts, the decision-rule grid and the frozen rule.
- `tests/`: unit and end-to-end tests with mock models (no GPU, network or data).
- `figures/`: the figures in this README.
- Created when you run the pipeline (not tracked): `data/`, `cache/`, `outputs/`.

## Data
- HANCOCK (CC BY 4.0): https://hancock.research.fau.eu/download. Do not commit data.
- MTBBench (MIT): https://huggingface.co/datasets/EeshaanJain/MTBBench
