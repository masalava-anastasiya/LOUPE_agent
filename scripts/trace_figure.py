"""Publication figure of one agent trace (NeurIPS full width, 5.5 in; all text >= 7 pt).

Top row: slide thumbnail with the 8x8 grid, the zoomed cells outlined and the true crop regions
drawn to scale; then up to 4 crops. Crops shown = those cited in the agent's evidence (max 3) plus
the first analyzed crop whose MedGemma answer does NOT affirm (so contrary evidence is visible).
Bottom: question, MedGemma's answer per shown crop, the agent's answer, ground truth and the two
comparison methods' answers.

Usage: python scripts/trace_figure.py [--qid hancock_176_q01] [--out outputs/figures/agent_trace]
       (default qid: the 'success' trace from outputs/qualitative/selection.json)
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import textwrap

from loupe.agent.trace import local_path
from loupe.config import REPO_ROOT, load_config, set_seed
from loupe.eval.error_analysis import affirms

logger = logging.getLogger("trace_figure")
INK, INK2, GRID, BLUE, GRAY = "#0b0b0b", "#52514e", "#c3c2b7", "#2a78d6", "#8a8984"
FS = 7  # minimum font size (pt) at final size
WRAP = 100  # characters per line of 7-pt regular text across 5.5 in
WRAP_BOLD = 88  # bold glyphs are wider
PREFIX = re.compile(r"^(based on (the )?(provided )?(microscopic |high-power |high-magnification )?(image|view|field)"
                    r"[^,]*,\s*)", re.I)


def short_answer(ans: str, n: int = 150) -> str:
    """Drop the 'Based on the provided image,' preamble and truncate."""
    a = PREFIX.sub("", ans.strip().replace("**", ""))
    a = a[0].upper() + a[1:] if a else a
    return a if len(a) <= n else a[: n - 1].rsplit(" ", 1)[0] + "…"


def pick_crops(trace: dict, k: int = 4) -> list[dict]:
    """Evidence-cited analyzed crops (<= k-1) + first non-affirming analyzed crop, in call order."""
    analyzed = [s for s in trace["steps"] if s["tool"] == "analyze_image"
                and s["args"]["image_id"] != "thumbnail" and (s.get("observation") or {}).get("answer")]
    ev = " ".join(trace["final"]["evidence"])
    cited = [s for s in analyzed if s["args"]["image_id"] in ev][: k - 1]
    contrary = next((s for s in analyzed if not affirms(s["observation"]["answer"]) and s not in cited), None)
    chosen = cited + ([contrary] if contrary else [])
    chosen += [s for s in analyzed if s not in chosen][: k - len(chosen)]
    order = {id(s): i for i, s in enumerate(trace["steps"])}
    return sorted(chosen, key=lambda s: order[id(s)])


def crop_regions(trace: dict) -> dict[str, dict]:
    """image_id -> {path, region_in_level0, cell_id} from get_crop steps."""
    return {s["observation"]["image_id"]: {"path": s["detail"]["path"], "region": s["detail"]["region_in_level0"],
                                           "cell": s["detail"]["cell_id"]}
            for s in trace["steps"] if s["tool"] == "get_crop" and (s.get("detail") or {}).get("path")}


def routed_view(trace: dict, q: dict, k: int = 4) -> tuple[list[dict], set[str], list[tuple[str, str, str]], str]:
    """Routed-agent trace -> crops to show, highlighted ids, text lines, title of the agent line.
    Shown: the pipeline's inspected crops (first k distinct); highlighted = crops whose id Gemini cited in its
    override reason or rationale. Text: CONCH screen, Lingshu's verdict per crop, Gemini's review and answer."""
    ins = [s for s in trace["steps"] if s["tool"] == "inspect" and (s.get("detail") or {}).get("crop")
           and "answer" in (s.get("observation") or {})]
    shown, seen = [], set()
    for s in ins:
        iid = s["observation"]["image_id"]
        if iid not in seen and len(shown) < k:
            seen.add(iid)
            shown.append(s)
    f = trace["final"]
    said = " ".join([f.get("override_reason") or "", f.get("rationale") or ""] + list(f.get("evidence") or []))
    cells = set(re.findall(r"\b[A-H][1-8]\b", said))
    hl = {s["observation"]["image_id"] for s in shown
          if s["observation"]["image_id"] in said or s["detail"]["crop"]["cell_id"] in cells}
    lines: list[tuple[str, str, str]] = []
    for s in trace["steps"]:
        if s["tool"] == "screen_slide" and s.get("actor") == "router":
            o = s["observation"]
            txt = (f"CONCH screen ({o['finding']}): top option {o['top_option']}" if o.get("top_option") else
                   f"CONCH screen ({o['finding']}): P(present) = {o['aggregated_score']:.2f} → {o['decision']}")
            lines.append((txt, BLUE, "normal"))
    for n, s in enumerate(shown):
        o = s["observation"]
        reask = sum(x["observation"]["image_id"] == o["image_id"] for x in ins if x.get("actor") != "router")
        tag = f"verdict {o.get('verdict')}" + (f"; Gemini re-asked ×{reask}, same answer" if reask else "")
        body = re.split(r"\n?\s*FINAL\s*:", o["answer"])[0].strip()
        last = re.split(r"(?<=[.!?])\s+", body)[-1]
        fin = re.findall(r"FINAL\s*:\s*([A-Z ]+)", o["answer"])
        txt = f"({chr(97 + n)}) Lingshu [{tag}]: “… {short_answer(last, 170)} FINAL: {fin[-1].strip() if fin else '?'}”"
        lines += [(w, INK if o["image_id"] in hl else INK2, "normal")
                  for w in textwrap.wrap(txt, WRAP, subsequent_indent="      ")]
    rule = f.get("rule_answer")
    if f.get("overridden"):
        why = short_answer(f.get("override_reason") or "", 200)
        txt = f"Gemini overrode the rule ({rule}) on its forced last turn: “{why}”"
    else:
        txt = f"Gemini kept the rule's answer ({rule})."
    lines.append(("", INK, "normal"))
    lines += [(w, INK, "normal") for w in textwrap.wrap(txt, WRAP)]
    c = trace["counts"]
    head = (f"Routed agent + Gemini ({c.get('gemini_requests', c['turns'])} Gemini requests, "
            f"{c['tool_calls']} extra calls)")
    return shown, hl, lines, head


def old_view(trace: dict, q: dict, qid: str, args, lines: list) -> tuple[list, dict, list, str]:
    """Old-agent trace (analyze_image + get_crop): text lines, crop regions, shown crops, cited evidence."""
    preds = {m: {json.loads(x)["qid"]: json.loads(x) for x in (REPO_ROOT / p).read_text().splitlines()}[qid]
             for m, p in {"thumb": "outputs/baseline_thumbnail/predictions.jsonl",
                          "noloc": "outputs/agent/agent_no_localizer/predictions.jsonl",
                          "agent": "outputs/agent/agent/predictions.jsonl"}.items()}
    regions = crop_regions(trace)
    shown = pick_crops(trace, args.limit or 4)
    ev = " ".join(trace["final"]["evidence"])
    for k, s in enumerate(shown):
        tag = "cited" if s["args"]["image_id"] in ev else "not cited"
        txt = f"({chr(97 + k)}) MedGemma [{tag}]: “{short_answer(s['observation']['answer'])}”"
        lines += [(w, INK if tag == "cited" else INK2, "normal")
                  for w in textwrap.wrap(txt, WRAP, subsequent_indent="      ")]
    gt, ans = q["answer_letter"], trace["final"]["answer"]
    verdict = "✓ correct" if ans == gt else "✗ wrong"
    agent_line = (f"Agent ({trace['counts']['turns']} turns, {trace['counts']['tool_calls']} tool calls): "
                  f"{ans}) {q['options'].get(ans, '?')}  ·  Ground truth: {gt}) {q['options'][gt]}  {verdict}")
    mark = lambda k: "✓" if preds[k]["correct"] else "✗"  # noqa: E731
    other_line = (f"Without zooming: thumbnail-only MedGemma → {preds['thumb']['parsed']} ({mark('thumb')});  "
                  f"agent without localizer → {preds['noloc']['parsed']} ({mark('noloc')})")
    conch_steps = [s for s in trace["steps"]
                   if s["tool"] == "classify_crop" and (s.get("observation") or {}).get("scores")]
    if conch_steps:  # CONCH forced-choice scores, after the MedGemma answers
        other_line += f";  full agent without CONCH → {preds['agent']['parsed']} ({mark('agent')})"
        for s in conch_steps:
            sc = sorted(s["observation"]["scores"].items(), key=lambda kv: -kv[1])
            txt = f"CONCH on {s['args']['image_id']}: " + ", ".join(f"“{k}” {v:.2f}" for k, v in sc[:3])
            lines += [(w, BLUE, "normal") for w in textwrap.wrap(txt, WRAP, subsequent_indent="      ")]
    lines.append(("", INK, "normal"))
    lines += [(w, INK, "bold") for w in textwrap.wrap(agent_line, WRAP_BOLD)]
    lines += [(w, INK2, "normal") for w in textwrap.wrap(other_line, WRAP)]
    return lines, regions, shown, ev


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="max crops shown (default 4)")
    ap.add_argument("--qid", default=None)
    ap.add_argument("--variant", default="agent")
    ap.add_argument("--trace-dir", default=None, help="traces folder (default outputs/agent/<variant>/traces)")
    ap.add_argument("--out", default="outputs/figures/agent_trace")
    ap.add_argument("--compact", action="store_true", help="images only (no text panel), for tight page budgets")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    set_seed(args.seed if args.seed is not None else cfg.seed)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    from PIL import Image

    plt.rcParams.update({"font.size": FS, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    qid = args.qid or json.loads((REPO_ROOT / "outputs/qualitative/selection.json").read_text())["selected"]["success"]
    tdir = REPO_ROOT / (args.trace_dir or f"outputs/agent/{args.variant}/traces")
    trace = json.loads((tdir / f"{qid}.json").read_text())
    manifest = json.loads((REPO_ROOT / "outputs/subset/subset_manifest.json").read_text())["questions"]
    q = next(x for x in manifest if x["qid"] == qid)
    opened = next(s for s in trace["steps"] if s["tool"] == "open_slide")["detail"]
    thumb = Image.open(local_path(opened["thumbnail_path"])).convert("RGB")
    W0, H0 = opened["level0_size"]
    opts = " ".join(f"{k}) {v}." for k, v in q["options"].items())
    lines = [(w, INK, "bold") for w in textwrap.wrap("Q: " + q["stem"], WRAP_BOLD)]
    lines += [(w, INK2, "normal") for w in textwrap.wrap(textwrap.shorten("Options: " + opts, 2 * WRAP - 5), WRAP)]
    lines.append(("", INK, "normal"))
    if trace.get("routing"):  # routed agent: pipeline inspections + Gemini review
        steps, hl, rlines, head = routed_view(trace, q, args.limit or 4)
        regions = {s["observation"]["image_id"]: {"path": s["detail"]["crop"]["path"],
                                                  "region": s["detail"]["crop"]["region_in_level0"],
                                                  "cell": s["detail"]["crop"]["cell_id"]} for s in steps}
        shown = [{"args": {"image_id": s["observation"]["image_id"]}, "observation": s["observation"]} for s in steps]
        ev = " ".join(sorted(hl))
        gt, ans = q["answer_letter"], trace["final"]["answer"]
        lines += rlines + [("", INK, "normal")]
        lines += [(w, INK, "bold") for w in textwrap.wrap(
            f"{head}: {ans}) {q['options'].get(ans, '?')}  ·  Ground truth: {gt}) {q['options'][gt]}  "
            f"{'✓ correct' if ans == gt else '✗ wrong'}", WRAP_BOLD)]
        cmp_ = {"CONCH on fixed crops": "outputs/conch/test/frozen/predictions.jsonl",
                "routed, no Gemini": "outputs/agent/agent_routed_noplanner_lingshu_7b/predictions.jsonl",
                "old agent": "outputs/agent/agent/predictions.jsonl"}
        parts = []
        for name, path in cmp_.items():
            pr = {json.loads(x)["qid"]: json.loads(x) for x in (REPO_ROOT / path).read_text().splitlines()}.get(qid)
            if pr:
                parts.append(f"{name} → {pr.get('parsed', pr.get('predicted'))} ({'✓' if pr['correct'] else '✗'})")
        lines += [(w, INK2, "normal") for w in textwrap.wrap(";  ".join(parts), WRAP)]
    else:
        lines, regions, shown, ev = old_view(trace, q, qid, args, lines)
    line_in, gap_in, top_in = 0.135, 0.07, 2.05  # inches per text line, per blank line, image row
    text_in = sum(line_in if t else gap_in for t, _, _ in lines) + 0.08
    if args.compact:
        lines, text_in = [], 0.001
    fig = plt.figure(figsize=(5.5, top_in + text_in))
    gs = fig.add_gridspec(2, 5, height_ratios=[top_in, text_in], width_ratios=[1.25, 1, 1, 1, 1], hspace=0.0,
                          wspace=0.06, left=0.01, right=0.99, top=0.97, bottom=0.0)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(thumb)
    tw, th = thumb.size
    rows, cols = opened["grid"]["rows"], opened["grid"]["cols"]
    for i in range(1, rows):
        ax.axhline(i * th / rows, color=GRID, lw=0.4)
    for j in range(1, cols):
        ax.axvline(j * tw / cols, color=GRID, lw=0.4)
    used = {regions[s["args"]["image_id"]]["cell"] for s in shown if s["args"]["image_id"] in regions}
    for cell in sorted({r["cell"] for r in regions.values()}):
        r, c = ord(cell[0]) - 65, int(cell[1:]) - 1
        ax.add_patch(mpatches.Rectangle((c * tw / cols, r * th / rows), tw / cols, th / rows, fill=False,
                                        ec=BLUE if cell in used else GRAY, lw=1.0 if cell in used else 0.6))
        if cell in used:  # label inside the cell's top-left corner so neighbouring labels never collide
            ax.text(c * tw / cols + 2, r * th / rows + 2, cell, color=BLUE, ha="left", va="top", fontsize=FS,
                    fontweight="bold", bbox={"facecolor": "white", "alpha": 0.75, "pad": 0.5, "lw": 0})
    for s in shown:
        reg = regions.get(s["args"]["image_id"], {}).get("region")
        if reg:
            ax.add_patch(mpatches.Rectangle((reg["x"] * tw / W0, reg["y"] * th / H0), reg["w"] * tw / W0,
                                            reg["h"] * th / H0, fill=True, color=BLUE, alpha=0.9, lw=0))
    ax.set_title("Thumbnail + 8×8 grid", fontsize=FS, color=INK2, pad=2)
    ax.axis("off")
    for k, s in enumerate(shown):
        iid = s["args"]["image_id"]
        a = fig.add_subplot(gs[0, k + 1])
        a.imshow(Image.open(local_path(regions[iid]["path"])).convert("RGB"))
        a.set_xticks([])
        a.set_yticks([])
        col = BLUE if iid in ev else GRAY
        for sp in a.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.4 if iid in ev else 0.8)
        mag = iid.split("_")[1]
        a.set_title(f"({chr(97 + k)}) {iid.split('_')[0]} @ {mag}", fontsize=FS, color=INK if iid in ev else INK2,
                    pad=2)

    tx = fig.add_subplot(gs[1, :])
    tx.axis("off")
    y = 1.0
    for text, color, weight in lines:
        tx.text(0.005, y, text, fontsize=FS, color=color, fontweight=weight, va="top", transform=tx.transAxes)
        y -= (line_in if text else gap_in) / text_in
    out = REPO_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    logger.info("wrote %s.{pdf,png} for %s (crops %s)", out, qid, [s["args"]["image_id"] for s in shown])


if __name__ == "__main__":
    main()
