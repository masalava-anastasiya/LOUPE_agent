"""Result figures from outputs/tables/final_numbers.json (run scripts/final_tables.py first).

PNG; font Calibri if installed, else Carlito (data/fonts/Carlito-*.ttf, metric-compatible), else the matplotlib
default; Stanford red #8C1515 for the highlighted series, gray for context. Writes figures/final_<name>.png
(white background; --transparent for slides):
- main_accuracy.png: test accuracy with 95% Wilson CIs; Lingshu text-only and the majority letter as reference lines
- yes_rate_gap.png: "present" rate on crops from slides with vs without invasion, legacy vs neutral prompts
- invasion_present_absent.png: % correct on invasion-present (6) vs invasion-absent (9) questions per method
- tool_use.png: tool use before (old agent) vs after (routed + Gemini, seed 0)
Usage: python scripts/final_figures.py [--transparent] [--out-dir figures]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from loupe.config import REPO_ROOT  # noqa: E402
from loupe.eval.metrics import wilson_ci  # noqa: E402

RED, GRAY, LIGHT, INK, INK2 = "#8C1515", "#8a8984", "#c9c7c2", "#2e2d29", "#5f5e5a"
OUT = REPO_ROOT / "figures"
TRANSPARENT = False


def setup() -> None:
    for f in (REPO_ROOT / "data" / "fonts").glob("Carlito-*.ttf"):
        font_manager.fontManager.addfont(str(f))
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Calibri", "Carlito") if f in names), plt.rcParams["font.family"])
    plt.rcParams.update({"font.family": family, "font.size": 13, "axes.edgecolor": LIGHT, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 200})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"final_{name}"
    fig.savefig(out, bbox_inches="tight", transparent=TRANSPARENT, facecolor="none" if TRANSPARENT else "white")
    plt.close(fig)
    print("wrote", out)


MAIN = [  # (row in final_numbers, label on the slide)
    ("Record only (Gemini)", "Record only (Gemini)"),
    ("Thumbnail, MedGemma", "Thumbnail, MedGemma"),
    ("Thumbnail, Lingshu", "Thumbnail, Lingshu"),
    ("VLM on fixed crops, Lingshu", "VLM on fixed crops, Lingshu"),
    ("CONCH on fixed crops", "CONCH on fixed crops"),
    ("Old agent", "Old agent"),
    ("Old agent + CONCH", "Old agent + CONCH"),
    ("− screen, no Gemini", "Routed, no screen"),
    ("Routed, no Gemini", "Routed, no Gemini"),
    ("Routed + Gemini (seed 0)", "Routed + Gemini (seed 0)"),
]


def main_accuracy(d: dict) -> None:
    rows = [(lab, d["main"][k]["all"]) for k, lab in MAIN]
    ls = d["main"]["Text only, Lingshu"]["all"]
    maj = next(v["all"] for k, v in d["main"].items() if k.startswith("Majority"))
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for i, (lab, (k, n)) in enumerate(rows):
        lo, hi = wilson_ci(k, n)
        hl = lab.startswith("Routed + Gemini")
        col = RED if hl else GRAY
        ax.barh(i, 100 * k / n, height=0.62, color=col)
        ax.plot([100 * lo, 100 * hi], [i, i], color=INK, lw=1.2)
        ax.text(100 * hi + 1.2, i, f"{100 * k / n:.1f}%", va="center", fontsize=12,
                fontweight="bold" if hl else "normal")
    for x, txt, ls_, ha in ((100 * ls[0] / ls[1], " Lingshu, text only (no image)", "--", "left"),
                            (100 * maj[0] / maj[1], "Always answer B ", ":", "right")):
        ax.axvline(x, color=INK, lw=1.2, ls=ls_)
        ax.text(x, -0.62, txt, ha=ha, va="bottom", fontsize=11, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -1.0)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Test accuracy, % (n = 30; whiskers: 95% Wilson CI)")
    ax.grid(axis="x", color=LIGHT, lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "main_accuracy.png")


def yes_rate_gap(d: dict) -> None:
    rows = []
    for m in ("MedGemma 4B", "Lingshu 7B"):
        for mode in ("legacy", "neutral"):
            x = d["image_models"][m][mode]
            rows.append((f"{m.split()[0]}, {mode} prompt", x["yes_present"], x["yes_absent"], x["gap_pp"]))
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, (_lab, p, a, gap) in enumerate(rows):
        xp, xa = 100 * p[0] / p[1], 100 * a[0] / a[1]
        ax.plot([xa, xp], [i, i], color=LIGHT, lw=3, zorder=1)
        ax.scatter([xa], [i], s=90, color=GRAY, zorder=2, label="Slides without invasion" if i == 0 else None)
        ax.scatter([xp], [i], s=90, color=RED, zorder=2, label="Slides with invasion" if i == 0 else None)
        ax.text(max(xp, xa) + 3, i, f"gap {gap:+.0f} pts", va="center", fontsize=12)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel('Crops answered "invasion present", % (test, old agent\'s crops replayed)')
    ax.grid(axis="x", color=LIGHT, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    save(fig, "yes_rate_gap.png")


INV = ["Thumbnail, Lingshu", "VLM on fixed crops, Qwen3-VL", "VLM on fixed crops, Lingshu", "CONCH on fixed crops",
       "Old agent", "Routed, no Gemini", "Routed + Gemini (seed 0)"]


def invasion(d: dict) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for i, k in enumerate(INV):
        r = d["main"][k]
        p, a = r["inv_present"], r["inv_absent"]
        xp, xa = 100 * p[0] / p[1], 100 * a[0] / a[1]
        ax.plot([xa, xp], [i, i], color=LIGHT, lw=3, zorder=1)
        ax.scatter([xa], [i], s=90, color=GRAY, zorder=2, label="Invasion absent (9 questions)" if i == 0 else None)
        ax.scatter([xp], [i], s=90, color=RED, zorder=2, label="Invasion present (6 questions)" if i == 0 else None)
        ax.text(106, i, f"{p[0]}/6 · {a[0]}/9", va="center", fontsize=12)
    ax.set_yticks(range(len(INV)), INV)
    ax.invert_yaxis()
    ax.set_xlim(-3, 100)
    ax.set_xlabel("Correct, % (test)")
    ax.grid(axis="x", color=LIGHT, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False)
    save(fig, "invasion_present_absent.png")


def tool_use(d: dict) -> None:
    old, new = d["tool_use"]["Old agent"], d["tool_use"]["Routed + Gemini s0"]
    img_old = old["calls_per_q"].get("analyze_image", 0)
    img_new = sum(v for k, v in new["calls_per_q"].items() if k.endswith("inspect"))
    gem_new = sum(v for k, v in new["calls_per_q"].items() if k.startswith("Gemini"))
    panels = [("Tool calls per question\n(chosen by Gemini)", old["total_calls_per_q"], gem_new, "{:.1f}"),
              ("Image-model calls\nper question", img_old, img_new, "{:.1f}"),
              ("Gemini requests\nper question", old["gemini_req_per_q"], new["gemini_req_per_q"], "{:.1f}"),
              ("Forced answers\n(of 30)", old["forced"], new["forced"], "{:.0f}")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6))
    for ax, (title, a, b, f) in zip(axes, panels, strict=True):
        ax.bar([0, 1], [a, b], width=0.6, color=[GRAY, RED])
        for x, v in ((0, a), (1, b)):
            ax.text(x, v, f.format(v), ha="center", va="bottom", fontsize=13)
        ax.set_xticks([0, 1], ["Old\nagent", "Routed\n+ Gemini"])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_ylim(0, max(a, b) * 1.22)
        ax.set_title(title, fontsize=13)
    fig.text(0.5, -0.13, "Test, n = 30; routed agent seed 0. Routed: a fixed pipeline also makes 6.3 calls per "
             "question (record, slide, CONCH screen, 3.2 Lingshu inspections).", ha="center", fontsize=11, color=INK2)
    save(fig, "tool_use.png")


def main() -> None:
    global OUT, TRANSPARENT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--transparent", action="store_true", help="transparent background (slides)")
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    OUT, TRANSPARENT = Path(args.out_dir), args.transparent
    setup()
    d = json.loads((REPO_ROOT / "outputs" / "tables" / "final_numbers.json").read_text())
    main_accuracy(d)
    yes_rate_gap(d)
    invasion(d)
    tool_use(d)


if __name__ == "__main__":
    main()
