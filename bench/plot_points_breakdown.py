"""Stacked horizontal bars per tested model: points earned, lost to wrong/partial answers, lost to no answer.

    python bench/plot_points_breakdown.py <per-question workspace> [--evals evals_gptoss] [--exclude 1.b] [--out fig.png]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

EARNED, WRONG, NO_ANSWER = "#5B3A8C", "#C9C2D6", "#E07A2E"
INK, MUTED, SURFACE = "#1A1A1A", "#5A5A5A", "#FCFCFA"
NAMES = {"deepseek-ai_DeepSeek-V4.1-Flash": "DeepSeek-V4.1-Flash", "zai-org_GLM-5.3-Flash": "GLM-5.3-Flash",
         "Qwen_Qwen3.6-35B-A3B": "Qwen3.6-35B", "google_gemma-4-31B-it": "Gemma-4-31B",
         "mistralai_Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small-3.2"}

ap = argparse.ArgumentParser()
ap.add_argument("ws", type=Path)
ap.add_argument("--evals", default="evals_gptoss")
ap.add_argument("--exclude", nargs="*", default=["1.b"])
ap.add_argument("--out", type=Path, default=Path("points_breakdown.png"))
args = ap.parse_args()

mapping = json.loads((args.ws / "mapping.json").read_text(encoding="utf-8"))
qmax = {i["rubric_item"]: i["max_points"]
        for i in json.loads((args.ws / "rubric_manifest.json").read_text(encoding="utf-8"))["items"]
        if i["rubric_item"] not in args.exclude}
total = sum(qmax.values())

rows = []  # (name, earned, wrong, no_answer) in points
for f in sorted((args.ws / args.evals).glob("Exam*.json")):
    entry = mapping[f.stem]
    grades = {g["rubric_item"]: g["awarded_points"] for g in json.loads(f.read_text(encoding="utf-8"))["grades"]}
    earned = sum(grades[q] for q in qmax)
    no_answer = sum(m for q, m in qmax.items() if q in entry["no_answer_items"])
    model = entry["model_dir"].split("_", 1)[1]
    rows.append((NAMES.get(model, model), earned, total - earned - no_answer, no_answer))
rows.sort(key=lambda r: r[1])  # best model on top

plt.rcParams.update({"font.family": "Arial", "font.size": 15, "text.color": INK})
fig, ax = plt.subplots(figsize=(8.4, 4.6), dpi=200)
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)
y = range(len(rows))
seg = dict(height=0.62, edgecolor=SURFACE, linewidth=2)  # 2px surface gap between segments
ax.barh(y, [100 * r[1] / total for r in rows], color=EARNED, label="earned", **seg)
ax.barh(y, [100 * r[2] / total for r in rows], left=[100 * r[1] / total for r in rows], color=WRONG,
        label="wrong / partial", **seg)
ax.barh(y, [100 * r[3] / total for r in rows], left=[100 * (r[1] + r[2]) / total for r in rows], color=NO_ANSWER,
        label="no answer", **seg)

for i, (_, earned, _, no_answer) in enumerate(rows):
    pct = 100 * earned / total
    ax.text(pct - 1.5, i, f"{pct:.0f}%", ha="right", va="center", color="#FFFFFF", fontsize=16, fontweight="bold")
    if no_answer:  # always past the bar end, so every label sits in the same place whatever the segment width
        ax.text(101.5, i, f"{no_answer:g} pts", ha="left", va="center", color="#B4561B", fontsize=14,
                fontweight="bold", clip_on=False)

ax.set_yticks(list(y), [r[0] for r in rows], fontsize=16)
ax.set_xlim(0, 100)
ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], fontsize=13, color=MUTED)
ax.set_xlabel(f"% of {total:g} points", fontsize=14, color=MUTED)
ax.tick_params(axis="y", length=0)
ax.tick_params(axis="x", colors=MUTED)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#BBBBBB")
ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, frameon=False, fontsize=14, handlelength=1.2,
          columnspacing=1.4)
fig.tight_layout()
fig.savefig(args.out, facecolor=SURFACE, bbox_inches="tight")
print(f"wrote {args.out}")
for r in reversed(rows):
    print(f"  {r[0]:<20} earned {r[1]:5.1f}  wrong {r[2]:5.1f}  no answer {r[3]:4.1f}  (of {total:g})")
