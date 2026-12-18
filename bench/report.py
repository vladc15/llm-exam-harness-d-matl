"""Per-exam report from a pages workspace: questions as rows, tested models as columns (mean score over samples), plus
per-sample totals.

    python bench/report.py bench/workspaces/pages/<course>_<exam> [evals_dir_name]   (default: evals)
"""
import collections
import json
import statistics
import sys
from pathlib import Path

ws = Path(sys.argv[1])
evals = ws / (sys.argv[2] if len(sys.argv) > 2 else "evals")
mapping = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))
manifest = json.loads((ws / "rubric_manifest.json").read_text(encoding="utf-8"))
qmax = {i["rubric_item"]: i["max_points"] for i in manifest["items"]}

scores = collections.defaultdict(lambda: collections.defaultdict(list))  # model -> question -> [points]
totals = collections.defaultdict(list)
no_answer = collections.Counter()
for f in sorted(evals.glob("Exam*.json")):
    r = json.loads(f.read_text(encoding="utf-8"))
    model = mapping[f.stem]["model_dir"].split("_", 1)[1]
    no_answer[model] += len(mapping[f.stem]["no_answer_items"])
    for g in r["grades"]:
        scores[model][g["rubric_item"]].append(g["awarded_points"])
    totals[model].append(sum(g["awarded_points"] for g in r["grades"]))

models = sorted(scores)
short = [m.split("_", 1)[-1][:16] for m in models]
print(f"{ws.name}: {len(qmax)} questions, {sum(qmax.values()):g} points; judge results in {evals.name}; "
      f"{sum(len(v) for v in totals.values())} answer sets\n")
print(f"{'question':<10}{'max':>5}" + "".join(f"{s:>18}" for s in short))
for q, mx in qmax.items():
    print(f"{q:<10}{mx:>5g}" + "".join(f"{statistics.mean(scores[m][q]):>18.2f}" if scores[m][q] else f"{'-':>18}" for m in models))
total = sum(qmax.values())
print(f"{'TOTAL':<10}{total:>5g}" + "".join(f"{statistics.mean(totals[m]):>18.1f}" for m in models))
print(f"{'TOTAL %':<10}{'':>5}" + "".join(f"{100 * statistics.mean(totals[m]) / total:>17.0f}%" for m in models))
print(f"{'samples':<10}{'':>5}" + "".join(f"{' / '.join(f'{t:g}' for t in totals[m]):>18}" for m in models))
print(f"{'no-answer':<10}{'':>5}" + "".join(f"{no_answer[m]:>18}" for m in models))
