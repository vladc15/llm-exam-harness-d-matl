"""Compare two judges' toolkit results on the same anonymised exams, and print the second judge's model x item table.

    python bench/compare_judges.py <ws> <judge_A_dir>[,<extra_dir>...] <judge_B_dir>
"""
import collections
import json
import sys
from pathlib import Path

ws = Path(sys.argv[1])
dirs_a = [ws / d for d in sys.argv[2].split(",")]
dirs_b = [ws / d for d in sys.argv[3].split(",")]
mapping = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))


def load(dirs):
    out = {}
    for d in dirs:
        for f in sorted(d.glob("Exam*.json")):
            out.setdefault(f.stem, json.loads(f.read_text(encoding="utf-8")))
    return out


A, B = load(dirs_a), load(dirs_b)
common = sorted(set(A) & set(B))
crit_total = crit_same = 0
abs_diff = []
item_rows = []
tot_a, tot_b = [], []
for e in common:
    ga = {g["rubric_item"]: g for g in A[e]["grades"]}
    gb = {g["rubric_item"]: g for g in B[e]["grades"]}
    ia, ib = collections.defaultdict(float), collections.defaultdict(float)
    for k in ga:
        crit_total += 1
        crit_same += ga[k]["awarded_points"] == gb[k]["awarded_points"]
        abs_diff.append(abs(ga[k]["awarded_points"] - gb[k]["awarded_points"]))
        it = ".".join(k.split(".")[:2])
        ia[it] += ga[k]["awarded_points"]
        ib[it] += gb[k]["awarded_points"]
        if ga[k]["awarded_points"] != gb[k]["awarded_points"]:
            item_rows.append((e, mapping[e]["model_dir"].split("_", 1)[1], k, ga[k]["awarded_points"], gb[k]["awarded_points"], ga[k]["max_points"]))
    tot_a.append(sum(ia.values()))
    tot_b.append(sum(ib.values()))

print(f"exams judged by both: {len(common)}  (A has {len(A)}, B has {len(B)})")
print(f"criterion-level exact agreement: {crit_same}/{crit_total} = {100 * crit_same / crit_total:.1f}%")
print(f"mean |score difference| per criterion: {sum(abs_diff) / len(abs_diff):.3f} points")
print(f"exam totals (of 22): A mean {sum(tot_a) / len(tot_a):.2f}, B mean {sum(tot_b) / len(tot_b):.2f}")
print("criteria where the judges differ (exam, model, criterion, A, B, max):")
for r in item_rows:
    print("  ", r)

# judge B table over all of its exams
per = collections.defaultdict(lambda: collections.defaultdict(list))
for e, r in B.items():
    model = mapping[e]["model_dir"].split("_", 1)[1]
    got, mx = collections.defaultdict(float), collections.defaultdict(float)
    for g in r["grades"]:
        it = ".".join(g["rubric_item"].split(".")[:2])
        got[it] += g["awarded_points"]
        mx[it] += g["max_points"]
    for it in got:
        per[model][it].append(got[it] / mx[it])
items = sorted({i for m in per.values() for i in m})
print("\njudge B (all its exams): mean % of item points, with sample count")
print(f"{'model':<34}" + "".join(f"{i:>10}" for i in items))
for model in sorted(per):
    print(f"{model:<34}" + "".join(f"{100 * sum(per[model][i]) / len(per[model][i]):>6.0f}%/{len(per[model][i])}" for i in items))
print("human review flagged by B:", [(e, r["human_review_reason"][:80]) for e, r in B.items() if r["human_review_recommended"]] or "none")
