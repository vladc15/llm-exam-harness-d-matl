"""Aggregate judge results (toolkit evals/*.json) into a model x item table, de-anonymised via mapping.json.

    python bench/aggregate.py bench/workspaces/Mechanik_FS2022 [more result dirs ...]

Reads <ws>/evals plus any extra result directories (e.g. evals_dpi100). Item score = sum of its criteria; the table shows
mean item score as a percentage of the item maximum over the samples that were judged, with the sample count.
"""
import collections
import json
import sys
from pathlib import Path

ws = Path(sys.argv[1])
dirs = [ws / "evals"] + [Path(p) for p in sys.argv[2:]]
mapping = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))

per = collections.defaultdict(lambda: collections.defaultdict(list))  # model -> item -> [fraction per sample]
totals = collections.defaultdict(list)  # model -> [exam total fraction]
review = []
seen = set()
for d in dirs:
    for f in sorted(d.glob("Exam*.json")):
        if f.stem in seen:
            continue
        seen.add(f.stem)
        r = json.loads(f.read_text(encoding="utf-8"))
        model = mapping[f.stem]["model_dir"].split("_", 1)[1]
        items = collections.defaultdict(lambda: [0.0, 0.0])
        for g in r["grades"]:
            item = ".".join(g["rubric_item"].split(".")[:2])
            items[item][0] += g["awarded_points"]
            items[item][1] += g["max_points"]
        for item, (got, mx) in items.items():
            per[model][item].append(got / mx)
        totals[model].append(sum(v[0] for v in items.values()) / sum(v[1] for v in items.values()))
        if r["human_review_recommended"]:
            review.append((f.stem, model, r["human_review_reason"][:120]))

item_ids = sorted({i for m in per.values() for i in m})
print(f"judged exams: {len(seen)} of {len(mapping)}  (missing: {sorted(set(mapping) - seen)})\n")
print(f"{'model':<34}" + "".join(f"{i:>10}" for i in item_ids) + f"{'total':>10}")
for model in sorted(per):
    row = "".join(f"{100 * sum(per[model][i]) / len(per[model][i]):>6.0f}%/{len(per[model][i])}" if i in per[model] else f"{'-':>10}"
                  for i in item_ids)
    print(f"{model:<34}{row}{100 * sum(totals[model]) / len(totals[model]):>8.0f}%")
print("\nhuman review recommended by the judge:", review or "none")
