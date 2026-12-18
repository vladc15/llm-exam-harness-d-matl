"""Qwen3.8 vs gpt-oss-120b on the same answers (docs/harness-experiments.md, section 8.10).

For every per-question workspace graded by both judges (evals/ and evals_gptoss/): how often they give the same grade,
how often they differ by half the question's points or more, which judge is higher, per exam and per answering model,
and the largest disagreements with both judges' explanations (-v). Mechanik 1.b is left out, as in every Mechanik score.

    python -I -X utf8 bench/judge_agreement.py [-v]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

WS = Path(__file__).resolve().parent / "workspaces" / "pages"


def load():
    rows = []  # (exam, workspace, model_dir, sample, question, max, qwen, gptoss, qwen_expl, gptoss_expl)
    for ws in sorted(WS.glob("*__perq")):
        if not ((ws / "evals").is_dir() and (ws / "evals_gptoss").is_dir() and (ws / "mapping.json").exists()):
            continue
        exam = "Chemie II" if ws.name.startswith("Chemie") else "Mechanik"
        for ex, v in json.loads((ws / "mapping.json").read_text(encoding="utf-8")).items():
            a, b = ws / "evals" / f"{ex}.json", ws / "evals_gptoss" / f"{ex}.json"
            if not (a.exists() and b.exists()):
                continue
            ga = {g["rubric_item"]: g for g in json.loads(a.read_text(encoding="utf-8"))["grades"]}
            gb = {g["rubric_item"]: g for g in json.loads(b.read_text(encoding="utf-8"))["grades"]}
            for q in ga:
                if q not in gb or (exam == "Mechanik" and q == "1.b"):
                    continue
                rows.append((exam, ws.name, v.get("model_dir", "?"), v.get("sample"), q, ga[q]["max_points"],
                             ga[q]["awarded_points"], gb[q]["awarded_points"], ga[q].get("explanation", ""),
                             gb[q].get("explanation", "")))
    return rows


def summary(rs, label):
    n = len(rs)
    exact = sum(r[6] == r[7] for r in rs)
    big = sum(abs(r[6] - r[7]) >= 0.5 * r[5] for r in rs)
    qhi = sum(r[6] > r[7] for r in rs)
    ghi = sum(r[7] > r[6] for r in rs)
    print(f"{label:<44} n={n:>4} | same grade {100 * exact / n:5.1f}% | differ by >= half the question "
          f"{100 * big / n:4.1f}% | Qwen higher {qhi:>3}, gpt-oss higher {ghi:>3} | "
          f"Qwen - gpt-oss total {sum(r[6] - r[7] for r in rs):+.1f}")


def main():
    rows = load()
    for exam in ("Mechanik", "Chemie II"):
        summary([r for r in rows if r[0] == exam], f"ALL {exam}")
    print()
    by = defaultdict(list)
    for r in rows:
        by[(r[0], r[2].split("_")[-1])].append(r)
    for k in sorted(by):
        summary(by[k], f"{k[0]} · {k[1][:30]}")
    print("\nlargest single-question disagreements:")
    for r in sorted(rows, key=lambda r: -abs(r[6] - r[7]))[:8]:
        print(f"  {r[0]:<9} {r[2][-28:]:<28} k{r[3]} {r[4]:<4} max {r[5]:g}: Qwen {r[6]:g} vs gpt-oss {r[7]:g}")
        if "-v" in sys.argv:
            print(f"      Qwen:    {r[8][:260]}")
            print(f"      gpt-oss: {r[9][:260]}")


if __name__ == "__main__":
    main()
