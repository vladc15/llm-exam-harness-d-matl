"""Cost analysis: tokens and time per exam attempt, and per point gained, for every judged harness run on the b7 answers.

    python -I bench/cost_analysis.py            # table to stdout, bench/results/cost_analysis.json

For each (harness, exam, model) with a judged harness workspace and its baseline:
- gain: mean exam points over samples, harness minus baseline, on the questions of the harness workspace (H-budget:
  make_figures_b7.budget_gain, which credits only the re-solved cut-off answers);
- cost per exam attempt: the answer files of those questions, summed over questions and averaged over samples. Input
  tokens (page images and text count as input), output tokens (reasoning included), and wall time if the answers were
  given one after another. H-figure adds its describer calls once per exam (descriptions are cached per page and shared by
  every question and sample on that page);
- extra output tokens per point gained, where the gain is positive.
Uses no model calls.
"""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures_b7 import RES, SHORT, budget_gain, grades  # noqa: E402


def slug(name: str) -> str:  # as llm.slug, which needs pymupdf; this script reads only JSON
    return re.sub(r"[^0-9A-Za-z.-]+", "_", name)

BENCH = Path(__file__).resolve().parent
T = "Thermal and Transport Properties"
FULL = {v: k for k, v in SHORT.items()}  # short name -> model dir suffix
DIRS = {"GLM-5.3-Flash": "RCP-AIaaS_zai-org_GLM-5.3-Flash", "Qwen3.6": "RCP-AIaaS_Qwen_Qwen3.6-35B-A3B",
        "Mistral-Small-3.2": "RCP-AIaaS_mistralai_Mistral-Small-3.2-24B-Instruct-2506",
        "Gemma-4": "CSCS-Inference_google_gemma-4-31B-it"}
MECH = [("Mechanik", "Mechanik_FS2022_EN"), ("Mechanik", "Mechanik_HS2022")]
ALL4 = ["GLM-5.3-Flash", "Qwen3.6", "Mistral-Small-3.2", "Gemma-4"]

# harness label, answer-dir suffix, [(course, exam, harness workspaces, baseline workspace)], models, describer?
RUNS = [
    ("H-figure (crops + own description)", "h-figure",
     [(c, x, [f"{c}_{x}__official__r-b7__h-figure__full3__perq", f"{c}_{x}__official__r-b7__h-figure__gemma__perq"],
       f"{c}_{x}__official__r-b7__perq") for c, x in MECH], ALL4, True),
    ("H-figure crops only", "h-figure-crops",
     [(c, x, [f"{c}_{x}__official__r-b7__h-figure-crops__full-glm-qwen__perq",
              f"{c}_{x}__official__r-b7__h-figure-crops__full-mis-gem__v2__perq"],
       f"{c}_{x}__official__r-b7__perq") for c, x in MECH], ALL4, False),
    ("H-figure (crops + own description)", "h-figure",
     [("Chemie II", "Chemie_II_2023_FS_nosol", ["Chemie II_Chemie_II_2023_FS_nosol__official__r-b7__h-figure__perq"],
       "Chemie II_Chemie_II_2023_FS_nosol__official__r-b7__perq")], ["GLM-5.3-Flash", "Qwen3.6", "Mistral-Small-3.2"], True),
    ("H-rag (strict guard, k=4)", "h-rag-noexams",
     [(T, "TTP_2023FS", [f"{T}_TTP_2023FS__official__r-b7__h-rag-noexams__perq"], f"{T}_TTP_2023FS__official__r-b7__base-mq__perq"),
      (T, "TTP_2022HS", [f"{T}_TTP_2022HS__official__r-b7__h-rag-noexams__perq"], f"{T}_TTP_2022HS__official__r-b7__perq")],
     ["Mistral-Small-3.2", "Qwen3.6"], False),
    ("H-tools (Python sandbox)", "h-tools",
     [(T, "TTP_2023FS", [f"{T}_TTP_2023FS__official__r-b7__h-tools__perq"], f"{T}_TTP_2023FS__official__r-b7__base-mq__perq"),
      ("Physik I", "Physik_I_2021HS", ["Physik I_Physik_I_2021HS__official__r-b7__h-tools__perq"],
       "Physik I_Physik_I_2021HS__official__r-b7__perq")], ["Mistral-Small-3.2", "Qwen3.6"], False),
]
# H-budget: (course, exam, baseline workspace suffix) as in make_figures_b7.fig_gains
BUDGET = [("Mechanik", "Mechanik_FS2022_EN", "__perq"), ("Mechanik", "Mechanik_HS2022", "__k1__perq"),
          ("Chemie II", "Chemie_II_2023_FS_nosol", "__k1__perq")]


def merged(names):
    g, q = {}, {}
    for n in names:
        gg, qq = grades(n)
        if gg:
            g.update(gg)
            q.update(qq)
    return g, q


def mean_points(g, qs, model):
    tots = [sum(v.get(x, 0.0) for x in qs) for (m, s), v in g.items() if m == model and set(v) >= set(qs)]
    return st.mean(tots) if tots else None, len(tots)


# Mistral's gateway server changed between b7 (2026-11-09, vLLM 0.32.0) and the H-figure runs (from 2026-11-29,
# vLLM 0.34.0-tp2), and the same prompt scores higher on the new one. Where a same-server baseline exists it is used.
SAME_SERVER_BASE = {("Mistral-Small-3.2", "Mechanik_FS2022_EN"): "b9", ("Mistral-Small-3.2", "Mechanik_HS2022"): "b9"}


def answer_dir(course, exam, model, suffix, run="b7"):
    return RES / DIRS[model] / f"{course}__{exam}__pages__official__r-{run}{'__' + suffix if suffix else ''}"


def servers(d: Path) -> set:
    """the gateway server fingerprints of the answers in an answer dir (None = unsolved stubs, ignored)"""
    out = set()
    for f in d.glob("*__k*.json"):
        fp = json.loads(f.read_text(encoding="utf-8")).get("system_fingerprint")
        if fp:
            out.add(fp)
    return out


def answer_cost(course, exam, model, suffix, qs, samples, run="b7"):
    """per exam attempt: input tokens, output tokens, seconds; answers of questions qs, mean over samples"""
    d = answer_dir(course, exam, model, suffix, run)
    ids = {re.sub(r"[^0-9A-Za-z]+", "_", x) for x in qs}
    tin = tout = sec = 0.0
    for f in d.glob("*__k*.json"):
        stem, k = f.name.rsplit("__k", 1)
        if stem not in ids or int(k.split(".")[0]) > samples:
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        tin += r["usage"]["input_tokens"]
        tout += r["usage"]["output_tokens"]
        sec += r.get("elapsed_seconds") or 0.0
    return tin / samples, tout / samples, sec / samples


def rescue_cost(course, exam, model):
    """H-budget's extra cost per exam attempt: the rescue calls (second call) of the answers it rescued. The first call
    is the same request as the baseline's, so it is not counted twice."""
    d = RES / DIRS[model] / f"{course}__{exam}__pages__official__r-b7__h-budget"
    tin = tout = sec = 0.0
    for f in d.glob("*__k*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "rescue" in r:
            sc = r["rescue"]["second_call"]
            tin += sc["usage"]["input_tokens"]
            tout += sc["usage"]["output_tokens"]
            sec += sc.get("elapsed_seconds") or 0.0
    return tin / 3, tout / 3, sec / 3


def describer_cost(course, exam, model):
    ref = json.loads((BENCH / "reference_llm" / course / f"{exam}__official.json").read_text(encoding="utf-8"))
    stem = slug(Path(ref["source_pdf"]).stem)
    tin = tout = sec = 0.0
    for f in (RES / "_figure_descriptions" / DIRS[model]).glob(f"{stem}__p*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        tin += r["usage"]["input_tokens"]
        tout += r["usage"]["output_tokens"]
        sec += r.get("elapsed_seconds") or 0.0
    return tin, tout, sec


def main():
    rows = []
    for label, suffix, exams, models, desc in RUNS:
        for course, exam, arm_ws, base_ws in exams:
            ga, qa = merged(arm_ws)
            gb, _ = grades(base_ws)
            if not ga or not gb:
                continue
            qs, total = list(qa), sum(qa.values())
            for m in models:
                run = SAME_SERVER_BASE.get((m, exam), "b7")
                gbm = grades(f"{course}_{exam}__official__r-{run}__perq")[0] if run != "b7" else gb
                pa, na = mean_points(ga, qs, m)
                pb, nb = mean_points(gbm, qs, m)
                if pa is None or pb is None:
                    continue
                n = min(na, nb, 3)
                b = answer_cost(course, exam, m, "", qs, n, run)
                sb, sa = servers(answer_dir(course, exam, m, "", run)), servers(answer_dir(course, exam, m, suffix))
                a = answer_cost(course, exam, m, suffix, qs, n)
                if desc:
                    dc = describer_cost(course, exam, m)
                    a = tuple(x + y for x, y in zip(a, dc))
                rows.append({"harness": label, "exam": exam, "model": m, "questions": len(qs), "points": total,
                             "samples": n, "gain_points": pa - pb, "gain_pct": 100 * (pa - pb) / total,
                             "baseline_run": run, "server_mismatch": sb != sa, "servers": [sorted(sb), sorted(sa)],
                             "base_in": b[0], "base_out": b[1], "base_sec": b[2],
                             "arm_in": a[0], "arm_out": a[1], "arm_sec": a[2]})
    for course, exam, base in BUDGET:
        buds = [f"{course}_{exam}__official__r-b7__h-budget{s}__perq" for s in ("", "-early", "-glm")]
        _, qfull = grades(f"{course}_{exam}__official__r-b7__perq")
        for m in ALL4:
            for bud in buds:
                v = budget_gain(course, exam, f"{course}_{exam}__official__r-b7{base}", bud, m)
                if v is None:
                    continue
                total = sum(qfull.values())
                b = answer_cost(course, exam, m, "", list(qfull), 3)
                a = tuple(x + y for x, y in zip(b, rescue_cost(course, exam, m)))
                rows.append({"harness": "H-budget (rescue cut-off answers)", "exam": exam, "model": m,
                             "baseline_run": "b7", "server_mismatch": False,
                             "questions": len(qfull), "points": total, "samples": 3,
                             "gain_points": v * total / 100, "gain_pct": v,
                             "base_in": b[0], "base_out": b[1], "base_sec": b[2],
                             "arm_in": a[0], "arm_out": a[1], "arm_sec": a[2]})
                break
    for r in rows:
        extra = r["arm_in"] + r["arm_out"] - r["base_in"] - r["base_out"]
        r["extra_tokens"] = extra
        r["extra_tokens_per_point"] = extra / r["gain_points"] if r["gain_points"] >= 1.0 and extra > 0 else None
        r["cost_ratio_total_tokens"] = (r["arm_in"] + r["arm_out"]) / max(1.0, r["base_in"] + r["base_out"])
    (RES / "cost_analysis.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{'harness':36} {'exam':24} {'model':18} {'gain':>14} {'tokens k':>13} {'x':>5} {'out k':>11} "
          f"{'min':>9} {'k tok/pt':>9}")
    for r in rows:
        ppt = (f"{r['extra_tokens_per_point'] / 1000:.1f}" if r["extra_tokens_per_point"] is not None
               else ("cheaper" if r["extra_tokens"] <= 0 and r["gain_points"] >= 1.0 else "-"))
        print(f"{'!' if r['server_mismatch'] else ' '}{r['harness'][:35]:35} {r['exam'][:24]:24} {r['model']:18} {r['gain_pct']:+5.1f}% {r['gain_points']:+5.1f}pt "
              f"{(r['base_in'] + r['base_out']) / 1e3:5.0f}->{(r['arm_in'] + r['arm_out']) / 1e3:<6.0f} "
              f"{r['cost_ratio_total_tokens']:5.2f} {r['base_out'] / 1e3:4.0f}->{r['arm_out'] / 1e3:<5.0f} "
              f"{r['base_sec'] / 60:3.0f}->{r['arm_sec'] / 60:<4.0f} {ppt:>9}")


if __name__ == "__main__":
    main()
