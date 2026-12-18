"""Figure 11 updated (no model calls): what each harness gains and what it costs in tokens, with

  * both judges (Qwen3.8 dot, gpt-oss diamond) where gpt-oss graded the harness run,
  * Mistral against a baseline from the same gateway build as the harness answers: where the harness ran on another
    build than the b7 baseline (benchmark-6-exams.md 4.2), the meta re-run of the plain model (c000, 2 samples) on the
    new build is the control. The b9 re-run that fig 11 used for Mechanik is not in this checkout; c000 covers all six
    exams, so Mechanik, TTP and Physik I are treated the same way.

Same rows, pooling (Mechanik = FS2022 + HS2022, 196 points) and cost convention as cost_analysis.py / make_figure_cost.py
(tokens = input + output of the arm over the baseline's, describer calls included, H-budget only its rescue calls).

    python -I bench/make_figure_cost_two_judges.py          ->  results/figures/11b_cost_vs_gain_two_judges.*
"""
from __future__ import annotations

import collections
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cost_analysis as C  # noqa: E402
from make_figures import AXIS, HCOL, INK2, NEUTRAL, VIOLET, footnote, plt, save, BLUE, ORANGE  # noqa: E402
from make_figures_b7 import grades  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

JUDGES = ("evals", "evals_gptoss")  # Qwen3.8, gpt-oss-120b
HARN = [("H-figure crops only", "H-figure, crops only", VIOLET, ""),
        ("H-figure (crops + own description)", "H-figure, crops + own description", VIOLET, "////"),
        ("H-budget (rescue cut-off answers)", "H-budget", HCOL["H-budget"], ""),
        ("H-rag (strict guard, k=4)", "H-rag", HCOL["H-rag"], ""),
        ("H-tools (Python sandbox)", "H-tools", HCOL["H-tools"], "")]
import wrapup_analysis as W  # noqa: E402

MODEL = {m: W.disp(m) for m in W.MODELS}
EXAM = {"Mechanik_FS2022_EN": "Mechanik", "Mechanik_HS2022": "Mechanik", "Chemie_II_2023_FS_nosol": "Chemie II",
        "TTP_2023FS": "TTP 23FS", "TTP_2022HS": "TTP 22HS", "Physik_I_2021HS": "Physik I"}
MISTRAL = "Mistral-Small-3.2"


def merged(names, ev):
    g, q = {}, {}
    for n in names:
        gg, qq = grades(n, ev)
        if gg:
            g.update(gg)
            q.update(qq)
    return g, q


def control_ws(course, exam):
    return f"{course}_{exam}__official__r-b7__h-meta-c000_baseline__s2__perq"


def budget_gain(c, x, base_ws, bud_ws, model, ev):
    """as make_figures_b7.budget_gain, for either judge: gain in % of the exam over the samples both graded"""
    bud, q = grades(bud_ws, ev)
    base, bq = grades(base_ws, ev)
    if not bud or not base or not any(m == model for m, _ in bud):
        return None
    ids = {re.sub(r"[^0-9A-Za-z]+", "_", i): i for i in q}
    from make_figures_b7 import RES, RT, SHORT
    d = next(RES.glob(f"*{[k for k, v in SHORT.items() if v == model][0]}/{c}__{x}__pages__official__r-{RT}"))
    gain = 0.0
    for f in d.glob("*__k*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("finish_reason") == "stop" and (r.get("content") or "").strip():
            continue
        stem, s = f.name.rsplit("__k", 1)
        qid, s = ids.get(stem), int(s.split(".")[0])
        if qid is None or (model, s) not in bud or qid not in bud[(model, s)]:
            continue
        gain += bud[(model, s)][qid] - (base.get((model, s)) or {}).get(qid, 0.0)
    return 100 * gain / 3 / sum(bq.values())


def rows_per_exam():
    rows = []
    for label, suffix, exams, models, desc in C.RUNS:
        for course, exam, arm_ws, base_ws in exams:
            arm = {ev: merged(arm_ws, ev) for ev in JUDGES}
            if not arm["evals"][0]:
                continue
            qs = list(arm["evals"][1])
            total = sum(arm["evals"][1].values())
            for m in models:
                sb = C.servers(C.answer_dir(course, exam, m, "", "b7"))
                sa = C.servers(C.answer_dir(course, exam, m, suffix))
                ctl = m == MISTRAL and sb != sa and grades(control_ws(course, exam))[0]
                gain = {}
                for ev in JUDGES:
                    ga = arm[ev][0]
                    gbm = (grades(control_ws(course, exam), ev) if ctl else grades(base_ws, ev))[0]
                    if not ga or not gbm:
                        continue
                    pa, na = C.mean_points(ga, qs, m)
                    pb, nb = C.mean_points(gbm, qs, m)
                    if pa is None or pb is None:
                        continue
                    gain[ev] = pa - pb
                    n = min(na, nb, 3)
                if "evals" not in gain:
                    continue
                b = C.answer_cost(course, exam, m, "", qs, n, "b7")
                a = C.answer_cost(course, exam, m, suffix, qs, n)
                if desc:
                    a = tuple(x + y for x, y in zip(a, C.describer_cost(course, exam, m)))
                rows.append({"harness": label, "exam": exam, "model": m, "points": total, "gain": gain,
                             "control": bool(ctl), "base": b[0] + b[1], "arm": a[0] + a[1]})
    for course, exam, base in C.BUDGET:
        buds = [f"{course}_{exam}__official__r-b7__h-budget{s}__perq" for s in ("", "-early", "-glm")]
        _, qfull = grades(f"{course}_{exam}__official__r-b7__perq")
        for m in C.ALL4:
            for bud in buds:
                gain = {}
                for ev in JUDGES:
                    v = budget_gain(course, exam, f"{course}_{exam}__official__r-b7{base}", bud, m, ev)
                    if v is not None:
                        gain[ev] = v * sum(qfull.values()) / 100
                if "evals" not in gain:
                    continue
                total = sum(qfull.values())
                b = C.answer_cost(course, exam, m, "", list(qfull), 3)
                a = tuple(x + y for x, y in zip(b, C.rescue_cost(course, exam, m)))
                rows.append({"harness": "H-budget (rescue cut-off answers)", "exam": exam, "model": m, "points": total,
                             "gain": gain, "control": False, "base": b[0] + b[1], "arm": a[0] + a[1]})
                break
    return rows


def pooled(rows):
    """Mechanik FS + HS -> one row per (harness, model, exam group): points and tokens added; a judge counts only if
    it graded every exam of the group"""
    acc = collections.OrderedDict()
    for r in rows:
        a = acc.setdefault((r["harness"], r["model"], EXAM[r["exam"]]),
                           {"points": 0.0, "base": 0.0, "arm": 0.0, "gain": collections.defaultdict(float),
                            "n": collections.Counter(), "exams": 0})
        a["points"] += r["points"]
        a["base"] += r["base"]
        a["arm"] += r["arm"]
        a["exams"] += 1
        for ev, g in r["gain"].items():
            a["gain"][ev] += g
            a["n"][ev] += 1
    out = []
    for k, a in acc.items():
        g = {ev: 100 * a["gain"][ev] / a["points"] for ev in JUDGES if a["n"][ev] == a["exams"]}
        out.append((k, g, a["arm"] / a["base"]))
    return out


def main():
    rows = pooled(rows_per_exam())
    order = {h[0]: i for i, h in enumerate(HARN)}
    rows.sort(key=lambda x: (order[x[0][0]], -x[1]["evals"]))
    style = {h[0]: h for h in HARN}
    n = len(rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.33, 9), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    ys = list(range(n))[::-1]
    for y, ((h, m, e), gain, ratio) in zip(ys, rows):
        _, _, col, hatch = style[h]
        q, g = gain["evals"], gain.get("evals_gptoss")
        if g is not None:
            ax1.plot([q, g], [y + 0.1, y - 0.1], color=NEUTRAL, linewidth=1.5, zorder=3)
            ax1.scatter(g, y - 0.1, s=48, marker="D", color=ORANGE, edgecolors="white", linewidths=1.2, zorder=4)
        ax1.scatter(q, y + 0.1, s=54, marker="o", color=BLUE, edgecolors="white", linewidths=1.2, zorder=4)
        ax2.barh(y, ratio - 1, left=1, height=0.62, color=col, hatch=hatch, edgecolor="white", linewidth=0, zorder=2)
        ax2.text(max(ratio, 1) + 0.05, y, f"×{ratio:.2f}", va="center", ha="left", fontsize=10, color=INK2)
    ax1.set_yticks(ys, [f"{MODEL[m]} · {e}" for (h, m, e), _, _ in rows], fontsize=10.5)
    ax1.tick_params(axis="y", length=0)
    ax1.axvspan(-2, 2, color="#efeee9", zorder=0)
    ax1.axvline(0, color=AXIS, lw=1, zorder=1)
    ax1.set_xlim(-20, 15)
    ax1.set_xlabel("gain over baseline, % of the exam's points")
    ax2.axvline(1, color=AXIS, lw=1, zorder=1)
    ax2.set_xlim(0.7, 4.4)
    ax2.set_xlabel("tokens per exam attempt, × baseline")
    ax2.tick_params(axis="y", length=0)
    prev = None
    for y, ((h, _, _), _, _) in zip(ys, rows):
        if prev is not None and h != prev:
            for ax in (ax1, ax2):
                ax.axhline(y + 0.5, color="#e1e0d9", lw=1, zorder=1)
        prev = h
    handles = [Patch(facecolor=c, hatch=ht, edgecolor="white", label=lab) for _, lab, c, ht in HARN]
    ax1.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.30, 1.03), ncol=5, fontsize=10.5, handlelength=1.6)
    fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, linestyle="", markersize=8, label="Qwen3.8 judge"),
                        Line2D([], [], marker="D", color=ORANGE, linestyle="", markersize=7, label="gpt-oss judge")],
               loc="upper right", bbox_to_anchor=(0.97, 0.915), ncol=2, fontsize=10.5, frameon=False)
    fig.suptitle("What each harness gains under two judges, and what it costs in tokens", x=0.012, ha="left",
                 fontsize=18, fontweight="semibold")
    footnote(fig, "Mean over 3 samples; Mechanik = FS2022 + HS2022 (196 points), FS2022 with the corrected 5.a/5.b key. "
                  "Mistral against its re-run baseline on the same gateway build (meta c000, 2 samples) where the harness "
                  "answers came from the new build. Tokens = input (page images and text) + output (reasoning included); "
                  "H-figure includes its describer calls, H-budget only its rescue calls. Grey band: ±2%, the size of "
                  "judge and sample noise. A row without a diamond was graded by Qwen3.8 only.")
    fig.subplots_adjust(left=0.215, right=0.97, top=0.82, bottom=0.13, wspace=0.06)
    save(fig, "11b_cost_vs_gain_two_judges")
    for (h, m, e), g, ratio in rows:
        print(f"{h[:34]:34} {m:18} {e:10} qwen {g['evals']:+5.1f}  gpt-oss "
              f"{('%+5.1f' % g['evals_gptoss']) if 'evals_gptoss' in g else '  n/a'}  tokens x{ratio:.2f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
