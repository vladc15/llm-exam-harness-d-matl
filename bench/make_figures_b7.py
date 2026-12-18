"""Slide figures for the six-exam raw benchmark and the harness tests on it (run tag b7, 2026-11-09).

Same style, colours and output folder as bench/make_figures.py (figures 1-7); these are 8-10:
  8_leaderboard_heatmap   model x exam, % of points (all graded samples; 3 where grading is complete, else sample 1)
  9_ttp23_arms            TTP 2023FS: baseline vs H-tools vs H-rag, one dot per sample
  10_gain_new_harnesses   gain over baseline per harness run, % of the exam's points

    python -I bench/make_figures_b7.py
"""
from __future__ import annotations

import collections
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import (AXIS, GRID, HCOL, INK, INK2, MUTED, NEUTRAL, SEQ, SLIDE, SURFACE, footnote, plt,  # noqa: E402
                          save, subtitle)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent
WS = ROOT / "workspaces" / "pages"
RES = ROOT / "results"
SHORT = {"zai-org_GLM-5.3-Flash": "GLM-5.3-Flash", "Qwen_Qwen3.6-35B-A3B": "Qwen3.6",
         "mistralai_Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small-3.2", "google_gemma-4-31B-it": "Gemma-4"}
EXAMS = [("Mechanik", "Mechanik_FS2022_EN", "Mechanik FS22\nEN"), ("Mechanik", "Mechanik_HS2022", "Mechanik HS22\nEN"),
         ("Thermal and Transport Properties", "TTP_2022HS", "TTP 22HS\nEN"),
         ("Thermal and Transport Properties", "TTP_2023FS", "TTP 23FS\nEN"),
         ("Physik I", "Physik_I_2021HS", "Physik I 21HS\nDE"), ("Chemie II", "Chemie_II_2023_FS_nosol", "Chemie II 23FS\nDE")]
MODELS = ["GLM-5.3-Flash", "Qwen3.6", "Mistral-Small-3.2", "Gemma-4"]
INVALID = {("Gemma-4", "Chemie_II_2023_FS_nosol")}  # Gemma does not see the question page among Chemie's many images
RT = "b7"


def model_of(model_dir: str) -> str:
    m = model_dir.split("_", 1)[1]
    return SHORT.get(m, m)


def grades(ws_name: str, evals: str = "evals"):
    """-> {(model, sample): {question: points}}, {question: max} ; None if the workspace does not exist."""
    ws = WS / ws_name
    if not (ws / "mapping.json").exists():
        return None, None
    mp = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))
    qmax = {i["rubric_item"]: i["max_points"] for i in json.loads((ws / "rubric_manifest.json").read_text(encoding="utf-8"))["items"]}
    out = collections.defaultdict(dict)
    for f in ws.glob(f"questions/*/{evals}/Exam*.json"):
        e = mp[f.stem]
        for g in json.loads(f.read_text(encoding="utf-8"))["grades"]:
            out[(model_of(e["model_dir"]), e["sample"])][g["rubric_item"]] = g["awarded_points"]
    return out, qmax


def sample_pcts(g, qmax, model):
    """% per complete sample of one model, by sample number"""
    tot = sum(qmax.values())
    return {s: 100 * sum(v.values()) / tot for (m, s), v in sorted(g.items()) if m == model and set(v) >= set(qmax)}


def leaderboard():
    """{(model, exam): [% per sample]} from the 3-sample workspace where complete, else the sample-1 one."""
    out, nsamp = {}, {}
    for c, x, _ in EXAMS:
        full, q = grades(f"{c}_{x}__official__r-{RT}__perq")
        k1, q1 = grades(f"{c}_{x}__official__r-{RT}__k1__perq")
        for m in MODELS:
            p = sample_pcts(full, q, m) if full else {}
            if len(p) < 3:
                p = sample_pcts(k1, q1, m) if k1 else {}
            out[(m, x)] = list(p.values())
            nsamp[x] = min(nsamp.get(x, 9), len(p))
    return out, nsamp


def fig_leaderboard_heatmap():
    lb, nsamp = leaderboard()
    data = [[st.mean(lb[(m, x)]) if lb[(m, x)] and (m, x) not in INVALID else float("nan") for _, x, _ in EXAMS] for m in MODELS]
    overall = [st.mean([v for v in row if v == v]) for row in data]
    fig, ax = plt.subplots(figsize=SLIDE)
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(data, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            if v == v:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=17, color="#ffffff" if v > 60 else INK)
            else:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, facecolor=SURFACE, edgecolor=GRID, hatch="///", lw=0))
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=15, color=MUTED)
        ax.text(len(EXAMS) - .5 + .35, i, f"{overall[i]:.0f}%", ha="left", va="center", fontsize=18, fontweight="semibold",
                color=INK)
    ax.text(len(EXAMS) - .5 + .35, -.75, "overall", ha="left", va="center", fontsize=12, color=INK2)
    ax.set_xticks(range(len(EXAMS)), [f"{lab}\n{nsamp[x]} sample{'s' if nsamp[x] > 1 else ''}" for _, x, lab in EXAMS],
                  fontsize=12, color=INK2)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(MODELS)), MODELS, fontsize=14, color=INK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - .5 for x in range(1, len(EXAMS))], minor=True)
    ax.set_yticks([y - .5 for y in range(1, len(MODELS))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=4)
    ax.tick_params(which="minor", length=0)
    ax.set_xlim(-.5, len(EXAMS) + .3)
    fig.suptitle("Raw models on six exams with official solutions: two clear tiers", x=0.012, ha="left", fontsize=18,
                 fontweight="semibold")
    footnote(fig, "% of the exam's points, mean over the graded samples; Qwen3.8 judge, per question, answer keys built "
                  "from the official solutions; no harness. Overall: mean over exams. n/a: Gemma-4 on Chemie II does not "
                  "see the question page among the many page images (half its answers say so), so it is not a score.")
    fig.subplots_adjust(left=0.17, right=0.93, top=0.80, bottom=0.12)
    save(fig, "8_leaderboard_heatmap")


def fig_ttp23_arms():
    T = f"Thermal and Transport Properties_TTP_2023FS__official__r-{RT}"
    arms = [("baseline", f"{T}__base-mq__perq", NEUTRAL), ("H-tools", f"{T}__h-tools__perq", HCOL["H-tools"]),
            ("H-rag", f"{T}__h-rag-noexams__perq", HCOL["H-rag"])]
    fig, ax = plt.subplots(figsize=SLIDE)
    rows, labels = [], []
    for i, m in enumerate(["Mistral-Small-3.2", "Qwen3.6"]):
        for j, (arm, ws, col) in enumerate(arms):
            g, q = grades(ws)
            p = list(sample_pcts(g, q, m).values()) if g else []
            y = -(i * 4 + j)
            rows.append(y); labels.append(f"{m}  ·  {arm}" if j == 0 else arm)
            ax.axhline(y, color=GRID, lw=1, zorder=0)
            if p:
                seen = collections.Counter()
                for v in p:  # identical totals side by side vertically, so none hides another
                    off = 0.18 * seen[round(v, 1)] * (-1) ** seen[round(v, 1)]
                    seen[round(v, 1)] += 1
                    ax.scatter(v, y + off, s=150, color=col, edgecolor=SURFACE, linewidth=2, zorder=3)
                ax.plot([st.mean(p)] * 2, [y - .3, y + .3], color=INK, lw=2.5, zorder=4, solid_capstyle="round")
                ax.text(101, y, f"{st.mean(p):.0f}%", va="center", fontsize=14, color=INK)
    ax.set_yticks(rows, labels, fontsize=13)
    ax.set_xlim(60, 100)
    ax.set_ylim(min(rows) - .7, .7)
    ax.set_xlabel("% of the exam's points (56)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.suptitle("TTP 2023FS: course pages help, a calculator does not", x=0.012, ha="left", fontsize=18,
                 fontweight="semibold")
    fig.text(0.012, 0.885, "one dot per sample (3 per arm), black tick = mean; Qwen3.8 judge", fontsize=12.5, color=INK2)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=11, color=c, label=a) for a, _, c in arms] +
              [Line2D([], [], marker="|", ls="", ms=16, mew=2.5, color=INK, label="mean")],
              loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4)
    footnote(fig, "H-rag: 4 pages of the TTP course materials per question (lecture notes, summaries, derivations), strict "
                  "guard: both official solution PDFs removed, retrieved pages overlap the exam text by at most 10%. "
                  "Most of the gain is 3.ii (a sedimentation derivation the lecture notes derive): Mistral 1.0 -> 5.0 of 6, "
                  "Qwen3.6 4.0 -> 6.0. H-tools: Python sandbox (numpy, sympy).")
    fig.subplots_adjust(left=0.27, right=0.93, top=0.78, bottom=0.17)
    save(fig, "9_ttp23_arms")


def budget_gain(c, x, base_ws, bud_ws, model):
    """gain in % of the exam over 3 samples from re-solving the answers cut off in the baseline; None if not graded"""
    bud, q = grades(bud_ws)
    base, bq = grades(base_ws)
    if not bud or not any(m == model for m, _ in bud):
        return None
    ids = {re.sub(r"[^0-9A-Za-z]+", "_", i): i for i in q}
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
        gain += bud[(model, s)][qid] - (base.get((model, s)) or {}).get(qid, 0.0)  # an ungraded cut-off answer = 0
    return 100 * gain / 3 / sum(bq.values())


def fig_gains():
    T = "Thermal and Transport Properties"
    rows = []  # (label, harness, gain, judge)
    for m in ["Mistral-Small-3.2", "Qwen3.6"]:
        b = sample_pcts(*grades(f"{T}_TTP_2023FS__official__r-{RT}__base-mq__perq"), m)
        for h, suf in (("H-rag", "h-rag-noexams"), ("H-tools", "h-tools")):
            g = sample_pcts(*grades(f"{T}_TTP_2023FS__official__r-{RT}__{suf}__perq"), m)
            if b and g:
                rows.append((f"TTP 23FS · {m} · {h[2:]}", h, st.mean(g.values()) - st.mean(b.values()), "qwen"))
    # TTP 2022HS tools, 2026-11-08 run, gpt-oss judge (evals_gptoss)
    for m in ["GLM-5.3-Flash", "Mistral-Small-3.2"]:
        b = sample_pcts(*grades(f"{T}_TTP_2022HS__official__perq", "evals_gptoss"), m)
        g = sample_pcts(*grades(f"{T}_TTP_2022HS__official__h-tools__perq", "evals_gptoss"), m)
        if b and g:
            rows.append((f"TTP 22HS · {m} · tools", "H-tools", st.mean(g.values()) - st.mean(b.values()), "gptoss"))
    for c, x, lab, base in [("Mechanik", "Mechanik_FS2022_EN", "Mechanik FS22", "__perq"),
                            ("Mechanik", "Mechanik_HS2022", "Mechanik HS22", "__k1__perq"),
                            ("Chemie II", "Chemie_II_2023_FS_nosol", "Chemie II 23FS", "__k1__perq")]:
        # the full budget workspace if it was built, else the early ones (Chemie II: Qwen3.6 early, GLM graded later)
        buds = [f"{c}_{x}__official__r-{RT}__h-budget{s}__perq" for s in ("", "-early", "-glm")]
        for m in MODELS:
            for bud in buds:
                v = budget_gain(c, x, f"{c}_{x}__official__r-{RT}{base}", bud, m)
                if v is not None:
                    rows.append((f"{lab} · {m} · budget", "H-budget", v, "qwen"))
                    break
    fig, ax = plt.subplots(figsize=SLIDE)
    ys = list(range(len(rows)))[::-1]
    ax.axvspan(-2, 2, color="#efeee9", zorder=0)
    ax.axvline(0, color=AXIS, lw=1)
    for y, (lab, h, v, j) in zip(ys, rows):
        ax.barh(y, v, height=.55, color=HCOL[h], zorder=2)
        ax.text(v + (.3 if v >= 0 else -.3), y, f"{v:+.1f}", va="center", ha="left" if v >= 0 else "right", fontsize=12,
                color=INK2)
        if j == "gptoss":
            ax.text(14.6, y, "gpt-oss judge", va="center", ha="right", fontsize=10, color=MUTED)
    ax.set_yticks(ys, [r[0] for r in rows], fontsize=12)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-6, 15)
    ax.set_xlabel("gain over baseline, % of the exam's points (mean over 3 samples)")
    fig.suptitle("New harness runs: RAG on TTP and H-budget gain, H-tools never does", x=0.012, ha="left",
                 fontsize=18, fontweight="semibold")
    used = list(dict.fromkeys(r[1] for r in rows))
    ax.legend(handles=[Patch(color=HCOL[h], label=h) for h in used], loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4)
    footnote(fig, "Baselines: the overnight answers of the same model (run b7), graded by the same judge. H-budget re-solves "
                  "only answers cut off at 32k tokens; answers stopped by the 30-minute limit stay unanswered (GLM, "
                  "Mechanik HS22). Mechanik HS22 and Chemie II baselines: sample 1 graded, cut-off answers count 0. "
                  "Grey band: ±2 points, the size of judge and sample noise.")
    fig.subplots_adjust(left=0.30, right=0.97, top=0.84, bottom=0.15)
    save(fig, "10_gain_new_harnesses")


def main():
    fig_leaderboard_heatmap()
    fig_ttp23_arms()
    fig_gains()
    print("wrote 8_leaderboard_heatmap, 9_ttp23_arms, 10_gain_new_harnesses to", RES / "figures")


if __name__ == "__main__":
    main()
