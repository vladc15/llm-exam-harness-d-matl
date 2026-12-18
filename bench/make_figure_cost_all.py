"""Figure 11, all harnesses (no model calls): the gain of every harness we ran and what it costs in tokens, one judge
(Qwen3.8), bars coloured by harness, Apertus and the meta-harness search included.

Three sources, said in the footnote of the figure:
  * the November/December runs on the official keys (b7 prompt; H-figure, H-budget, H-rag on TTP, H-tools), as in
    make_figure_cost_two_judges.py: Mechanik = FS2022 + HS2022 pooled, Mistral against its same-server re-run (c000),
    cost = input + output tokens of the harness answers over the baseline's;
  * the October runs (H-vote, H-verify, H-cheatsheet, H-rag and H-tools on Chemie II / Mechanik FS2022, Apertus) rebuilt as
    in make_figures.py (Mechanik FS2022 totals from harness-experiments.md, Kimi key; Chemie II from the workspaces), cost =
    output tokens of all calls over one baseline answer's (input tokens are not counted: H-rag and H-cheatsheet add 4-5x
    input);
  * the meta-harness search: mean gain on the 2 search exams and on the 4 held-out exams (tables.md section 4).

    python -I bench/make_figure_cost_all.py      ->  results/figures/11c_all_harnesses_cost_vs_gain.*
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figure_cost_two_judges as T  # noqa: E402
import make_figures as F  # noqa: E402
import wrapup_analysis as W  # noqa: E402
from make_figures import AXIS, HCOL, INK2, MUTED, NEUTRAL, VIOLET, footnote, plt, save  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

GROUPS = [("H-figure crops only", "H-figure, crops only", VIOLET, ""),
          ("H-figure (crops + own description)", "H-figure, crops + own description", VIOLET, "////"),
          ("H-budget", "H-budget", HCOL["H-budget"], ""), ("H-vote", "H-vote", HCOL["H-vote"], ""),
          ("H-verify", "H-verify (self-check, checker)", HCOL["H-verify"], ""),
          ("H-cheatsheet", "H-cheatsheet", HCOL["H-cheatsheet"], ""), ("H-tools", "H-tools", HCOL["H-tools"], ""),
          ("H-rag", "H-rag", HCOL["H-rag"], ""), ("Meta", "Meta-harness search", W.RED, "")]
KEY = {g[0]: g for g in GROUPS}
SHORT = {"Mistral": "Mistral-Small-3.2", "Qwen3.6": "Qwen3.6", "DeepSeek": "DeepSeek-1017", "Gemma": "Gemma-4",
         "Apertus": "Apertus-70B", "GLM": "GLM-5.3-Flash"}
B7_GROUP = {"H-figure crops only": "H-figure crops only", "H-figure (crops + own description)":
            "H-figure (crops + own description)", "H-budget (rescue cut-off answers)": "H-budget",
            "H-rag (strict guard, k=4)": "H-rag", "H-tools (Python sandbox)": "H-tools"}


def b7_rows():
    out = []
    for (h, m, e), gain, ratio in T.pooled(T.rows_per_exam()):
        out.append({"group": B7_GROUP[h], "model": m, "exam": e, "gain": gain["evals"], "cost": ratio, "basis": "total"})
    return out


def october_rows():
    cd, md = F.chemie_data(), F.mech_files_data()
    ch = lambda data, m, arm: (  # output tokens of the arm over one baseline answer's, all calls
        data[(m, arm)]["out_tokens"] / (3 if arm in F.GRADED else 1) / (data[(m, "baseline")]["out_tokens"] / 3)
        if (m, arm) in data and (m, "baseline") in data else None)
    mg = lambda new, base: F.mgain(new, base)[0]
    R = []

    def add(g, m, e, gain, cost, note=""):
        R.append({"group": g, "model": SHORT[m], "exam": e, "gain": gain, "cost": cost, "basis": "output", "note": note})

    # Mechanik FS2022, Kimi key (totals from harness-experiments.md)
    mk = "Mechanik FS22*"
    add("H-vote", "Qwen3.6", mk, mg("Qwen3.6 vote 3", "Qwen3.6 mean of 3"), 2.9)
    add("H-vote", "Gemma", mk, mg("Gemma vote 3", "Gemma mean of 3"), 3.1)
    add("H-vote", "Mistral", mk, mg("Mistral vote 5", "Mistral mean of 5"), 4.6)
    add("H-verify", "Qwen3.6", mk, mg("Qwen3.6 V1", "Qwen3.6 mean of 3"), None, "self-check")
    add("H-verify", "Mistral", mk, mg("Mistral V1", "Mistral mean of 5"), None, "self-check")
    add("H-verify", "Mistral", mk, mg("Mistral V2", "Mistral mean of 5"), None, "critique + revise")
    add("H-verify", "Mistral", mk, mg("Mistral V3 DeepSeek", "Mistral mean of 5"), (74 + 200) / 16, "checked by DeepSeek")
    add("H-cheatsheet", "Mistral", mk, mg("Mistral cheatsheet", "Mistral mean k1-3"), 716 / 711)
    add("H-tools", "DeepSeek", mk, mg("DeepSeek tools", "DeepSeek mean of 3"), 1.0)
    add("H-tools", "Mistral", mk, mg("Mistral tools", "Mistral mean k1-3"), 1.9 / 0.7)
    # Chemie II (official key), from the workspaces
    c = lambda m, arm: 100 * (cd[(m, arm)]["total"]["qwen"] - cd[(m, "baseline")]["total"]["qwen"]) / 20
    ce = "Chemie II"
    for m in ("Qwen3.6", "DeepSeek", "Mistral"):
        add("H-vote", m, ce, c(m, "H-vote"), ch(cd, m, "H-vote"), "= its sample 1" if m == "DeepSeek" else "")
    add("H-verify", "Qwen3.6", ce, c("Qwen3.6", "H-verify V1"), ch(cd, "Qwen3.6", "H-verify V1"), "self-check")
    add("H-verify", "DeepSeek", ce, c("DeepSeek", "H-verify V3"), ch(cd, "DeepSeek", "H-verify V3"), "checked by Qwen3.6")
    add("H-verify", "Mistral", ce, c("Mistral", "H-verify V3"), ch(cd, "Mistral", "H-verify V3"), "checked by Qwen3.6")
    add("H-cheatsheet", "DeepSeek", ce, c("DeepSeek", "H-cheatsheet"), ch(cd, "DeepSeek", "H-cheatsheet"))
    for m in ("Mistral", "Qwen3.6", "DeepSeek"):
        add("H-rag", m, ce, c(m, "H-rag"), ch(cd, m, "H-rag"))
    # Apertus on both exams
    for data, exam, mx in ((md, mk, None), (cd, ce, None)):
        if ("Apertus", "baseline") not in data:
            continue
        b = data[("Apertus", "baseline")]
        total = sum(b["max"].values())
        for g, arm, note in (("H-vote", "H-vote", ""), ("H-verify", "H-verify V1", "self-check"),
                             ("H-verify", "H-verify V3", "checked by DeepSeek" if data is md else "checked by Qwen3.6"), ("H-cheatsheet", "H-cheatsheet", ""),
                             ("H-tools", "H-tools", ""), ("H-rag", "H-rag", "")):
            if ("Apertus", arm) in data:
                a = data[("Apertus", arm)]
                add(g, "Apertus", exam, 100 * (a["total"]["qwen"] - b["total"]["qwen"]) / total,
                    ch(data, "Apertus", arm), note)
    return R


def meta_rows():
    """mean gain of the meta-harness candidate on the 2 search exams and the 4 held-out exams (tables.md section 4:
    the latest run of each candidate and split, against the plain model on the same gateway build)"""
    text = (W.OUT / "tables.md").read_text(encoding="utf-8")
    sec = text[text.index("## 4. Meta-harness"):text.index("## 5.")]
    last = {}
    for ln in sec.splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 8 and c[0].startswith("c") and c[1] in ("search", "test") and c[0] != "c000_baseline":
            last[(c[0], c[1], c[2])] = float(c[6])
    W.equal_budget()  # fills W.COSTS
    out = []
    for (cand, split, model), delta in last.items():
        if (cand, model.startswith("Mistral")) not in (("c003_crops_rag", True), ("c002_rag", False)):
            continue  # the candidate each model's search ended with
        short = "Mistral-Small-3.2" if model.startswith("Mistral") else "Apertus-70B"
        cost = None
        if short == "Apertus-70B":
            exams = (("Mechanik", "Mechanik_FS2022_EN"), ("Thermal and Transport Properties", "TTP_2023FS")) if split == "search" else (
                ("Mechanik", "Mechanik_HS2022"), ("Thermal and Transport Properties", "TTP_2022HS"),
                ("Physik I", "Physik_I_2021HS"), ("Chemie II", "Chemie_II_2023_FS_nosol"))
            md = W.MODELS[short][0]
            tok = lambda recs: sum(sum(W.usage(r)) for r in recs.values())
            h = sum(tok(W.answers(md, c, x, "b7", "h-meta-c002_rag")) for c, x in exams)
            b = sum(tok(W.answers(md, c, x, "b7", "h-meta-c000_baseline")) for c, x in exams)
            cost = h / b if b else None
        if short == "Mistral-Small-3.2":
            exams = ("Mech FS22", "TTP 23FS") if split == "search" else ("Mech HS22", "TTP 22HS", "Physik I", "Chemie II")
            hs = [W.COSTS[("meta c003 crops+rag", e, short)] for e in exams if ("meta c003 crops+rag", e, short) in W.COSTS]
            if hs:
                cost = sum(x[3] for x in hs) / sum(x[4] for x in hs)
        lab = ("crops + RAG" if cand == "c003_crops_rag" else "RAG")
        out.append({"group": "Meta", "model": short, "exam": f"meta ({lab}), {'search: 2 exams' if split == 'search' else 'held-out: 4 exams'}",
                    "gain": delta, "cost": cost, "basis": "total"})
    return out


def pick(rows):
    """per harness: the weakest, the median and the strongest gain of all its runs (the meta-harness search is a
    separate table on the poster)"""
    out = []
    for g in GROUPS:
        if g[0] == "Meta":
            continue
        rs = sorted((r for r in rows if r["group"] == g[0]), key=lambda r: r["gain"])
        if len(rs) <= 3:
            out += rs
        elif rs:
            out += [rs[0], rs[len(rs) // 2], rs[-1]]
    return out


def main():
    rows = b7_rows() + october_rows() + meta_rows()
    draw(rows, "11c_all_harnesses_cost_vs_gain", "Every harness: what it gains and what it costs in tokens")
    draw(pick(rows), "11d_harnesses_representative", "What each harness gains and what it costs in tokens", slim=True)


def draw(rows, name, title, slim=False):
    order = {g[0]: i for i, g in enumerate(GROUPS)}
    rows.sort(key=lambda r: (order[r["group"]], -r["gain"] if r["group"] != "Meta" else 0))
    n = len(rows)
    H = max(7.5, (0.34 if slim else 0.3) * n + 3.2)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.33, H), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.36 if slim else 0.31, right=0.97, top=1 - 1.45 / H, bottom=1.5 / H, wspace=0.05)
    ys = list(range(n))[::-1]
    for y, r in zip(ys, rows):
        _, _, col, hatch = KEY[r["group"]]
        ax1.barh(y, r["gain"], height=0.62, color=col, hatch=hatch, edgecolor="white", linewidth=0, zorder=2)
        ax1.text(r["gain"] + (0.4 if r["gain"] >= 0 else -0.4), y, f"{r['gain']:+.1f}", va="center",
                 ha="left" if r["gain"] >= 0 else "right", fontsize=9, color=INK2)
        if r["cost"] is None:
            ax2.text(1.05, y, "n/a", va="center", ha="left", fontsize=9, color=MUTED)
        else:
            ax2.barh(y, r["cost"] - 1, left=1, height=0.62, color=col, hatch=hatch, edgecolor="white", linewidth=0,
                     zorder=2)
            ax2.text(max(r["cost"], 1) * 1.08, y, f"×{r['cost']:.1f}" + ("†" if r["basis"] == "output" and not slim else ""),
                     va="center", ha="left", fontsize=9, color=INK2)
    clean = (lambda t: t.replace("*", "")) if slim else (lambda t: t)
    labels = [clean(f"{W.disp(r['model'])} · {r['exam']}") + (f" ({r['note']})" if r.get("note") and not (slim and r["note"] == "= its sample 1") else "") for r in rows]
    ax1.set_yticks(ys, labels, fontsize=10.5 if slim else 9)
    ax1.tick_params(axis="y", length=0)
    ax1.axvspan(-2, 2, color="#efeee9", zorder=0)
    ax1.axvline(0, color=AXIS, lw=1, zorder=1)
    ax1.set_xlim(-22, 16)
    ax1.set_xlabel("gain over baseline, % of the exam's points (Qwen3.8 judge)")
    ax2.set_xscale("log")
    ax2.axvline(1, color=AXIS, lw=1, zorder=1)
    ax2.set_xlim(0.7, 400)
    ax2.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax2.minorticks_off()
    ax2.set_xlabel("tokens, × baseline (log scale)")
    ax2.tick_params(axis="y", length=0)
    prev = None
    for y, r in zip(ys, rows):
        if prev is not None and r["group"] != prev:
            for ax in (ax1, ax2):
                ax.axhline(y + 0.5, color="#e1e0d9", lw=1, zorder=1)
        prev = r["group"]
    ax1.legend(handles=[Patch(facecolor=c, hatch=ht, edgecolor="white", label=lab) for g, lab, c, ht in GROUPS if not (slim and g == "Meta")],
               loc="lower left", bbox_to_anchor=(-0.5, 1.0), ncol=3, fontsize=10, handlelength=1.6)
    fig.suptitle(title, x=0.012, ha="left", fontsize=18,
                 fontweight="semibold", y=1 - 0.2 / H)
    foot_slim = ("Qwen3.8 judge. Official-key runs: 3 samples, Mechanik = FS2022 + HS2022 pooled, Mistral against its re-run "
                 "baseline on the same gateway build, cost = input + output tokens. Vote, verify, cheatsheet and tools runs on "
                 "Mechanik FS22 and Chemie II (and Apertus): October runs, Mechanik FS22 graded with the earlier Kimi key; their "
                 "cost counts the output tokens of all calls (input not counted: H-rag and H-cheatsheet add 4-5x input). "
                 "Grey band: ±2%, judge and sample noise. Rows per harness: weakest, median and strongest gain of all its runs.")
    footnote(fig, foot_slim if slim else "Qwen3.8 judge. Official-key runs (b7): 3 samples, Mechanik = FS2022 + HS2022 pooled, Mistral against its "
                  "re-run baseline on the same gateway build, tokens = input + output. *October runs: Mechanik FS2022 with "
                  "the Kimi key (points of 96, 1-5 samples), Chemie II with the official key; † cost = output tokens "
                  "of all calls over one baseline answer (input not counted: H-rag and H-cheatsheet add 4-5x input). "
                  "Meta-harness: mean gain on the 2 search exams and on 4 held-out exams. Grey band: ±2%, judge and "
                  "sample noise. n/a: not measured." + (" Rows: per harness the weakest, the median and the strongest gain of all its runs, "
                  "plus an Apertus run." if slim else ""))
    save(fig, name)
    for r in rows if not slim else []:
        print(f"{r['group'][:24]:24} {W.disp(r['model']):22} {r['exam'][:34]:34} {r['gain']:+6.1f}  "
              f"{('x%.2f' % r['cost']) if r['cost'] else 'n/a'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
