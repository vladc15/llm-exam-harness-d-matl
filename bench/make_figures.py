"""Slide figures for the harness results (docs/harness-experiments.md).

Chemie II numbers are rebuilt here from the judged workspaces and the answer files (both judges, all arms);
the Mechanik numbers are the totals recorded in docs/harness-experiments.md (sections 2-5, 7, 8.5).
Writes PNG (slides) and SVG to bench/results/figures/ (gitignored). Only aggregate scores appear in the figures.

    python -I bench/make_figures.py
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
WS = ROOT / "workspaces" / "pages"

# full model names on every figure. DeepSeek is shown under its original name; on Chemie II it ran on the
# deployment the gateway renamed to DeepSeek-V4.1-Flash-1017 on 2026-11-08 (section 8.4), said in each footnote.
FULL = {"Mistral": "Mistral-Small-3.2-24B", "Qwen3.6": "Qwen3.6-35B-A3B", "DeepSeek": "DeepSeek-V4.1-Flash",
        "Gemma": "Gemma-4-31B", "GLM": "GLM-5.3-Flash", "Apertus": "Apertus-v1.5-70B",
        "Apertus-T": "Apertus-v1.5-70B-thinking"}
DS_NOTE = "DeepSeek-V4.1-Flash on Chemie II = its renamed deployment DeepSeek-V4.1-Flash-1017."
APERTUS_NOTE = ("Apertus-v1.5-70B (2026-11-09): 5-minute limit per answer, capped answers count as unsolved; "
                "both judges.")
JUDGES_NOTE = ("Judges: Qwen3.8-27B and gpt-oss-120b. gpt-oss is stricter (about 1-2 of 20 lower on Chemie II, more on "
               "weak Mechanik answers) but agrees on the direction of every change.")
RES = ROOT / "results"
OUT = RES / "figures"

# ---------------------------------------------------------------- style (reference palette, light mode)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
NEUTRAL = "#b5b3ab"
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
JUDGE = {"qwen": ("Qwen3.8 judge", BLUE, "o"), "gptoss": ("gpt-oss judge", ORANGE, "D")}
# one colour per harness, the same in every figure
HCOL = {"H-budget": BLUE, "H-vote": ORANGE, "H-verify": AQUA, "H-cheatsheet": YELLOW, "H-tools": MAGENTA,
        "H-rag": GREEN}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 13, "axes.titlesize": 18, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.titlepad": 14, "axes.labelsize": 13, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 1, "xtick.color": MUTED, "ytick.color": INK2,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.frameon": False, "legend.fontsize": 12,
    "text.color": INK, "savefig.facecolor": SURFACE, "axes.spines.top": False, "axes.spines.right": False,
})
SLIDE = (13.33, 7.5)


def subtitle(fig, ax, text):
    ax.text(0, 1.0, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=12.5, color=INK2)


def footnote(fig, text):
    fig.text(0.012, 0.012, text, ha="left", va="bottom", fontsize=10, color=MUTED, wrap=True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):  # pdf: vector figures for LaTeX (XeLaTeX cannot read svg)
        fig.savefig(OUT / f"{name}.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ---------------------------------------------------------------- data rebuilt from the judged workspaces and answer files
EXAM, REF = "Chemie_II_2023_FS_nosol", "official"
RDIR = f"Chemie II__{EXAM}__pages__{REF}"
NAN = float("nan")
# where an exam's workspaces and answers live; Mechanik only for runs graded from files (Apertus, run tag 2026-11-09)
CHEM_SPEC = {"ws": f"Chemie II_{EXAM}__{REF}__", "rdir": RDIR, "skip": ()}
MECH_SPEC = {"ws": "Mechanik_Mechanik_FS2022_EN__kimi__r-2026-11-09__",
             "rdir": "Mechanik__Mechanik_FS2022_EN__pages__kimi__r-2026-11-09", "skip": ("1.b",)}
APD, APTD = "CSCS-Inference_swiss-ai_Apertus-v1.5-70B", "CSCS-Inference_swiss-ai_Apertus-v1.5-70B-thinking"
MODELS = {"Mistral": "RCP-AIaaS_mistralai_Mistral-Small-3.2-24B-Instruct-2506",
          "Qwen3.6": "RCP-AIaaS_Qwen_Qwen3.6-35B-A3B",
          "DeepSeek": "RCP-AIaaS_deepseek-ai_DeepSeek-V4.1-Flash-1017",
          "Apertus": APD, "Apertus-T": APTD}
# arm -> results/workspace suffix (graded arms); selection arms are rebuilt from the baseline grades
GRADED = {"baseline": "", "H-rag": "__h-rag-noexams", "H-budget": "__h-budget", "H-cheatsheet": "__h-cheatsheet",
          "H-tools": "__h-tools"}


def select_arms(name, spec):
    """Selection runs per model: vote, self-check (V1, 3 orders), stronger checker (V3)."""
    v3 = {"Chemie": "__h-verify-p3-o3-Qwen3.6-35B-A3B", "Mechanik": "__h-verify-p3-DeepSeek-V4.1-Flash-1017"}
    exam = "Mechanik" if spec is MECH_SPEC else "Chemie"
    if name == "Apertus" and exam == "Chemie":  # Apertus's V3 ran with 1 order (3-hour budget, 8.11)
        v3["Chemie"] = "__h-verify-p3-Qwen3.6-35B-A3B"
    return {"H-vote": "__h-vote", "H-verify V1": "__h-verify-p3-o3", "H-verify V3": v3[exam]}


EVALDIR = {"qwen": "evals", "gptoss": "evals_gptoss"}


def ws_grades(md: str, suffix: str, spec=CHEM_SPEC):
    """{judge: {sample: {question: points}}} and {question: max points}, or None without complete Qwen3.8 grades.
    A judge whose grades are incomplete is left out (its numbers show as missing, not as zero)."""
    ws = WS / f"{spec['ws']}{md}{suffix}__perq"
    if not (ws / "mapping.json").exists():
        return None
    mapping = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))
    out, mx = {}, {}
    for judge, ed in EVALDIR.items():
        per, complete = {}, True
        for ex, v in mapping.items():
            p = ws / ed / f"{ex}.json"
            if not p.exists():
                complete = False
                break
            for g in json.loads(p.read_text(encoding="utf-8"))["grades"]:
                if g["rubric_item"] in spec["skip"]:
                    continue
                per.setdefault(v["sample"], {})[g["rubric_item"]] = g["awarded_points"]
                mx[g["rubric_item"]] = g["max_points"]
        if complete:
            out[judge] = per
    if "qwen" not in out:
        return None
    return out, mx


def answers(md: str, suffix: str, spec=CHEM_SPEC):
    d = RES / md / (spec["rdir"] + suffix)
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("*__k[1-3].json"))
            if p.name.split("__")[0].replace("_", ".") not in spec["skip"]]


def tokens(recs):
    out = inp = 0
    for r in recs:
        u = r.get("usage") or {}
        out += u.get("output_tokens") or 0
        inp += u.get("input_tokens") or 0
        for extra in ((r.get("vote") or {}).get("extract_usage"), (r.get("verify") or {}).get("checker_usage")):
            if extra:
                out += extra.get("output_tokens") or 0
                inp += extra.get("input_tokens") or 0
    return out, inp


def fill_judges(d):
    """Missing judge -> NaN, so plots skip the marker instead of failing."""
    for j in JUDGE:
        d.setdefault("total", {}).setdefault(j, NAN)
        if "per_q" in d:
            d["per_q"].setdefault(j, {q: NAN for q in d["max"]})
        if "samples" in d:
            d["samples"].setdefault(j, [])
    return d


def exam_data(spec, models):
    """{(model, arm): {"per_q": {judge: {q: mean pts}}, "samples": {judge: [totals]}, "total": {judge: mean},
    "max": {q: max}, "out_tokens", "in_tokens"}}. Token counts are per arm, all samples together."""
    data = {}
    for name, md in models.items():
        base = ws_grades(md, "", spec)
        if base is None:
            continue
        bgr, mx = base
        for arm, suf in GRADED.items():
            g = bgr if arm == "baseline" else (ws_grades(md, suf, spec) or [None])[0]
            if g is None:
                continue
            o, i = tokens(answers(md, suf, spec))
            d = {"per_q": {j: {q: st.mean(s[q] for s in g[j].values()) for q in mx} for j in g},
                 "samples": {j: [sum(g[j][k].values()) for k in sorted(g[j])] for j in g},
                 "max": mx, "out_tokens": o, "in_tokens": i}
            d["total"] = {j: st.mean(v) for j, v in d["samples"].items()}
            data[(name, arm)] = fill_judges(d)
        # best of 3 per question (ceiling for any selection)
        d = {"per_q": {j: {q: max(s[q] for s in bgr[j].values()) for q in mx} for j in bgr}, "max": mx}
        d["total"] = {j: sum(v.values()) for j, v in d["per_q"].items()}
        data[(name, "best of 3")] = fill_judges(d)
        for arm, suf in select_arms(name, spec).items():
            recs = answers(md, suf, spec)
            if len(recs) != len(mx):
                continue
            pick = {r["item_id"]: (r.get("vote") or r.get("verify"))["chosen_sample"] for r in recs}
            per_q = {j: {q: bgr[j][pick[q]][q] for q in mx} for j in bgr}
            o, i = tokens(recs)
            data[(name, arm)] = fill_judges({"per_q": per_q, "total": {j: sum(v.values()) for j, v in per_q.items()},
                                             "max": mx, "out_tokens": o, "in_tokens": i})
    return data


def chemie_data():
    return exam_data(CHEM_SPEC, MODELS)


def mech_files_data():
    """Mechanik runs graded from files (Apertus, 2026-11-09); the other models' Mechanik totals are in MECH below."""
    return exam_data(MECH_SPEC, {"Apertus": APD, "Apertus-T": APTD})


# ---------------------------------------------------------------- Mechanik FS2022 totals (points of 96, without 1.b)
# (Qwen3.8, gpt-oss); from docs/harness-experiments.md
MECH = {
    "Qwen3.6 mean of 3": (76.7, 73.0), "Qwen3.6 vote 3": (80.5, 77.0), "Qwen3.6 V1": (85.0, 84.5),
    "Qwen3.6 rule": (87.5, 84.0), "Qwen3.6 best of 3": (88.0, 87.5),
    "Qwen3.6 Phase C": (76, 73), "Qwen3.6 H-budget": (85, 85),
    "Gemma mean of 3": (48.7, 43.3), "Gemma vote 3": (49.5, 44.0), "Gemma best of 3": (57.5, 50.0),
    "Mistral mean of 5": (41.5, 32.7), "Mistral vote 5": (42.5, 37.0), "Mistral V1": (42.5, 35.0),
    "Mistral V2": (44.0, 36.0), "Mistral V3 DeepSeek": (49.5, 42.5), "Mistral best of 5": (58.5, 56.5),
    "Mistral mean k1-3": (40.7, 31.0), "Mistral cheatsheet": (42.0, 34.3), "Mistral tools": (42.8, 34.5),
    "DeepSeek mean of 3": (89.3, 83.8), "DeepSeek tools": (91.5, 85.7),
}
MECH_SAMPLES = {  # single-sample totals, same-day runs
    FULL["DeepSeek"]: ([86.5, 91.5, 90], [81, 85.5, 85]),
    FULL["Qwen3.6"]: ([76, 80.5, 73.5], [72.5, 79.5, 67]),
    FULL["Gemma"]: ([49, 48, 49], [42, 44.5, 43.5]),
    FULL["Mistral"]: ([41, 34, 47, 42, 43.5], [34.5, 19.5, 39, 35, 35.5]),
}


def mgain(new, base):
    return tuple(100 * (MECH[new][i] - MECH[base][i]) / 96 for i in range(2))


# ---------------------------------------------------------------- figure 1: where the points are lost
def fig_losses(compact=False):
    """compact=True: a half-slide version (bigger type, no title) for the check-in slides."""
    cats = ["Figure misread", "Method, concept or incomplete", "Answered another question", "No answer (cut off)",
            "Arithmetic or algebra"]
    cols = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA]
    rows = {FULL["DeepSeek"]: [8.5, 1, 0, 0, 0], FULL["GLM"]: [7, 0.5, 0, 5, 0],
            FULL["Qwen3.6"]: [0, 4, 0, 16, 0], FULL["Gemma"]: [11, 12, 25, 0, 0],
            FULL["Mistral"]: [16, 39.5, 0, 0, 6]}
    fs = 15 if compact else 12
    fig, ax = plt.subplots(figsize=(8, 5.6) if compact else SLIDE)
    if compact:
        fig.subplots_adjust(left=0.33, right=0.97, top=0.70, bottom=0.13)
    else:
        fig.subplots_adjust(left=0.2, right=0.97, top=0.70, bottom=0.17)
    names = list(rows)[::-1]
    for y, n in enumerate(names):
        left = 0
        for v, c in zip(rows[n], cols):
            if v:
                ax.barh(y, v - 0.25, left=left, height=0.55, color=c, linewidth=0)  # 0.25-pt surface gap
                if v >= (6 if compact else 4):
                    ax.text(left + (v - 0.25) / 2, y, f"{v:g}", ha="center", va="center", fontsize=fs - 1,
                            color=INK if c in (YELLOW, AQUA, MAGENTA) else "#ffffff")
            left += v
        ax.text(left + 0.8, y, f"{left:g}", va="center", fontsize=fs, color=INK2)
    ax.set_yticks(range(len(names)), names, fontsize=fs)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=fs - 1)
    ax.set_xlim(0, 70)
    ax.set_xlabel("points lost per model, of 96 (numbers in the bars: points)" if compact else
                  "points lost per model, of 96 (numbers in the bars: points; Mechanik FS2022, 1 sample)",
                  fontsize=fs - 1)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    tot = [sum(r[i] for r in rows.values()) for i in range(len(cats))]
    T = sum(tot)
    ax.legend([Patch(color=c) for c in cols], [f"{k} ({100 * t / T:.0f}%)" for k, t in zip(cats, tot)],
              loc="lower left", bbox_to_anchor=(-0.45 if compact else 0, 1.03), ncol=2 if compact else 3,
              handlelength=1, handleheight=1, fontsize=fs - 1 if compact else 11.5,
              title=f"Cause (share of all {T:g} points lost by the 5 models)", title_fontsize=fs - 1 if compact else 11.5,
              alignment="left")
    if compact:
        save(fig, "1s_points_lost_slide")
        return
    fig.text(0.012, 0.945, "Strong models lose points on figures, weak ones on method; arithmetic is 4%",
             fontsize=18, weight="semibold", va="bottom")
    fig.text(0.012, 0.905, "Every lost point sorted by its main cause, from the judge's explanations, read by hand",
             fontsize=12.5, color=INK2, va="bottom")
    footnote(fig, "Qwen3.8 judge, Kimi reference. Several 'figure' losses (3.b-3.d cable angle, 5.b labels) may be "
                  "reference errors and still need a check against the exam PDF. Source: harness-experiments.md, section 5.")
    save(fig, "1_points_lost")


# ---------------------------------------------------------------- figure 2: gain over baseline per harness
HORDER = ["H-budget", "H-vote", "H-verify", "H-cheatsheet", "H-tools", "H-rag"]


def file_gain(data, name, arm):
    """Gain of a file-graded arm over the same model's baseline, % of the exam's points (None if not run)."""
    if (name, arm) not in data or (name, "baseline") not in data:
        return None
    b, a = data[(name, "baseline")], data[(name, arm)]
    mx = sum(b["max"].values())
    return tuple(100 * (a["total"][j] - b["total"][j]) / mx for j in JUDGE)


def apertus_rows(data, exam):
    A, D, Q = FULL["Apertus"], FULL["DeepSeek"], FULL["Qwen3.6"]
    spec = [("H-budget", f"{A} · rescue cut-off answers", "H-budget"), ("H-vote", f"{A} · pool 3", "H-vote"),
            ("H-verify", f"{A} · self-check", "H-verify V1"),
            ("H-verify", f"{A} · checked by {D if exam == 'Mechanik' else Q}", "H-verify V3"),
            ("H-cheatsheet", f"{A} · cheat sheet", "H-cheatsheet"), ("H-tools", f"{A} · Python tools", "H-tools"),
            ("H-rag", f"{A} · RAG", "H-rag")]
    # Apertus answered with a 5-minute limit; 13 of its 63 Mechanik baseline answers were capped (empty), and
    # just taking each question's first finished answer scores as much as the stronger checker (8.11)
    notes = {("Mechanik", "H-verify V3"): "skipping its capped (empty) answers alone gets the same"}
    return [(h, label, g, notes.get((exam, arm), "")) for h, label, arm in spec
            if (g := file_gain(data, "Apertus", arm)) is not None]


def gain_rows(cd, md=None):
    """(harness, row label, (gain Qwen3.8, gain gpt-oss) in % of the exam's points, note) per exam."""
    def c(model, arm, base="baseline"):
        return tuple(100 * (cd[(model, arm)]["total"][j] - cd[(model, base)]["total"][j]) / 20 for j in JUDGE)

    M, Q, D, G = FULL["Mistral"], FULL["Qwen3.6"], FULL["DeepSeek"], FULL["Gemma"]
    mech = [
        ("H-budget", f"{Q} · 1 sample", mgain("Qwen3.6 H-budget", "Qwen3.6 Phase C"), ""),
        ("H-vote", f"{Q} · pool 3", mgain("Qwen3.6 vote 3", "Qwen3.6 mean of 3"), ""),
        ("H-vote", f"{G} · pool 3", mgain("Gemma vote 3", "Gemma mean of 3"), ""),
        ("H-vote", f"{M} · pool 5", mgain("Mistral vote 5", "Mistral mean of 5"), ""),
        ("H-verify", f"{Q} · self-check", mgain("Qwen3.6 V1", "Qwen3.6 mean of 3"),
         "a free rule gets the same"),
        ("H-verify", f"{M} · self-check", mgain("Mistral V1", "Mistral mean of 5"), ""),
        ("H-verify", f"{M} · critique and revise", mgain("Mistral V2", "Mistral mean of 5"), ""),
        ("H-verify", f"{M} · checked by {D}", mgain("Mistral V3 DeepSeek", "Mistral mean of 5"),
         "two-model system"),
        ("H-cheatsheet", f"{M} · cheat sheet", mgain("Mistral cheatsheet", "Mistral mean k1-3"), ""),
        ("H-tools", f"{D} · Python tools", mgain("DeepSeek tools", "DeepSeek mean of 3"), ""),
        ("H-tools", f"{M} · Python tools", mgain("Mistral tools", "Mistral mean k1-3"), ""),
    ]
    chem = [
        ("H-budget", f"{Q} · rescue cut-off answers", c("Qwen3.6", "H-budget"), "no answer needed rescuing"),
        ("H-vote", f"{Q} · pool 3", c("Qwen3.6", "H-vote"), ""),
        ("H-vote", f"{D} · pool 3", c("DeepSeek", "H-vote"), "= its sample 1 (luck of sample 1, not the vote)"),
        ("H-vote", f"{M} · pool 3", c("Mistral", "H-vote"), ""),
        ("H-verify", f"{Q} · self-check", c("Qwen3.6", "H-verify V1"), ""),
        ("H-verify", f"{D} · checked by {Q}", c("DeepSeek", "H-verify V3"), ""),
        ("H-verify", f"{M} · checked by {Q}", c("Mistral", "H-verify V3"), ""),
        ("H-cheatsheet", f"{D} · cheat sheet", c("DeepSeek", "H-cheatsheet"), ""),
        ("H-rag", f"{M} · RAG", c("Mistral", "H-rag"), ""),
        ("H-rag", f"{Q} · RAG", c("Qwen3.6", "H-rag"), ""),
        ("H-rag", f"{D} · RAG", c("DeepSeek", "H-rag"), ""),
    ]
    mech = sorted(mech + apertus_rows(md or {}, "Mechanik"), key=lambda r: HORDER.index(r[0]))
    chem = sorted(chem + apertus_rows(cd, "Chemie II"), key=lambda r: HORDER.index(r[0]))
    return mech, chem


BAND = {"Mechanik": 100 * 2 / 96, "Chemie II": 100 * 1 / 20}  # judge noise on identical answers, % of the exam


def draw_gain_rows(ax, rows, bands, fs, note_fs, dodge=0.14, ms=70):
    """One row per run: the two judges' gains (dodged), a per-row judge-noise box and a harness colour key."""
    n = len(rows)
    ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
    for i, ((h, label, (gq, gg), note), band) in enumerate(zip(rows, bands)):
        y = n - 1 - i
        ax.add_patch(plt.Rectangle((-band, y - 0.36), 2 * band, 0.72, color="#efeee9", linewidth=0, zorder=0))
        ax.plot([gq, gg], [y + dodge, y - dodge], color=NEUTRAL, linewidth=1.5, zorder=2, solid_capstyle="round")
        for (_, col, mk), g, dy in zip(JUDGE.values(), (gq, gg), (dodge, -dodge)):
            ax.scatter(g, y + dy, s=ms, color=col, marker=mk, zorder=3, edgecolors=SURFACE, linewidths=2)
        if note:
            ax.text(max(gq, gg, band) + 0.6, y, note, va="center", ha="left", fontsize=note_fs, color=MUTED)
        ax.add_patch(plt.Rectangle((-0.012, (y + 0.22) / n), 0.006, 0.56 / n, transform=ax.transAxes,
                                   color=HCOL[h], clip_on=False, linewidth=0))
    ax.set_yticks(range(n), [r[1] for r in rows][::-1], fontsize=fs)
    for t in ax.get_yticklabels():
        t.set_color(INK2)
    ax.tick_params(axis="y", length=0, pad=14)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, n - 0.4)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)


def fig_gains(cd, md=None):
    mech, chem = gain_rows(cd, md)
    nrows = len(mech) + len(chem)
    fig, axes = plt.subplots(2, 1, figsize=(SLIDE[0], max(SLIDE[1], 7.5 * nrows / 22)), sharex=True,
                             gridspec_kw={"height_ratios": [len(mech), len(chem)]})
    fig.subplots_adjust(left=0.36, right=0.985, top=0.835, bottom=0.19, hspace=0.16)
    for ax, rows, exam, title in ((axes[0], mech, "Mechanik", "Mechanik FS2022 (English, calculation), points of 96"),
                                  (axes[1], chem, "Chemie II", "Chemie II 2023 FS (German, recall), points of 20")):
        draw_gain_rows(ax, rows, [BAND[exam]] * len(rows), fs=10.5, note_fs=9.5, dodge=0.16, ms=55)
        ax.text(-0.012, 1.01, title, transform=ax.transAxes, ha="right", va="bottom", fontsize=12, weight="semibold")
    axes[0].set_xlim(-8, 19)
    axes[1].set_xlabel("gain over the same model's baseline, % of the exam's points")
    handles = [Line2D([], [], marker=mk, color=col, linestyle="", markersize=8, label=lab)
               for lab, col, mk in JUDGE.values()]
    handles += [Patch(color="#efeee9", label="judge noise")]
    handles += [Patch(color=c, label=h) for h, c in HCOL.items()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.905), ncol=9, handlelength=1,
               columnspacing=1.1, fontsize=10.5)
    fig.text(0.012, 0.945, "Gains beyond noise: H-budget, checking samples (H-verify) and RAG for the weakest model",
             fontsize=17, weight="semibold", va="bottom")
    footnote(fig, "Baselines: the mean of the same model's single samples (3; 5 for Mistral's vote and verify). Mechanik "
                  "H-budget compares 1 sample each, including a lucky new 3.d sample (+3.5 / +2 of its +9 / +12). Grey box: judge "
                  "noise on identical answers (2 of 96, 1 of 20); sample noise is larger (figure 7).\n"
                  + JUDGES_NOTE + " " + DS_NOTE + " " + APERTUS_NOTE)
    save(fig, "2_gain_per_harness")


def fig_gains_compact(cd):
    """Half-slide version of figure 2: the runs that matter for the story, both exams on one axis."""
    mech, chem = gain_rows(cd)
    by = {(e, r[1]): r for e, rows in (("Mechanik", mech), ("Chemie II", chem)) for r in rows}
    M, Q, D = FULL["Mistral"], FULL["Qwen3.6"], FULL["DeepSeek"]
    pick = [  # (exam, row label in gain_rows, label shown)
        ("Mechanik", f"{Q} · 1 sample", f"H-budget · Mechanik\n{Q}"),
        ("Mechanik", f"{M} · checked by {D}", f"H-verify, stronger checker · Mechanik\n{M}\nchecked by {D}"),
        ("Chemie II", f"{D} · checked by {Q}", f"H-verify, stronger checker · Chemie II\n{D}\nchecked by {Q}"),
        ("Chemie II", f"{M} · checked by {Q}", f"H-verify, stronger checker · Chemie II\n{M}\nchecked by {Q}"),
        ("Chemie II", f"{Q} · self-check", f"H-verify, self-check · Chemie II\n{Q}"),
        ("Mechanik", f"{Q} · pool 3", f"H-vote · Mechanik\n{Q}"),
        ("Chemie II", f"{M} · RAG", f"H-rag · Chemie II\n{M}"),
        ("Chemie II", f"{Q} · RAG", f"H-rag · Chemie II\n{Q}"),
        ("Mechanik", f"{M} · Python tools", f"H-tools · Mechanik\n{M}"),
        ("Chemie II", f"{D} · cheat sheet", f"H-cheatsheet · Chemie II\n{D}"),
    ]
    rows = [(by[(e, k)][0], label, by[(e, k)][2], "") for e, k, label in pick]
    fig, ax = plt.subplots(figsize=(8.6, 8.8))
    fig.subplots_adjust(left=0.53, right=0.97, top=0.93, bottom=0.08)
    draw_gain_rows(ax, rows, [BAND[e] for e, _, _ in pick], fs=13, note_fs=12, dodge=0.16, ms=95)
    ax.set_xlim(-8, 14)
    ax.tick_params(axis="x", labelsize=13.5)
    ax.set_xlabel("gain over baseline, % of the exam's points", fontsize=13.5)
    handles = [Line2D([], [], marker=m_, color=col, linestyle="", markersize=11, label=lab)
               for lab, col, m_ in JUDGE.values()]
    handles += [Patch(color="#efeee9", label="judge noise")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=3, fontsize=13.5, handlelength=1)
    save(fig, "2s_gain_per_harness_slide")


# ---------------------------------------------------------------- figure 3: selection vs the best-of-N ceiling
def fig_selection(cd, md=None):
    pct = lambda v, mx: 100 * v / mx
    M = lambda k: pct(MECH[k][0], 96)
    C = lambda m, a: pct(cd[(m, a)]["total"]["qwen"], 20)
    rows = [
        (f"Mechanik · {FULL['Mistral']} (N=5)", {"mean": M("Mistral mean of 5"), "vote": M("Mistral vote 5"),
                                                "self": M("Mistral V1"), "strong": M("Mistral V3 DeepSeek"),
                                                "best": M("Mistral best of 5")}),
        (f"Mechanik · {FULL['Gemma']} (N=3)", {"mean": M("Gemma mean of 3"), "vote": M("Gemma vote 3"),
                                              "best": M("Gemma best of 3")}),
        (f"Mechanik · {FULL['Qwen3.6']} (N=3)", {"mean": M("Qwen3.6 mean of 3"), "vote": M("Qwen3.6 vote 3"),
                                                "self": M("Qwen3.6 V1"), "best": M("Qwen3.6 best of 3")}),
        (f"Chemie II · {FULL['Mistral']} (N=3)", {"mean": C("Mistral", "baseline"), "vote": C("Mistral", "H-vote"),
                                                 "strong": C("Mistral", "H-verify V3"),
                                                 "best": C("Mistral", "best of 3")}),
        (f"Chemie II · {FULL['DeepSeek']} (N=3)", {"mean": C("DeepSeek", "baseline"), "vote": C("DeepSeek", "H-vote"),
                                                  "strong": C("DeepSeek", "H-verify V3"),
                                                  "best": C("DeepSeek", "best of 3")}),
        (f"Chemie II · {FULL['Qwen3.6']} (N=3)", {"mean": C("Qwen3.6", "baseline"), "vote": C("Qwen3.6", "H-vote"),
                                                 "self": C("Qwen3.6", "H-verify V1"),
                                                 "best": C("Qwen3.6", "best of 3")}),
    ]
    for data, exam, at in ((md or {}, "Mechanik", 0), (cd, "Chemie II", None)):
        if ("Apertus", "baseline") in data:
            mx = sum(data[("Apertus", "baseline")]["max"].values())
            pts = {k: 100 * data[("Apertus", a)]["total"]["qwen"] / mx for k, a in
                   (("mean", "baseline"), ("vote", "H-vote"), ("self", "H-verify V1"), ("strong", "H-verify V3"),
                    ("best", "best of 3")) if ("Apertus", a) in data}
            row = (f"{exam} · {FULL['Apertus']} (N=3)", pts)
            rows.insert(0 if exam == "Mechanik" else len(rows), row) if at == 0 else rows.append(row)
    style = {"mean": ("mean of single samples", NEUTRAL, "o", True),
             "vote": ("H-vote (majority)", HCOL["H-vote"], "s", True),
             "self": ("H-verify, self-check", AQUA, "^", True),
             "strong": ("H-verify, stronger checker", VIOLET, "v", True),
             "best": ("best of N per question (ceiling)", INK, "o", False)}
    fig, ax = plt.subplots(figsize=SLIDE)
    fig.subplots_adjust(left=0.30, right=0.97, top=0.76, bottom=0.17)
    n = len(rows)
    for i, (label, pts) in enumerate(rows):
        y = n - 1 - i
        ax.plot([pts["mean"], pts["best"]], [y, y], color=GRID, linewidth=8, solid_capstyle="round", zorder=1)
        dodge = {"mean": 0, "vote": 0.2, "self": -0.2, "strong": -0.2, "best": 0}  # equal scores stay visible
        for k in ("mean", "vote", "self", "strong", "best"):
            if k in pts:
                _, col, mk, filled = style[k]
                ax.scatter(pts[k], y + dodge[k], s=110 if k != "best" else 130, marker=mk,
                           zorder=3 if k != "best" else 4,
                           color=col if filled else SURFACE, edgecolors=col if not filled else SURFACE,
                           linewidths=2)
        gap = pts["best"] - pts["mean"]
        ax.text(pts["best"] + 1.2, y, f"gap {gap:.0f} pp", va="center", fontsize=10.5, color=MUTED)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    n_mech = sum(r[0].startswith("Mechanik") for r in rows)
    ax.axhline(n - n_mech - 0.5, color=GRID, linewidth=1)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, n - 0.4)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("score, % of the exam's points (Qwen3.8 judge)")
    ax.legend(handles=[Line2D([], [], marker=mk, linestyle="", markersize=9, color=col if f else SURFACE,
                              markeredgecolor=col if not f else SURFACE, markeredgewidth=2, label=lab)
                       for lab, col, mk, f in style.values()],
              loc="upper left", bbox_to_anchor=(0, 1.13), ncol=3, fontsize=11, handletextpad=0.3)
    ax.set_title("Picking the right sample would be worth far more than vote or verify get today", y=1.17)
    footnote(fig, "Ceiling: the best of the N samples on every question, chosen with the grades. Stronger checker: "
                  "DeepSeek-V4.1-Flash on Mechanik, Qwen3.6-35B-A3B on Chemie II. On Mechanik, Qwen3.6's self-check gain comes "
                  "from skipping cut-off answers, which a free rule also does.\n" + JUDGES_NOTE + " Same pattern under "
                  "gpt-oss. " + DS_NOTE + " " + APERTUS_NOTE)
    save(fig, "3_selection_vs_ceiling")


# ---------------------------------------------------------------- figure 4: RAG gain vs how much the model knows
def fig_rag(cd):
    fig, ax = plt.subplots(figsize=SLIDE)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.17)
    ax.axhspan(-1, 1, color="#efeee9", linewidth=0, zorder=0)
    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
    ax.text(97.5, 1.05, "judge noise ±1 of 20", fontsize=10, color=MUTED, ha="right", va="bottom")
    pts = {}
    for m in [m for m in ("Mistral", "Qwen3.6", "DeepSeek", "Apertus") if (m, "H-rag") in cd]:
        b, r = cd[(m, "baseline")]["total"], cd[(m, "H-rag")]["total"]
        pts[m] = {j: (100 * b[j] / 20, r[j] - b[j]) for j in JUDGE}
    labels = {"Mistral": FULL["Mistral"], "Qwen3.6": FULL["Qwen3.6"],
              "DeepSeek": f"{FULL['DeepSeek']} (deployment -1017)", "Apertus": FULL["Apertus"]}
    for m, p in pts.items():
        (xq, yq), (xg, yg) = p["qwen"], p["gptoss"]
        ax.plot([xq, xg], [yq, yg], color=NEUTRAL, linewidth=2, zorder=2)
        for j, (_, col, mk) in JUDGE.items():
            ax.scatter(*p[j], s=110, marker=mk, color=col, edgecolors=SURFACE, linewidths=2, zorder=3)
        ax.annotate(labels[m], (xq, yq), xytext=(10, 10), textcoords="offset points", fontsize=12, color=INK)
    # first DeepSeek runs (old deployment, before the question-text fix), Qwen3.8 judge only
    ax.scatter(56, 2.1, s=110, marker="o", color=SURFACE, edgecolors=MUTED, linewidths=2, zorder=3)
    ax.annotate("DeepSeek-V4.1-Flash, first runs\n(earlier deployment, before the 2.b/2.d fix)", (56, 2.1),
                xytext=(10, 4), textcoords="offset points", fontsize=10.5, color=MUTED)
    ax.set_xlim(0, 100)
    ax.set_ylim(-2.5, 3)
    ax.set_xlabel("baseline score, % of 20 points")
    ax.set_ylabel("H-rag gain, points of 20")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([], [], marker=mk, color=col, linestyle="", markersize=9, label=lab)
                       for lab, col, mk in JUDGE.values()], loc="upper right")
    ax.set_title("RAG helps the model that knows least, not the strong ones", y=1.08)
    subtitle(fig, ax, "Chemie II 2023 FS, course notes and summaries retrieved per question (old exams excluded), "
                      "k = 4 pages, 3 samples per arm")
    footnote(fig, "3 models only: read this as a trend, not a fit. Each line joins the two judges' estimates for one "
                  "model.\n" + JUDGES_NOTE)
    save(fig, "4_rag_vs_baseline")


# ---------------------------------------------------------------- figure 5: cost vs gain
# label placement (offset in points, alignment) where the default (right of the point) would collide
LABEL_POS = {
    ("tools · Mistral", "M"): (8, 11, "left"), ("vote · Qwen3.6", "M"): (-8, 0, "right"),
    ("vote · Qwen3.6", "C"): (8, 2, "left"), ("vote · Gemma", "M"): (-8, -9, "right"),
    ("vote · Mistral (5)", "M"): (8, -6, "left"), ("V1 · Qwen3.6", "C"): (8, 0, "left"),
    ("budget · Qwen3.6", "C"): (8, -9, "left"), ("budget · Qwen3.6", "M"): (8, 0, "left"),
    ("tools · DeepSeek", "M"): (8, 2, "left"), ("cheatsheet · Mistral", "M"): (8, -2, "left"),
    ("V3 Qwen3.6 → Mistral", "C"): (-8, 9, "right"), ("vote · DeepSeek", "C"): (-8, 6, "right"),
    ("V3 Qwen3.6 → DeepSeek", "C"): (8, 6, "left"), ("rag · Mistral", "C"): (8, 4, "left"),
    ("rag · DeepSeek", "C"): (8, 2, "left"), ("cheatsheet · DeepSeek", "C"): (8, 0, "left"),
    ("rag · Qwen3.6", "C"): (8, 0, "left"), ("V3 DeepSeek → Mistral", "M"): (8, 0, "left"),
}


def long_label(lab):
    """Point label with full model names ('vote · Qwen3.6' -> 'vote · Qwen3.6-35B-A3B')."""
    out = lab.replace("Mistral (5)", "Mistral (pool 5)").replace("V1 ·", "self-check ·").replace("V3 ", "checker ")
    for short in ("Qwen3.6", "Mistral", "DeepSeek", "Gemma", "Apertus"):
        out = out.replace(short, "\0" + short + "\0")
    for short in ("Qwen3.6", "Mistral", "DeepSeek", "Gemma", "Apertus"):
        out = out.replace("\0" + short + "\0", FULL[short])
    return out


def fig_cost(cd, md=None):
    def ch(m, arm):
        b = cd[(m, "baseline")]
        per_sample = b["out_tokens"] / 3
        a = cd[(m, arm)]
        n = 3 if arm in GRADED else 1  # graded arms hold 3 samples; vote/verify arms hold the sum of the pool
        x = a["out_tokens"] / n / per_sample
        return x, 100 * (a["total"]["qwen"] - b["total"]["qwen"]) / 20

    mg = lambda new, base: mgain(new, base)[0]
    pts = [  # (harness, label, x = output tokens relative to one baseline sample, y = gain %, exam)
        ("H-budget", "budget · Qwen3.6", 248085 / 260447 + 1456 / 260447, mg("Qwen3.6 H-budget", "Qwen3.6 Phase C"), "M"),
        ("H-vote", "vote · Qwen3.6", 2.9, mg("Qwen3.6 vote 3", "Qwen3.6 mean of 3"), "M"),
        ("H-vote", "vote · Gemma", 3.1, mg("Gemma vote 3", "Gemma mean of 3"), "M"),
        ("H-vote", "vote · Mistral (5)", 4.6, mg("Mistral vote 5", "Mistral mean of 5"), "M"),
        ("H-verify", "V3 DeepSeek → Mistral", (74 + 200) / 16, mg("Mistral V3 DeepSeek", "Mistral mean of 5"), "M"),
        ("H-cheatsheet", "cheatsheet · Mistral", 716 / 711, mg("Mistral cheatsheet", "Mistral mean k1-3"), "M"),
        ("H-tools", "tools · DeepSeek", 1.0, mg("DeepSeek tools", "DeepSeek mean of 3"), "M"),
        ("H-tools", "tools · Mistral", 1.9 / 0.7, mg("Mistral tools", "Mistral mean k1-3"), "M"),
    ]
    for h, lab, m, arm in [("H-budget", "budget · Qwen3.6", "Qwen3.6", "H-budget"),
                           ("H-vote", "vote · Qwen3.6", "Qwen3.6", "H-vote"),
                           ("H-vote", "vote · DeepSeek", "DeepSeek", "H-vote"),
                           ("H-verify", "V1 · Qwen3.6", "Qwen3.6", "H-verify V1"),
                           ("H-verify", "V3 Qwen3.6 → DeepSeek", "DeepSeek", "H-verify V3"),
                           ("H-verify", "V3 Qwen3.6 → Mistral", "Mistral", "H-verify V3"),
                           ("H-cheatsheet", "cheatsheet · DeepSeek", "DeepSeek", "H-cheatsheet"),
                           ("H-rag", "rag · Mistral", "Mistral", "H-rag"),
                           ("H-rag", "rag · Qwen3.6", "Qwen3.6", "H-rag"),
                           ("H-rag", "rag · DeepSeek", "DeepSeek", "H-rag")]:
        if (m, arm) in cd:
            pts.append((h, lab, *ch(m, arm), "C"))
    for data, ex in ((md or {}, "M"), (cd, "C")):
        if ("Apertus", "baseline") not in data:
            continue
        b = data[("Apertus", "baseline")]
        mx, per = sum(b["max"].values()), b["out_tokens"] / 3
        for h, short, arm in (("H-budget", "budget", "H-budget"), ("H-vote", "vote", "H-vote"),
                              ("H-verify", "V1", "H-verify V1"), ("H-verify", "V3", "H-verify V3"),
                              ("H-cheatsheet", "cheatsheet", "H-cheatsheet"), ("H-tools", "tools", "H-tools"),
                              ("H-rag", "rag", "H-rag")):
            if ("Apertus", arm) in data:
                a = data[("Apertus", arm)]
                x = a["out_tokens"] / (3 if arm in GRADED else 1) / per
                pts.append((h, f"{short} · Apertus", x, 100 * (a["total"]["qwen"] - b["total"]["qwen"]) / mx, ex))
    fig, ax = plt.subplots(figsize=SLIDE)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.17)
    ax.set_xscale("log")
    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
    ax.axvline(1, color=GRID, linewidth=1, zorder=1)
    for h, lab, x, y, ex in pts:
        ax.scatter(x, y, s=120, marker="o" if ex == "M" else "s", color=HCOL[h], edgecolors=SURFACE, linewidths=2,
                   zorder=3)
        dx, dy, ha = LABEL_POS.get((lab, ex), (8, -4, "left"))
        ax.annotate(long_label(lab), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9.5, color=INK2,
                    ha=ha, va="center")
    ax.set_xlim(0.6, 250)
    ax.set_ylim(-8, 13)
    ax.set_yticks([-5, 0, 5, 10])
    ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100, 200], ["1×", "2×", "3×", "5×", "10×", "20×", "50×", "100×", "200×"])
    ax.minorticks_off()
    ax.set_xlabel("output tokens, relative to one baseline answer (log scale; all calls, incl. checker and extractor)")
    ax.set_ylabel("gain, % of the exam's points (Qwen3.8 judge)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    handles = [Patch(color=c, label=h) for h, c in HCOL.items()]
    handles += [Line2D([], [], marker="o", color=MUTED, linestyle="", markersize=9, label="Mechanik"),
                Line2D([], [], marker="s", color=MUTED, linestyle="", markersize=9, label="Chemie II")]
    ax.legend(handles=handles, loc="upper left", ncol=4, handlelength=1, fontsize=11)
    ax.set_title("H-budget is nearly free; a vote costs 3×, a checker 5-120× the tokens", y=1.08)
    subtitle(fig, ax, "Each point is one harness run: its generated tokens against its score gain over the same "
                      "model's baseline")
    footnote(fig, "Input cost is not on this axis: H-rag and H-cheatsheet add little output but 4-5× the input tokens "
                  "(page images). H-tools also takes about 4× the time per answer. Mechanik values from "
                  "harness-experiments.md; Chemie II counted from the answer files.\n" + DS_NOTE)
    save(fig, "5_cost_vs_gain")


# ---------------------------------------------------------------- figure 6: per-question heatmap, Chemie II
def fig_heatmap(cd):
    cols = [("Mistral", "baseline"), ("Mistral", "H-rag"), ("Mistral", "H-verify V3"),
            ("Qwen3.6", "baseline"), ("Qwen3.6", "H-rag"), ("Qwen3.6", "H-budget"), ("Qwen3.6", "H-verify V1"),
            ("DeepSeek", "baseline"), ("DeepSeek", "H-rag"), ("DeepSeek", "H-cheatsheet"), ("DeepSeek", "H-verify V3"),
            ("DeepSeek", "best of 3"), ("Apertus", "baseline"), ("Apertus", "H-rag"), ("Apertus", "H-verify V3")]
    cols = [c for c in cols if c in cd]
    mx = cd[cols[0]]["max"]
    qs = list(mx)
    grid = [[cd[c]["per_q"]["qwen"][q] / mx[q] for c in cols] for q in qs]
    fig, ax = plt.subplots(figsize=SLIDE)
    fig.subplots_adjust(left=0.17, right=0.93, top=0.78, bottom=0.1)
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    # 2px-like surface gaps between cells
    ax.set_xticks([i - 0.5 for i in range(1, len(cols))], minor=True)
    ax.set_yticks([i - 0.5 for i in range(1, len(qs))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    short = {"baseline": "base", "H-rag": "RAG", "H-budget": "budget", "H-cheatsheet": "cheat-\nsheet",
             "H-verify V1": "self-\ncheck", "H-verify V3": "stronger\nchecker", "best of 3": "best\nof 3"}
    ax.set_xticks(range(len(cols)), [short[a] for _, a in cols], fontsize=10.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(qs)), [f"{q}  ({mx[q]:g} pt)" for q in qs], fontsize=10.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # model group labels and separators
    groups = {}
    for i, (m, _) in enumerate(cols):
        groups.setdefault(m, []).append(i)
    for m, idx in groups.items():
        ax.text((idx[0] + idx[-1]) / 2, -2.4, FULL[m], ha="center", va="bottom", fontsize=12.5, weight="semibold")
        if idx[0]:
            ax.axvline(idx[0] - 0.5, color=SURFACE, linewidth=8)
    # questions that depend on the drawn molecule A: marked in the row labels
    MOL_A = ("1.a", "1.d", "1.f")
    ax.set_yticks(range(len(qs)), [f"molecule A  {q}  ({mx[q]:g} pt)" if q in MOL_A else f"{q}  ({mx[q]:g} pt)"
                                   for q in qs], fontsize=10.5)
    for t, q in zip(ax.get_yticklabels(), qs):
        if q in MOL_A:
            t.set_color(INK)
            t.set_fontweight("semibold")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03, ticks=[0, 0.5, 1])
    cb.ax.set_yticklabels(["0", "half", "full"])
    cb.outline.set_visible(False)
    cb.set_label("share of the question's points, mean of 3 samples", color=INK2, fontsize=11)
    fig.text(0.012, 0.945, "No harness fixes a misread figure: DeepSeek scores 0 on molecule A under every harness",
             fontsize=18, weight="semibold", va="bottom")
    fig.text(0.012, 0.905, "Chemie II 2023 FS, per question, Qwen3.8 judge. DeepSeek and Mistral read the drawing of "
                           "molecule A as butan-2-ol; Qwen3.6 reads 2-methylbutan-2-ol in 2 of 3 samples",
             fontsize=12.5, color=INK2, va="bottom")
    footnote(fig, "DeepSeek's empty 4.a, 4.e and 4.f are answers stopped at the 30-minute limit on a slow gateway "
                  "(Haworth and Newman projections, counting sp carbons); they also failed at the 32k-token cap in "
                  "the first runs. " + DS_NOTE)
    save(fig, "6_chemie_per_question")


# ---------------------------------------------------------------- figure 7: sample spread
def fig_spread(cd, md=None):
    rows = [(f"Mechanik · {m}", [100 * v / 96 for v in q], [100 * v / 96 for v in g])
            for m, (q, g) in MECH_SAMPLES.items()]
    for m in ("Apertus", "Apertus-T"):
        if (m, "baseline") in (md or {}):
            s, mx = md[(m, "baseline")]["samples"], sum(md[(m, "baseline")]["max"].values())
            rows.append((f"Mechanik · {FULL[m]}", [100 * v / mx for v in s["qwen"]], [100 * v / mx for v in s["gptoss"]]))
    for m in [m for m in ("DeepSeek", "Qwen3.6", "Mistral", "Apertus", "Apertus-T") if (m, "baseline") in cd]:
        s = cd[(m, "baseline")]["samples"]
        rows.append((f"Chemie II · {FULL[m]}", [100 * v / 20 for v in s["qwen"]],
                     [100 * v / 20 for v in s["gptoss"]]))
    fig, ax = plt.subplots(figsize=SLIDE)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.80, bottom=0.17)
    n = len(rows)
    for i, (lab, q, g) in enumerate(rows):
        y = n - 1 - i
        for vals, (_, col, mk), dy in [v for v in ((q, JUDGE["qwen"], 0.13), (g, JUDGE["gptoss"], -0.13)) if v[0]]:
            ax.plot([min(vals), max(vals)], [y + dy] * 2, color=col, alpha=0.35, linewidth=6, solid_capstyle="round")
            ax.scatter(vals, [y + dy] * len(vals), s=70, marker=mk, color=col, edgecolors=SURFACE, linewidths=2,
                       zorder=3)
        spread = " / ".join(f"{max(v) - min(v):.0f}" for v in (q, g) if v)
        ax.text(max(q + g) + 1.5, y, f"spread {spread} pp", va="center", fontsize=10.5, color=MUTED)
    ax.set_yticks(range(n), [r[0] for r in rows][::-1])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    n_mech = sum(r[0].startswith("Mechanik") for r in rows)
    ax.axhline(n - n_mech - 0.5, color=GRID, linewidth=1)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(-0.6, n - 0.4)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("single-sample score, % of the exam's points")
    ax.legend(handles=[Line2D([], [], marker=mk, color=col, linestyle="", markersize=8, label=lab)
                       for lab, col, mk in JUDGE.values()], loc="upper left", bbox_to_anchor=(0, 1.1), ncol=2)
    fig.text(0.012, 0.945, "One sample is not a score: the same model on the same exam varies by up to 20 points (%)",
             fontsize=18, weight="semibold", va="bottom")
    footnote(fig, "Each dot is one complete exam attempt at T = 0.7 (3 samples; 5 for Mistral on Mechanik), "
                  "graded by both judges. Gains smaller than this spread need more samples or exams before they count.\n"
                  + DS_NOTE)
    save(fig, "7_sample_spread")


# ---------------------------------------------------------------- figure 8: the two judges compared
def fig_judges():
    from judge_agreement import load
    rows = load()  # (exam, ws, model_dir, sample, q, max, qwen, gptoss, ...)
    order = [("Mechanik", "DeepSeek-V4.1-Flash", "DeepSeek"), ("Mechanik", "GLM-5.3-Flash", "GLM"),
             ("Mechanik", "Qwen3.6-35B-A3B", "Qwen3.6"), ("Mechanik", "gemma-4-31B-it", "Gemma"),
             ("Mechanik", "Mistral-Small-3.2-24B-Instruct-2506", "Mistral"),
             ("Chemie II", "DeepSeek-V4.1-Flash-1017", "DeepSeek"), ("Chemie II", "Qwen3.6-35B-A3B", "Qwen3.6"),
             ("Chemie II", "Mistral-Small-3.2-24B-Instruct-2506", "Mistral"),
             ("Mechanik", "Apertus-v1.5-70B", "Apertus"), ("Chemie II", "Apertus-v1.5-70B", "Apertus")]
    data = []
    for exam, suffix, short in order:
        rs = [r for r in rows if r[0] == exam and r[2].endswith(suffix)]
        n = len(rs)
        if not n:
            continue
        same = sum(r[6] == r[7] for r in rs)
        qhi = sum(r[6] > r[7] for r in rs)
        ghi = n - same - qhi
        data.append((f"{exam} · {FULL[short]}", n, 100 * same / n, 100 * qhi / n, 100 * ghi / n))
    fig, ax = plt.subplots(figsize=SLIDE)
    fig.subplots_adjust(left=0.27, right=0.95, top=0.74, bottom=0.17)
    cols = [("same grade", "#d9d7cf", INK), ("Qwen3.8 gives more", BLUE, "#ffffff"),
            ("gpt-oss gives more", ORANGE, "#ffffff")]
    k = len(data)
    for i, (lab, n, same, qhi, ghi) in enumerate(data):
        y = k - 1 - i
        left = 0
        for v, (_, c, tc) in zip((same, qhi, ghi), cols):
            if v > 0:
                ax.barh(y, v - 0.3, left=left, height=0.55, color=c, linewidth=0)
                if v >= 6:
                    ax.text(left + (v - 0.3) / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=11, color=tc)
            left += v
        ax.text(101, y, f"n = {n}", va="center", fontsize=10.5, color=MUTED)
    ax.set_yticks(range(k), [d[0] for d in data][::-1])
    ax.tick_params(axis="y", length=0)
    ax.axhline(2.5, color=GRID, linewidth=1)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, k - 0.4)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("share of question grades, %")
    ax.legend([Patch(color=c) for _, c, _ in cols], [l for l, _, _ in cols], loc="lower left",
              bbox_to_anchor=(0, 1.02), ncol=3, handlelength=1, handleheight=1)
    fig.text(0.012, 0.945, "The judges agree on strong answers; gpt-oss is stricter on partial ones",
             fontsize=18, weight="semibold", va="bottom")
    fig.text(0.012, 0.905, "Qwen3.8-27B and gpt-oss-120b on the same answers, per question, both reading the answers "
                           "as text; Mechanik without 1.b", fontsize=12.5, color=INK2, va="bottom")
    footnote(fig, "The largest single gaps (Mechanik 5.b, DeepSeek: 4-5 of 5 vs 0) come from point labels swapped against "
                  "the LLM-written reference, which may itself be wrong. Both judges give the same model order and the same "
                  "direction for every harness change.\nNeither judge is checked against human grades yet. "
                  + DS_NOTE + " Source: bench/judge_agreement.py, section 8.10.")
    save(fig, "8_judge_agreement")


def main():
    cd = chemie_data()
    md = mech_files_data()
    fig_losses()
    fig_losses(compact=True)
    fig_gains(cd, md)
    fig_gains_compact(cd)
    fig_judges()
    fig_selection(cd, md)
    fig_rag(cd)
    fig_cost(cd, md)
    fig_heatmap(cd)
    fig_spread(cd, md)


if __name__ == "__main__":
    main()
