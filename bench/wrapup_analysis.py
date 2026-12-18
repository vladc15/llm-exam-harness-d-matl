"""Wrap-up tables for the six-exam benchmark (run b7): spread over samples, cost, and harnesses at equal budget.

    python -I bench/wrapup_analysis.py            # tables to stdout and bench/results/wrapup/tables.md, figure 11

1. Spread: model x exam, mean % of points over the graded samples, SD (population) and min-max of the overall score.
2. Cost of a plain answer per model: tokens and seconds per answer, cut-off rate, output tokens per point earned.
3. Harnesses at equal budget: each graded harness run against the same model's baseline answers on the same
   questions and samples. Its cost (output and input tokens relative to the baseline answers) sits next to what the
   baseline gets from the same budget spent on more samples:
     - retry-empty@k: take sample 1, and the next sample only where an answer is empty or cut off (a selector that
       needs no answer key; what H-budget does for free);
     - oracle@k: the best of k samples per question by the key (an upper bound no real selector reaches).
   k = the harness's cost ratio rounded up (at least 2, at most the samples available).
4. Meta-harness leaderboard (bench/results/meta/leaderboard.jsonl).
Figure 11: every graded sample of every model on every exam (the spread summary).

Models without graded workspaces yet (Apertus while it runs) are skipped with a note. Only aggregates are written.
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import AXIS, GRID, INK, INK2, MUTED, SLIDE, SURFACE, footnote, plt, save  # noqa: E402
from make_figures import BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, NEUTRAL  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent
WS = ROOT / "workspaces" / "pages"
RES = ROOT / "results"
OUT = RES / "wrapup"
EXAMS = [("Mechanik", "Mechanik_FS2022_EN", "Mech FS22"), ("Mechanik", "Mechanik_HS2022", "Mech HS22"),
         ("Thermal and Transport Properties", "TTP_2022HS", "TTP 22HS"),
         ("Thermal and Transport Properties", "TTP_2023FS", "TTP 23FS"),
         ("Physik I", "Physik_I_2021HS", "Physik I"), ("Chemie II", "Chemie_II_2023_FS_nosol", "Chemie II")]
# short name -> model dir, [(run tag, workspace label or "", sample offset)], colour
MODELS = {
    "GLM-5.3-Flash": ("RCP-AIaaS_zai-org_GLM-5.3-Flash", [("b7", "", 0)], BLUE),
    "Qwen3.6": ("RCP-AIaaS_Qwen_Qwen3.6-35B-A3B", [("b7", "", 0)], ORANGE),
    "DeepSeek-1017": ("RCP-AIaaS_deepseek-ai_DeepSeek-V4.1-Flash-1017",
                      [("b7", "deepseek1017", 0), ("b7ds", "deepseek1017", 3)], VIOLET),
    "Mistral-Small-3.2": ("RCP-AIaaS_mistralai_Mistral-Small-3.2-24B-Instruct-2506", [("b7", "", 0)], AQUA),
    "Gemma-4": ("CSCS-Inference_google_gemma-4-31B-it", [("b7", "", 0)], YELLOW),
    "Apertus-70B": ("CSCS-Inference_swiss-ai_Apertus-v1.5-70B", [("b7", "apertus", 0)], RED),
}
DISPLAY = {"GLM-5.3-Flash": "GLM-5.3-Flash", "Qwen3.6": "Qwen3.6-35B", "DeepSeek-1017": "DeepSeek-V4.1-Flash",
           "Mistral-Small-3.2": "Mistral-Small-3.2-24B", "Gemma-4": "Gemma-4-31B", "Apertus-70B": "Apertus-v1.5-70B"}
# (the gateway serves DeepSeek-V4.1-Flash as the deployment "DeepSeek-V4.1-Flash-1017", a renamed deployment of the same model)


def disp(m: str) -> str:
    """the model name for figures"""
    return DISPLAY.get(m, m)


INVALID = {("Gemma-4", "Chemie_II_2023_FS_nosol")}  # Gemma does not see the question page (benchmark-6-exams.md 2)
EXT_INVALID = {"Gemma-4"}  # extension exams: same failure, answers other questions of the page
# graded harness workspaces: (label in the workspace name, display name); later entries win for the same answers
HARNESS_WS = [("h-budget", "H-budget"), ("h-budget__deepseek1017", "H-budget"),("h-figure", "H-figure (describer)"), ("h-figure__gemma", "H-figure (describer)"),
              ("h-figure__nogemma", "H-figure (describer)"), ("h-figure__full3", "H-figure (describer)"),
              ("h-figure-Qwen3.6-35B-A3B", "H-figure (Qwen3.6 describer)"),
              ("h-figure-Qwen3.6-35B-A3B__v2", "H-figure (Qwen3.6 describer)"),
              ("h-figure-crops", "H-figure crops"), ("h-figure-crops__full-glm-qwen", "H-figure crops"),
              ("h-figure-crops__full-mis-gem__v2", "H-figure crops"),
              ("h-rag-noexams", "H-rag"), ("h-tools", "H-tools"),
              ("h-meta-c000_baseline__s2", "meta c000 baseline"), ("h-meta-c003_crops_rag__s2", "meta c003 crops+rag")]


def qkey(s: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", s)


def grades(name: str, ev: str = "evals"):
    """{(model dir, sample): {qkey: points}}, {qkey: max}; ({}, {}) if missing. ev: the judge's folder
    (evals = Qwen3.8, evals_gptoss = gpt-oss-120b)"""
    ws = WS / name
    if not (ws / "mapping.json").exists():
        return {}, {}
    mp = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))
    qmax = {qkey(i["rubric_item"]): i["max_points"]
            for i in json.loads((ws / "rubric_manifest.json").read_text(encoding="utf-8"))["items"]}
    out = collections.defaultdict(dict)
    for f in ws.glob(f"questions/*/{ev}/Exam*.json"):
        e = mp[f.stem]
        for g in json.loads(f.read_text(encoding="utf-8"))["grades"]:
            out[(e["model_dir"], e["sample"])][qkey(g["rubric_item"])] = g["awarded_points"]
    return out, qmax


def answers(model_dir: str, c: str, x: str, tag: str, harness: str = ""):
    """{(qkey, sample): record} of the answer files"""
    d = RES / model_dir / f"{c}__{x}__pages__official__r-{tag}{'__' + harness if harness else ''}"
    out = {}
    for f in d.glob("*__k*.json"):
        stem, s = f.stem.rsplit("__k", 1)
        if s.isdigit():
            out[(qkey(stem), int(s))] = json.loads(f.read_text(encoding="utf-8"))
    return out


def usage(r: dict):
    u = r.get("usage") or {}
    i, o = u.get("input_tokens", 0) or 0, u.get("output_tokens", 0) or 0
    for fg in r.get("figure") or []:  # describer calls of H-figure
        du = fg.get("description_usage") or {}
        i, o = i + (du.get("input_tokens") or 0), o + (du.get("output_tokens") or 0)
    return i, o


def empty(r: dict | None) -> bool:
    return r is None or r.get("finish_reason") != "stop" or not (r.get("content") or "").strip()


def baseline(model: str, x: str, c: str):
    """{sample: {qkey: points}}, qmax, {(qkey, sample): answer record} with samples of all runs (offset applied)"""
    md, runs, _ = MODELS[model]
    g_all, a_all, qmax = {}, {}, {}
    for tag, label, off in runs:
        g, q = grades(f"{c}_{x}__official__r-{tag}{'__' + label if label else ''}__perq")
        qmax = qmax or q
        for (m, s), v in g.items():
            if m == md and set(v) >= set(q):
                g_all[s + off] = v
        for (k, s), r in answers(md, c, x, tag).items():
            a_all[(k, s + off)] = r
    return g_all, qmax, a_all


def pct(v: dict, qmax: dict) -> float:
    return 100 * sum(v.values()) / sum(qmax.values())


# ---------------------------------------------------------------- 1. spread
def spread():
    rows, data, notes = [], {}, []
    for m in MODELS:
        per_exam, overall_by_s = {}, collections.defaultdict(list)
        for c, x, _ in EXAMS:
            g, q, _ = baseline(m, x, c)
            if not g:
                continue
            ps = {s: pct(v, q) for s, v in g.items()}
            per_exam[x] = ps
            if (m, x) not in INVALID:
                for s, p in ps.items():
                    overall_by_s[s].append(p)
        if not per_exam:
            notes.append(f"{m}: no graded workspace yet")
            continue
        valid = [x for _, x, _ in EXAMS if x in per_exam and (m, x) not in INVALID]
        full = [s for s, v in overall_by_s.items() if len(v) == len(valid)]
        ov = [st.mean(overall_by_s[s]) for s in sorted(full)]
        data[m] = per_exam
        cells = []
        for _, x, _ in EXAMS:
            ps = list(per_exam.get(x, {}).values())
            cells.append("n/a" if (m, x) in INVALID else "–" if not ps else
                         f"{st.mean(ps):.1f} ({st.pstdev(ps):.1f})" if len(ps) > 1 else f"{ps[0]:.1f}")
        means = [st.mean(per_exam[x].values()) for x in valid]
        n = sorted({len(per_exam[x]) for x in per_exam})
        rows.append(f"| {m} | " + " | ".join(cells) + f" | **{st.mean(means):.1f}**"
                    + (f" | {min(ov):.1f}–{max(ov):.1f} ({st.pstdev(ov):.1f}) | " if len(ov) > 1 else " | – | ")
                    + f"{'/'.join(map(str, n))} |" + (f" {len(valid)} exams" if len(valid) < len(EXAMS) else ""))
    head = ("| Model | " + " | ".join(e[2] for e in EXAMS) + " | Overall | Overall per sample: range (SD) | Samples |\n"
            + "|---" * (len(EXAMS) + 4) + "|")
    return "## 1. Spread over samples\n\n% of points, mean (population SD) over the graded samples; overall = mean " \
           "over exams.\n\n" + head + "\n" + "\n".join(rows) + "\n\n" + "\n".join(f"- {n}" for n in notes), data


# ---------------------------------------------------------------- 2. cost of a plain answer
def cost():
    rows = []
    for m, (md, runs, _) in MODELS.items():
        recs, pts, out_per_pass = [], 0.0, 0.0
        for c, x, _ in EXAMS:
            g, q, a = baseline(m, x, c)
            recs += [r for (k, s), r in a.items() if not g or s in g]  # graded samples only, once grading exists
            if g and (m, x) not in INVALID:
                pts += st.mean(sum(v.values()) for v in g.values())
                out_per_pass += sum(usage(r)[1] for (k, s), r in a.items() if s in g) / len(g)
        if not recs:
            continue
        o = [usage(r)[1] for r in recs]
        i = [usage(r)[0] for r in recs]
        t = [r.get("elapsed_seconds") or 0 for r in recs]
        cut = sum(empty(r) for r in recs)
        rows.append(f"| {m} | {len(recs)} | {st.mean(i) / 1e3:.1f}k | {st.mean(o) / 1e3:.1f}k | {st.median(t):.0f} s | "
                    f"{st.mean(t):.0f} s | {100 * cut / len(recs):.1f}% | "
                    + (f"{out_per_pass / pts:,.0f} |" if pts else "– |"))
    return ("## 2. Cost of a plain answer (b7 settings, all exams and samples)\n\n"
            "| Model | Answers | Input tokens / answer | Output tokens / answer | Time / answer (median) | (mean) | "
            "Empty or cut off | Output tokens per point earned |\n|---|---|---|---|---|---|---|---|\n"
            + "\n".join(rows) + "\n\nOutput tokens include reasoning. Time depends on gateway load (several runs "
            "share one key's rate limit), so compare it within a night, not across. Points earned: mean points per "
            "sample summed over the valid exams.")


# ---------------------------------------------------------------- 3. harnesses at equal budget
def selector_gains(gb: dict, ab: dict, qs: list, samples: list, k: int):
    """mean points of 1 sample, retry-empty@k, oracle@k over all ordered k-subsets of the samples"""
    one = st.mean(sum(gb[s].get(q, 0) for q in qs) for s in samples)
    rk, ok = [], []
    for sub in itertools.permutations(samples, k):
        r = o = 0.0
        for q in qs:
            pick = next((s for s in sub if not empty(ab.get((q, s)))), sub[0])
            r += gb[pick].get(q, 0)
            o += max(gb[s].get(q, 0) for s in sub)
        rk.append(r)
        ok.append(o)
    return one, st.mean(rk), st.mean(ok)


COSTS: dict = {}  # (harness, exam label, model) -> (output ratio, input ratio, input+output ratio, harness tokens, baseline tokens), filled by equal_budget()


def equal_budget():
    runs = {}  # (exam, harness name, model) -> {sample: {q: pts}}, plus the answer dir label
    for c, x, lab in EXAMS:
        for label, hname in HARNESS_WS:
            g, q = grades(f"{c}_{x}__official__r-b7__{label}__perq")
            for (md, s), v in g.items():
                m = next((k for k, (d, _, _) in MODELS.items() if d == md), None)
                if m:
                    runs.setdefault((c, x, lab, hname, m), {"g": {}, "dirs": set()})["g"][s] = v
                    runs[(c, x, lab, hname, m)]["dirs"].add(label.split("__")[0])
    rows = []
    for (c, x, lab, hname, m), r in sorted(runs.items(), key=lambda kv: (kv[0][3], kv[0][2], kv[0][4])):
        gb, qmax, ab = baseline(m, x, c)
        if not gb:
            continue
        md = MODELS[m][0]
        samples = sorted(s for s in r["g"] if s in gb)
        if not samples:
            continue
        qs = sorted(set.intersection(*(set(r["g"][s]) for s in samples)))
        total = sum(qmax.values())
        ah = {}
        for d in r["dirs"]:
            ah.update(answers(md, c, x, "b7", d))
        if hname == "H-budget":
            # an answer copied from b7 (reused_from) is the baseline answer: keep its baseline grade, so a second
            # grading of identical text adds no judge noise; compare only on questions with a changed answer
            same = {(q, s) for q in qs for s in samples if ah.get((q, s), {}).get("reused_from")}
            qs = [q for q in qs if any((q, s) not in same for s in samples)]
            if not qs:
                continue
            for q, s in same:
                if q in gb[s]:
                    r["g"][s][q] = gb[s][q]
        h = st.mean(sum(r["g"][s].get(q, 0) for q in qs) for s in samples)
        hi = sum(usage(ah[(q, s)])[0] for q in qs for s in samples if (q, s) in ah)
        ho = sum(usage(ah[(q, s)])[1] for q in qs for s in samples if (q, s) in ah)
        bi = sum(usage(ab[(q, s)])[0] for q in qs for s in samples if (q, s) in ab)
        bo = sum(usage(ab[(q, s)])[1] for q in qs for s in samples if (q, s) in ab)
        if hname == "H-budget":  # reused answers are not new spend: count only the rescue calls
            ho = bo + sum(usage(ah[(q, s)])[1] - usage(ab[(q, s)])[1] for q in qs for s in samples
                          if (q, s) in ah and (q, s) in ab and not ah[(q, s)].get("reused_from"))
            hi = bi + sum(usage(ah[(q, s)])[0] - usage(ab[(q, s)])[0] for q in qs for s in samples
                          if (q, s) in ah and (q, s) in ab and not ah[(q, s)].get("reused_from"))
        ro, ri = (ho / bo if bo else float("nan")), (hi / bi if bi else float("nan"))
        COSTS[(hname, lab, m)] = (ro, ri, (ho + hi) / (bo + bi) if bo + bi else float("nan"), ho + hi, bo + bi)  # for the figures
        avail = sorted(gb)
        k = max(2, min(len(avail), math.ceil(max(ro, ri) - 1e-9))) if ro == ro else 2
        one, rk, ok = selector_gains(gb, ab, qs, avail, k) if len(avail) >= 2 else (None, None, None)
        b = st.mean(sum(gb[s].get(q, 0) for q in qs) for s in samples)
        f = lambda v: f"{100 * v / total:+.1f}"
        # endpoint drift: the gateway's build of the model (system_fingerprint) for new harness calls vs the baseline
        fp = lambda recs: collections.Counter((r.get("system_fingerprint") or "?") for r in recs).most_common(1)
        hf = fp([ah[(q, s)] for q in qs for s in samples if (q, s) in ah and not ah[(q, s)].get("reused_from")])
        bf = fp([ab[(q, s)] for q in qs for s in samples if (q, s) in ab])
        same = not hf or not bf or hf[0][0] == bf[0][0]
        # control on the new endpoint: the meta re-run of the plain baseline (Mistral only, 2 samples, all exams)
        ctl = "–"
        if not same or hname.startswith("meta"):
            gc, _ = grades(f"{c}_{x}__official__r-b7__h-meta-c000_baseline__s2__perq")
            cs = [v for (d, s), v in gc.items() if d == md and set(v) >= set(qs)]
            if cs and hname != "meta c000 baseline":
                ctl = f(h - st.mean(sum(v.get(q, 0) for q in qs) for v in cs))
        rows.append(f"| {hname} | {lab} | {m} | {len(samples)} | {len(qs)}/{len(qmax)} | {f(h - b)} | "
                    f"{'same' if same else '**changed**'} | {ctl} | {ro:.2f}× / {ri:.2f}× | {k} | "
                    + (f"{f(rk - one)} | {f(ok - one)} |" if one is not None else "– | – |"))
    return ("## 3. Harnesses at equal budget\n\nGain = harness minus the same model's b7 baseline on the same questions "
            "and samples, % of the exam's points. Endpoint: whether the gateway served the same build of the model "
            "(vLLM system fingerprint) for the harness calls as for the baseline; only Mistral changed (vLLM 0.32 in "
            "November, 0.34 in December). Where it changed, 'vs c000' compares with the meta re-run of the plain "
            "baseline on the new endpoint (2 samples), the fair control. Cost = output / input tokens of the harness "
            "answers relative to the baseline answers (describer calls included; H-budget counts only its rescue "
            "calls). The last two columns spend the budget on k baseline samples instead (k = cost rounded up, at "
            "least 2): retry-empty takes the next sample only where an answer is empty or cut off; oracle takes the "
            "best per question by the key (upper bound).\n\n| Harness | Exam | Model | Samples | Questions | Gain | "
            "Endpoint | vs c000 | Cost (out / in) | k | retry-empty@k | oracle@k |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))


# ---------------------------------------------------------------- 4. meta leaderboard
def meta():
    f = RES / "meta" / "leaderboard.jsonl"
    if not f.exists():
        return "## 4. Meta-harness\n\nno leaderboard"
    rows = []
    for line in f.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        rows.append(f"| {d['candidate']} | {d['split']} | {d['model'].split('/')[-1]} | {d['samples']} | "
                    f"{d['baseline']:.1f} | {d['score']:.1f} | {d['delta']:+.1f} | {d['time'][:16]} |")
    return ("## 4. Meta-harness leaderboard\n\n| Candidate | Split | Model | Samples | Baseline | Score | Δ | Time |\n"
            "|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))


# ---------------------------------------------------------------- figure 11: spread summary
def fig_spread(data):
    models = [m for m in MODELS if m in data]
    fig, ax = plt.subplots(figsize=SLIDE)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.2)
    w = 0.8 / max(1, len(models))
    for j, (_, x, lab) in enumerate(EXAMS):
        for i, m in enumerate(models):
            ps = list(data[m].get(x, {}).values())
            if not ps or (m, x) in INVALID:
                continue
            xc = j - 0.4 + w * (i + 0.5)
            col = MODELS[m][2]
            ax.plot([xc, xc], [min(ps), max(ps)], color=col, alpha=0.35, linewidth=7, solid_capstyle="round")
            ax.scatter([xc] * len(ps), ps, s=36, color=col, edgecolors=SURFACE, linewidths=1.2, zorder=3)
    for j in range(1, len(EXAMS)):
        ax.axvline(j - 0.5, color=GRID, linewidth=1)
    ax.set_xticks(range(len(EXAMS)), [e[2] for e in EXAMS], fontsize=13, color=INK2)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, len(EXAMS) - 0.5)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("% of the exam's points, one dot per sample")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([], [], marker="o", color=MODELS[m][2], linestyle="", markersize=9, label=disp(m))
                       for m in models], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(models), fontsize=11)
    fig.text(0.012, 0.93, "Sample spread is small next to the gaps between models, except on Chemie II and Gemma on Physik I",
             fontsize=18, weight="semibold", va="bottom")
    footnote(fig, "Each dot is one complete attempt at the exam (T = 0.7, 32k tokens, Qwen3.8 judge, official keys); "
                  "the bar spans min to max. Gemma-4 on Chemie II left out (it does not see the question page).")
    save(fig, "12_spread_six_exams")


def extension(tag: str = "ext1"):
    """one exam per materials course, SYNTHETIC answer keys, 1 sample: % of points per model"""
    cols, table, tout = [], collections.defaultdict(dict), collections.defaultdict(dict)
    for ws in sorted(WS.glob(f"*__synthetic__r-{tag}__perq")):
        g, q = grades(ws.name)
        prefix = ws.name.split("__synthetic__")[0]
        course = max((d.name for d in (ROOT / "reference_llm").iterdir() if prefix.startswith(d.name + "_")), key=len)
        exam = prefix[len(course) + 1:]
        cols.append((exam, len(q), sum(q.values())))
        for m, (md, _, _) in MODELS.items():  # answers lost to the 30-minute limit (scored 0, as in the b7 runs)
            rd = RES / md / f"{course}__{exam}__pages__synthetic__r-{tag}"
            n = sum(json.loads(f.read_text(encoding="utf-8")).get("finish_reason") == "timeout" for f in rd.glob("*.json"))
            if n:
                tout[m][exam] = n
        for (md, s), v in g.items():
            m = next((k for k, (d, _, _) in MODELS.items() if d == md), md)
            if set(v) >= set(q):
                table[m][exam] = pct(v, q)
    if not cols:
        return "## 5. Extension exams (synthetic keys)\n\nnone graded yet"
    rows = []
    for m in MODELS:
        if m in table:
            vals = [table[m].get(e) for e, _, _ in cols]
            if m in EXT_INVALID:  # wrong-question answers on multi-question pages: not a score of the model
                rows.append(f"| {m} | " + " | ".join("n/a" for _ in vals) + " | n/a |")
                continue
            got = [v for v in vals if v is not None]
            rows.append(f"| {m} | " + " | ".join(
                "–" if v is None else f"{v:.1f}" + (f" ({tout[m][e]} t/o)" if e in tout[m] else "")
                for v, (e, _, _) in zip(vals, cols)) + f" | **{st.mean(got):.1f}** |")
    return ("## 5. Extension exams (synthetic keys, 1 sample)\n\nOne exam per materials course. The answer keys are "
            "SYNTHETIC: drafted by Claude, numbers checked by script; on 7 of 9 courses compared question by question with "
            "an independent Qwen3.5 key (MatChar II and MatSynth II: draft only); not official. % of points, Qwen3.8 judge. Report separately from the official-key exams. (n t/o): answers that hit "
            "the 30-minute limit, scored 0 as in the official-key runs.\n\n"
            "| Model | " + " | ".join(f"{e} ({n} q, {p:g} P)" for e, n, p in cols) + " | Mean |\n"
            + "|---" * (len(cols) + 2) + "|\n" + "\n".join(rows))


# ---------------------------------------------------------------- 6. second judge (gpt-oss-120b) on sample 1
def second_judge():
    """Both judges on the same answers (every sample both judges graded completely): per-model scores, question-level
    agreement, and the verdict of every harness gain (figure 13's rows)."""
    per_model, same_n, all_n, diffs = {}, 0, 0, []
    for m, (md, runs, _) in MODELS.items():
        rows = []
        for c, x, _ in EXAMS:
            if (m, x) in INVALID:
                continue
            for tag, label, _off in runs:
                ws = f"{c}_{x}__official__r-{tag}{'__' + label if label else ''}__perq"
                (gq, q), (gg, _) = grades(ws, "evals"), grades(ws, "evals_gptoss")
                for (d, s), a in gq.items():
                    b = gg.get((d, s), {})
                    if d != md or not q or set(a) < set(q) or set(b) < set(q):
                        continue
                    rows.append((x, pct(a, q), pct(b, q)))
                    for k in q:
                        all_n += 1
                        same_n += abs(a[k] - b[k]) < 1e-9
                        diffs.append(b[k] - a[k])
        if rows:
            ex = sorted({r[0] for r in rows})
            mq = st.mean(st.mean(r[1] for r in rows if r[0] == e) for e in ex)
            mg = st.mean(st.mean(r[2] for r in rows if r[0] == e) for e in ex)
            per_model[m] = (mq, mg, len(ex), len(rows))
    out = ["## 6. Second judge: gpt-oss-120b against Qwen3.8 on the same answers (all samples)", "",
           "Overall = mean over exams of the mean over the samples both judges graded completely.", "",
           "| Model | Qwen3.8 | gpt-oss | Difference | Exams | Answer sets |", "|---|---|---|---|---|---|"]
    for m, (a, b, n, k) in sorted(per_model.items(), key=lambda kv: -kv[1][0]):
        out.append(f"| {m} | {a:.1f} | {b:.1f} | {b - a:+.1f} | {n} | {k} |")
    if all_n:
        out += ["", f"Question grades identical under both judges: {100 * same_n / all_n:.0f}% of {all_n}; "
                    f"mean gpt-oss minus Qwen3.8 per question: {st.mean(diffs):+.2f} points.",
                "Ranking by Qwen3.8: " + " > ".join(m for m, _ in sorted(per_model.items(), key=lambda kv: -kv[1][0]))
                + "; by gpt-oss: " + " > ".join(m for m, _ in sorted(per_model.items(), key=lambda kv: -kv[1][1]))]
    rows = gains_two_judges()
    v = lambda g: "gain" if g > 1 else ("loss" if g < -1 else "none")
    out += ["", "**Harness gains under both judges** (figure 13's rows: mean over the samples each judge graded; "
                "verdict = gain > 1, loss < −1, or none):", "",
            "| Harness | Exam | Model | Qwen3.8 | gpt-oss (samples) | Same verdict |", "|---|---|---|---|---|---|"]
    agree = n = 0
    for r in sorted(rows, key=lambda r: (r["harness"], r["exam"], r["model"])):
        if "evals_gptoss" not in r:
            continue
        q, (g, ng) = r["evals"][0], r["evals_gptoss"]
        same = v(q) == v(g)
        agree += same
        n += 1
        out.append(f"| {r['harness']} | {r['exam']} | {r['model']} | {q:+.1f} | {g:+.1f} ({ng}) | "
                   f"{'yes' if same else '**no**'} |")
    out += ["", f"Same verdict under both judges: {agree} of {n} harness rows."]
    return "\n".join(out)


# ---------------------------------------------------------------- figure 13: harness gains under both judges
def gains_two_judges():
    """One row per harness x exam x model (the full run): mean gain under each judge over the samples that judge
    graded completely, and the baseline's sample SD on the same questions (the noise band)."""
    J = ("evals", "evals_gptoss")
    best = {}
    for c, x, lab in EXAMS:
        for label, hname in HARNESS_WS:
            if hname == "meta c000 baseline":
                continue
            hws = f"{c}_{x}__official__r-b7__{label}__perq"
            for m, (md, runs, _) in MODELS.items():
                tag, blabel, _ = runs[0]
                bws = f"{c}_{x}__official__r-{tag}{'__' + blabel if blabel else ''}__perq"
                if m == "Mistral-Small-3.2" and (WS / f"{c}_{x}__official__r-b7__h-meta-c000_baseline__s2__perq").exists():
                    # same-server control, but only where the harness answers came from another gateway build than the
                    # b7 baseline (the control is the plain model on the new build; on the old build b7 is the control)
                    fp = lambda recs: collections.Counter((r.get("system_fingerprint") or "?") for r in recs).most_common(1)
                    hrecs = [r for r in answers(md, c, x, "b7", label.split("__")[0]).values() if not r.get("reused_from")]
                    brecs = list(baseline(m, x, c)[2].values())
                    hf, bf = fp(hrecs), fp(brecs)
                    if hf and bf and hf[0][0] != bf[0][0]:
                        bws = f"{c}_{x}__official__r-b7__h-meta-c000_baseline__s2__perq"
                per, qfull = {}, grades(bws, "evals")[1]
                for ev in J:
                    gh, q = grades(hws, ev)
                    gb, _ = grades(bws, ev)
                    hs = {s: v for (d, s), v in gh.items() if d == md}
                    bs = {s: v for (d, s), v in gb.items() if d == md}
                    if q and hs and bs:
                        per[ev] = (hs, bs, q)
                if "evals" not in per:
                    continue
                hs, bs, q = per["evals"]
                qs = sorted(set.intersection(*(set(v) for v in list(hs.values()) + list(bs.values()))) & set(q))
                if hname == "H-budget":
                    ah = answers(md, c, x, "b7", label.split("__")[0])
                    qs = [k for k in qs if any((k, s) in ah and not ah[(k, s)].get("reused_from") for s in hs)]
                if len(qs) <= best.get((hname, lab, m), {}).get("nq", 0):
                    continue
                total = sum(qfull.values()) or sum(q.values())  # % of the whole exam, like the other tables
                row = {"harness": hname, "exam": lab, "model": m, "nq": len(qs)}
                for ev in J:
                    if ev not in per:
                        continue
                    hs, bs, _ = per[ev]
                    hok = [v for v in hs.values() if set(qs) <= set(v)]
                    bok = [v for v in bs.values() if set(qs) <= set(v)]
                    if hok and bok:
                        h = st.mean(sum(v[k] for k in qs) for v in hok)
                        b = st.mean(sum(v[k] for k in qs) for v in bok)
                        row[ev] = (100 * (h - b) / total, len(hok))
                bq = [100 * sum(v[k] for k in qs) / total for v in per["evals"][1].values() if set(qs) <= set(v)]
                row["sd"] = st.pstdev(bq) if len(bq) > 1 else 0.0
                best[(hname, lab, m)] = row
    return [r for r in best.values() if "evals" in r]


def fig_gain_two_judges(rows, name="13_gain_two_judges", title=None, keep_order=False):
    rows = rows if keep_order else sorted(rows, key=lambda r: (r["harness"], r["exam"], r["model"]))
    if not rows:
        return
    hcol = {"H-budget": BLUE, "H-figure (describer)": AQUA, "H-figure (Qwen3.6 describer)": AQUA,
            "H-figure crops": YELLOW, "H-rag": "#2e8b57", "H-tools": "#d0559b", "meta c003 crops+rag": VIOLET}
    n = len(rows)
    fig, ax = plt.subplots(figsize=(SLIDE[0], max(SLIDE[1], 0.32 * n + 2.6)))
    fig.subplots_adjust(left=0.34, right=0.97, top=1 - 1.45 / (0.32 * n + 2.6), bottom=1.35 / (0.32 * n + 2.6))
    ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
    ngs = sorted({r["evals_gptoss"][1] for r in rows if "evals_gptoss" in r}) or [0]
    for i, r in enumerate(rows):
        y = n - 1 - i
        ax.add_patch(plt.Rectangle((-r["sd"], y - 0.38), 2 * r["sd"], 0.76, color="#efeee9", linewidth=0, zorder=0))
        q = r["evals"][0]
        g = r.get("evals_gptoss", (None, 0))[0]
        if g is not None:
            ax.plot([q, g], [y + 0.13, y - 0.13], color=NEUTRAL, linewidth=1.5, zorder=2)
            ax.scatter(g, y - 0.13, s=60, marker="D", color=ORANGE, edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.scatter(q, y + 0.13, s=64, marker="o", color=BLUE, edgecolors=SURFACE, linewidths=1.5, zorder=3)
        ax.add_patch(plt.Rectangle((-0.012, (y + 0.15) / n), 0.008, 0.7 / n, transform=ax.transAxes,
                                   color=hcol.get(r["harness"], NEUTRAL), clip_on=False, linewidth=0))
    ax.set_yticks(range(n), [f"{r['harness']} · {r['exam']} · {disp(r['model'])}" for r in rows][::-1], fontsize=10.5,
                  color=INK2)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, n - 0.3)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel("gain over the same model's baseline, % of the exam's points")
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, linestyle="", markersize=8, label="Qwen3.8 judge, 3 samples"),
                       Line2D([], [], marker="D", color=ORANGE, linestyle="", markersize=8,
                              label="gpt-oss judge, " + (f"{ngs[0]}" if len(ngs) == 1 else f"{ngs[0]}–{ngs[-1]}")
                              + f" sample{'s' if ngs[-1] != 1 else ''}"),
                       Patch(color="#efeee9", label="± the baseline's sample SD")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=11)
    fig.text(0.012, 1 - 0.55 / (0.32 * n + 2.6), title or ("Harness gains under two judges: H-budget and figure crops "
             "help where their failure occurs; Gemma loses with figures"), fontsize=16, weight="semibold", va="bottom")
    footnote(fig, "Each row: one harness run on one exam and model, against the same model's plain answers on the same "
                  "questions (H-budget: only the re-asked answers). Mistral against its same-server baseline (meta c000). "
                  "Grey band: ± one SD of the baseline's single samples on these questions.")
    save(fig, name)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t1, data = spread()
    parts = [t1, cost(), equal_budget(), meta(), extension(), second_judge()]
    OUT.mkdir(parents=True, exist_ok=True)
    text = "# Wrap-up tables (generated by bench/wrapup_analysis.py)\n\n" + "\n\n".join(parts) + "\n"
    (OUT / "tables.md").write_text(text, encoding="utf-8")
    print(text)
    fig_spread(data)
    fig_gain_two_judges(gains_two_judges())


if __name__ == "__main__":
    main()
