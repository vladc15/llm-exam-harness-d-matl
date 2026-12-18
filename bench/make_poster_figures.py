"""Poster versions of the wrap-up figures (no model calls; reads the grades and bench/results/wrapup/tables.md).

    python -I bench/make_poster_figures.py

  13p_gain_two_judges_poster   figure 13 trimmed to the rows the poster's harness claims rest on
  16_ranking_robustness        each model's score on four evaluations: official exams under each judge, the extension
                               exams (drafted keys), the multiple-choice track (no judge)
  18_models_four_evaluations   figures 12 and 16 in one: the four evaluations per model, plus the single-sample range
Run bench/wrapup_analysis.py first: it writes tables.md.
"""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrapup_analysis as W  # noqa: E402

# harness, exam, model: the rows behind the poster's harness box, in reading order
POSTER_ROWS = [
    ("H-budget", "Mech FS22", "GLM-5.3-Flash"), ("H-budget", "Mech FS22", "Qwen3.6"),
    ("H-budget", "Mech FS22", "DeepSeek-1017"),
    ("H-figure crops", "Mech FS22", "Mistral-Small-3.2"), ("H-figure crops", "Mech FS22", "GLM-5.3-Flash"),
    ("H-figure crops", "Mech HS22", "Gemma-4"),
    ("H-rag", "TTP 23FS", "Qwen3.6"), ("H-rag", "TTP 23FS", "Mistral-Small-3.2"), ("H-rag", "TTP 22HS", "Qwen3.6"),
    ("H-tools", "TTP 23FS", "Mistral-Small-3.2"), ("H-tools", "TTP 23FS", "Qwen3.6"),
]


def fig_gains_poster():
    rows = {(r["harness"], r["exam"], r["model"]): r for r in W.gains_two_judges()}
    pick = [rows[k] for k in POSTER_ROWS if k in rows]
    missing = [k for k in POSTER_ROWS if k not in rows]
    if missing:
        print("not found:", missing)
    W.fig_gain_two_judges(pick, name="13p_gain_two_judges_poster", keep_order=True,
                          title="Harnesses help where their failure occurs, under both judges")


def table_rows(text: str, heading: str) -> list[list[str]]:
    """the rows of the first markdown table after a heading that starts with `heading` (header row first)"""
    out, started = [], False
    for ln in text[text.index(heading):].splitlines()[1:]:
        if ln.startswith("|"):
            started = True
            if not set(ln) <= set("|-: "):
                out.append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif started:
            break
    return out


def num(cell: str) -> float | None:
    m = re.search(r"-?\d+(\.\d+)?", cell.replace("**", ""))
    return float(m.group(0)) if m and "n/a" not in cell else None


def robustness_data():
    t = (W.OUT / "tables.md").read_text(encoding="utf-8")
    data = {m: {} for m in W.MODELS}
    # 1. official exams, Qwen3.8 (section 1, Overall column)
    rows = table_rows(t, "## 1. Spread")
    i = rows[0].index("Overall")
    for r in rows[1:]:
        if r[0] in data:
            data[r[0]]["Official exams\nQwen3.8 judge"] = num(r[i])
    # 2. official exams, gpt-oss (section 6)
    rows = table_rows(t, "## 6. Second judge")
    for r in rows[1:]:
        if r[0] in data:
            data[r[0]]["Official exams\ngpt-oss judge"] = num(r[2])
    # 3. extension exams (section 5, Mean column)
    rows = table_rows(t, "## 5. Extension")
    for r in rows[1:]:
        if r[0] in data:
            data[r[0]]["9 more courses\ndrafted keys"] = num(r[-1])
    # 4. multiple choice, no judge: mean of the two exams (strict scoring)
    mc = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(W.RES.glob("mc_*.json"))]
    for m, (md, _, _) in W.MODELS.items():
        full = next((k for k in mc[0] if k.replace("/", "_") == md), None) if mc else None
        if full:
            data[m]["Multiple choice\nno judge"] = st.mean(d[full]["mean_pct"] for d in mc)
    return data


def fig_robustness():
    data = robustness_data()
    cols = ["Official exams\nQwen3.8 judge", "Official exams\ngpt-oss judge", "9 more courses\ndrafted keys",
            "Multiple choice\nno judge"]
    plt = W.plt
    fig, ax = plt.subplots(figsize=W.SLIDE)
    fig.subplots_adjust(left=0.06, right=0.80, top=0.84, bottom=0.14)
    ends = []
    for m, (_, _, col) in W.MODELS.items():
        pts = [(j, data[m].get(c)) for j, c in enumerate(cols) if data[m].get(c) is not None]
        if not pts:
            continue
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):  # dashed where a column is missing (Gemma: extension exams)
            ax.plot([x0, x1], [y0, y1], color=col, linewidth=2.2, alpha=0.85, zorder=2,
                    linestyle="-" if x1 - x0 == 1 else (0, (3, 3)))
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, s=70, color=col, edgecolors=W.SURFACE, linewidths=1.5, zorder=3)
        ends.append([ys[-1], ys[-1], m, col, xs[-1]])
    ends.sort(key=lambda e: -e[0])  # spread the end labels at least 3 points apart, keeping their order
    for i in range(1, len(ends)):
        ends[i][1] = min(ends[i][1], ends[i - 1][1] - 3)
    for y, ly, m, col, x in ends:
        ax.text(x + 0.08, ly, W.disp(m), va="center", fontsize=12, color=col)
    ax.set_xticks(range(len(cols)), cols, fontsize=12, color=W.INK2)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.2, len(cols) - 0.2)
    ax.set_ylim(30, 100)
    ax.set_ylabel("% of points")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    fig.text(0.012, 0.93, "The ranking holds without official keys, without a judge, and under a second judge",
             fontsize=18, weight="semibold", va="bottom")
    W.footnote(fig, "Official exams: six exams with official solutions, 3 samples (DeepSeek 6). 9 more courses: one exam "
                    "each, keys drafted by Claude, 1 sample; Gemma's faded diamond counts its answers to other questions of "
                    "the page, so it is not a score of what it knows. Multiple choice: two Moodle exams scored by script, 3 samples; Gemma's low score there is "
                    "format failure (89% on the answers it formatted, HS2024).")
    W.save(fig, "16_ranking_robustness")
    return data


FULL_NAME = W.DISPLAY


def sample_ranges() -> dict[str, tuple[float, float]]:
    """overall score of each single sample, min and max (tables.md section 1, 'Overall per sample' column)"""
    rows = table_rows((W.OUT / "tables.md").read_text(encoding="utf-8"), "## 1. Spread")
    i = next(j for j, c in enumerate(rows[0]) if c.startswith("Overall per sample"))
    out = {}
    for r in rows[1:]:
        m = re.match(r"\s*(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)", r[i])
        if m:
            out[r[0]] = (float(m.group(1)), float(m.group(2)))
    return out


def mc_parsed() -> dict[str, float]:
    """multiple-choice score counting only the answers the scorer could parse (mean of the two exams)"""
    mc = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(W.RES.glob("mc_*.json"))]
    out = {}
    for m, (md, _, _) in W.MODELS.items():
        full = next((k for k in mc[0] if k.replace("/", "_") == md), None) if mc else None
        if full:
            out[m] = st.mean(d[full]["pct_on_parsed"] for d in mc)
    return out


def extension_scores(model: str, tag: str = "ext1") -> float | None:
    """mean over the extension exams of a model's score, straight from the graded workspaces (tables.md shows n/a for
    Gemma by policy: its answers to other questions of the page count against it, unlike a score of what it knows)"""
    md = W.MODELS[model][0]
    vals = []
    for ws in sorted(W.WS.glob(f"*__synthetic__r-{tag}__perq")):
        g, q = W.grades(ws.name)
        for (d, _), v in g.items():
            if d == md and set(v) >= set(q):
                vals.append(W.pct(v, q))
    return st.mean(vals) if vals else None


def sample_sd() -> dict[str, float]:
    """SD (population) of a model's overall score over its single samples (tables.md section 1, '(SD)' of the
    'Overall per sample' column)"""
    rows = table_rows((W.OUT / "tables.md").read_text(encoding="utf-8"), "## 1. Spread")
    i = next(j for j, c in enumerate(rows[0]) if c.startswith("Overall per sample"))
    out = {}
    for r in rows[1:]:
        m = re.search(r"\((\d+(?:\.\d+)?)\)", r[i])
        if m:
            out[r[0]] = float(m.group(1))
    return out


def fig_lines(ext_gemma: float | None = None, name: str = "19_models_four_evaluations_lines"):
    """figure 18 as lines (the layout of figure 16): the four evaluations along x, one line per model with a soft band
    of one single-sample SD of its official-exam score, the model's name at the end of its line"""
    data, sd = robustness_data(), sample_sd()
    cols = ["Official exams\nQwen3.8 judge", "Official exams\ngpt-oss judge", "9 more courses\ndrafted keys",
            "Multiple choice\nno judge"]
    plt = W.plt
    fig, ax = plt.subplots(figsize=W.SLIDE)
    fig.subplots_adjust(left=0.06, right=0.80, top=0.86, bottom=0.15)
    ends = []
    for m, (_, _, col) in W.MODELS.items():
        pts = [(j, data[m].get(c)) for j, c in enumerate(cols) if data[m].get(c) is not None]
        if ext_gemma is not None and m == "Gemma-4":  # measured on the 9 courses, but not comparable: drawn faded
            pts = sorted(pts + [(2, ext_gemma)])
        if not pts:
            continue
        xs, ys = zip(*pts)
        if m in sd:  # a soft band: stacked, widening, fainter layers around the line
            xi = [x0 + t / 20 for (x0, _), (x1, _) in zip(pts, pts[1:]) for t in range(int(20 * (x1 - x0)))] + [xs[-1]]
            yi = [W.np.interp(x, xs, ys) for x in xi] if hasattr(W, "np") else None
            if yi is None:
                import numpy as np
                yi = list(np.interp(xi, xs, ys))
            for k, w in enumerate((1.0, 0.75, 0.5, 0.25)):
                ax.fill_between(xi, [y - sd[m] * w * 1.6 for y in yi], [y + sd[m] * w * 1.6 for y in yi],
                                color=col, alpha=0.08, linewidth=0, zorder=1)
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):  # dashed where an evaluation is missing for the model
            ax.plot([x0, x1], [y0, y1], color=col, linewidth=2.4, alpha=0.9, zorder=2,
                    linestyle="-" if x1 - x0 == 1 else (0, (3, 3)))
        ax.scatter(xs, ys, s=75, color=col, edgecolors=W.SURFACE, linewidths=1.5, zorder=3)
        ends.append([ys[-1], ys[-1], FULL_NAME.get(m, m), col, xs[-1]])
    ends.sort(key=lambda e: -e[0])  # spread the end labels at least 3 points apart, keeping their order
    for i in range(1, len(ends)):
        ends[i][1] = min(ends[i][1], ends[i - 1][1] - 3)
    for y, ly, m, col, x in ends:
        ax.text(x + 0.08, ly, m, va="center", fontsize=13, color=col, weight="semibold")
    ax.set_xticks(range(len(cols)), cols, fontsize=12, color=W.INK2)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.2, len(cols) - 0.2)
    ax.set_ylim(30, 100)
    ax.set_ylabel("% of points")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    fig.text(0.012, 0.93, "Three strong models within sample noise; the same tiers under every evaluation",
             fontsize=18, weight="semibold", va="bottom")
    W.footnote(fig, "Band: one single-sample SD of the model's official-exam score (1 sample on the 9 courses, so noisier "
                    "there). Gemma's multiple-choice score is strict (20 of 48 answers on one exam had no parsable final "
                    "line). Dashed: no score on that evaluation"
                    + ("; Gemma on the 9 courses includes its answers to other questions of the page." if ext_gemma is not None else "."))
    W.save(fig, name)


# harness, exam, model: the rows of the poster's gain-and-cost figure (figure 11's, per exam, with both judges)
COST_ROWS = [
    ("H-budget", "Mech FS22", "GLM-5.3-Flash"), ("H-budget", "Mech FS22", "Qwen3.6"),
    ("H-budget", "Mech FS22", "DeepSeek-1017"),
    ("H-figure crops", "Mech FS22", "Mistral-Small-3.2"), ("H-figure crops", "Mech FS22", "GLM-5.3-Flash"),
    ("H-figure crops", "Mech FS22", "Qwen3.6"), ("H-figure crops", "Mech HS22", "Gemma-4"),
    ("H-rag", "TTP 23FS", "Qwen3.6"), ("H-rag", "TTP 23FS", "Mistral-Small-3.2"),
    ("H-rag", "TTP 22HS", "Qwen3.6"), ("H-rag", "TTP 22HS", "Mistral-Small-3.2"),
    ("H-tools", "TTP 23FS", "Qwen3.6"), ("H-tools", "TTP 23FS", "Mistral-Small-3.2"),
    ("H-tools", "Physik I", "Mistral-Small-3.2"),
]
H_COLOUR = {"H-budget": W.BLUE, "H-figure crops": W.YELLOW, "H-rag": "#2e8b57", "H-tools": "#d0559b"}


def fig_gain_cost(name: str = "20_gain_two_judges_and_cost"):
    """figure 11 and figure 13p in one: per harness run, the gain under both judges (Mistral against its same-server
    baseline) with the baseline's sample noise, and the tokens it costs (input + output, relative to the baseline)"""
    W.equal_budget()  # fills W.COSTS
    rows = {(r["harness"], r["exam"], r["model"]): r for r in W.gains_two_judges()}
    pick = [(k, rows[k]) for k in COST_ROWS if k in rows]
    print("not found:", [k for k in COST_ROWS if k not in rows])
    n = len(pick)
    plt = W.plt
    H = max(W.SLIDE[1], 0.34 * n + 2.7)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(W.SLIDE[0], H), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.27, right=0.97, top=1 - 1.6 / H, bottom=1.45 / H, wspace=0.06)
    ax.axvline(0, color=W.AXIS, linewidth=1, zorder=1)
    for i, (k, r) in enumerate(pick):
        y = n - 1 - i
        ax.add_patch(plt.Rectangle((-r["sd"], y - 0.4), 2 * r["sd"], 0.8, color="#efeee9", linewidth=0, zorder=0))
        q = r["evals"][0]
        g = r.get("evals_gptoss", (None, 0))[0]
        if g is not None:
            ax.plot([q, g], [y + 0.13, y - 0.13], color=W.NEUTRAL, linewidth=1.5, zorder=2)
            ax.scatter(g, y - 0.13, s=60, marker="D", color=W.ORANGE, edgecolors=W.SURFACE, linewidths=1.5, zorder=3)
        ax.scatter(q, y + 0.13, s=64, marker="o", color=W.BLUE, edgecolors=W.SURFACE, linewidths=1.5, zorder=3)
        ratio = W.COSTS.get(k, (None, None, None))[2]
        if ratio is not None and ratio == ratio:
            ax2.barh(y, ratio - 1, left=1, height=0.55, color=H_COLOUR.get(k[0], W.NEUTRAL), zorder=2)
            ax2.text(max(ratio, 1) + 0.08, y, f"×{ratio:.2f}", va="center", ha="left", fontsize=10.5, color=W.INK2)
        ax.add_patch(plt.Rectangle((-0.012, (y + 0.15) / n), 0.008, 0.7 / n, transform=ax.transAxes,
                                   color=H_COLOUR.get(k[0], W.NEUTRAL), clip_on=False, linewidth=0))
    ax.set_yticks(range(n), [f"{k[0]} · {k[1]} · {W.disp(k[2])}" for k, _ in pick][::-1], fontsize=10.5, color=W.INK2)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, n - 0.3)
    ax.xaxis.grid(True)
    ax2.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax2.set_axisbelow(True)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlim(0.9, 4.6)
    ax2.axvline(1, color=W.AXIS, linewidth=1, zorder=1)
    ax.set_xlabel("gain over the same model's baseline, % of the exam's points")
    ax2.set_xlabel("tokens (input + output), × baseline")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Line2D([], [], marker="o", color=W.BLUE, linestyle="", markersize=8, label="Qwen3.8 judge"),
                       Line2D([], [], marker="D", color=W.ORANGE, linestyle="", markersize=8, label="gpt-oss judge"),
                       Patch(color="#efeee9", label="± the baseline's sample SD")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=11)
    fig.text(0.012, 1 - 0.6 / H, "What each harness gains under two judges, and what it costs in tokens",
             fontsize=16, weight="semibold", va="bottom")
    W.footnote(fig, "Each row: one harness run on one exam and model against the same model's plain answers on the same "
                    "questions, 3 samples. Mistral is compared with its re-run baseline on the same gateway server (meta "
                    "c000, 2 samples). Tokens: input and output of the harness answers (describer calls included; H-budget "
                    "only its rescue calls) relative to the baseline answers.")
    W.save(fig, name)


def gptoss_ranges() -> dict[str, tuple[float, float]]:
    """min and max over a model's single samples of its overall official-exam score under the gpt-oss judge"""
    out = {}
    for m, (md, runs, _) in W.MODELS.items():
        by_s, valid = {}, []
        for c, x, _ in W.EXAMS:
            if (m, x) in W.INVALID:
                continue
            valid.append(x)
            for tag, label, off in runs:
                g, q = W.grades(f"{c}_{x}__official__r-{tag}{'__' + label if label else ''}__perq", "evals_gptoss")
                for (d, smp), v in g.items():
                    if d == md and q and set(v) >= set(q):
                        by_s.setdefault(smp + off, {})[x] = W.pct(v, q)
        full = [st.mean(v.values()) for v in by_s.values() if set(v) >= set(valid)]
        if len(full) > 1:
            out[m] = (min(full), max(full))
    return out


def mc_ranges() -> dict[str, tuple[float, float]]:
    """min and max over a model's single samples of its multiple-choice score (mean of the two exams)"""
    mc = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(W.RES.glob("mc_*.json"))]
    out = {}
    for m, (md, _, _) in W.MODELS.items():
        full = next((k for k in mc[0] if k.replace("/", "_") == md), None) if mc else None
        if full:
            per = [[100 * p / d[full]["total"] for p in d[full]["points_per_sample"]] for d in mc]
            ov = [st.mean(x) for x in zip(*per)]
            out[m] = (min(ov), max(ov))
    return out


def fig_overview():
    """figures 12 and 16 in one: per model, the official-exam score with its single-sample range, the same answers
    under the second judge, the drafted-key courses and the multiple-choice track"""
    data, rng = robustness_data(), sample_ranges()
    gr, mr = gptoss_ranges(), mc_ranges()
    q, g, e, mc = ("Official exams\nQwen3.8 judge", "Official exams\ngpt-oss judge", "9 more courses\ndrafted keys",
                   "Multiple choice\nno judge")
    for m in data:  # Gemma: its score as measured, answers to other questions of the page included
        if data[m].get(e) is None and extension_scores(m) is not None:
            data[m][e] = extension_scores(m)
    ghost = {}
    models = sorted((m for m in W.MODELS if data[m].get(q) is not None), key=lambda m: -data[m][q])
    plt = W.plt
    fig, ax = plt.subplots(figsize=W.SLIDE)
    fig.subplots_adjust(left=0.19, right=0.93, top=0.76, bottom=0.18)
    for k, m in enumerate(models):
        y = -k
        vals = [v for v in [data[m].get(c) for c in (q, g, e, mc)] + [ghost.get(m)] if v is not None]
        ax.plot([min(vals), max(vals)], [y, y], color=W.GRID, linewidth=1.5, zorder=1)  # guide across the row
        if m in rng:  # single-sample range of the official score
            ax.plot(rng[m], [y, y], color=W.BLUE, alpha=0.25, linewidth=12, solid_capstyle="butt", zorder=2)
        for table, col in ((gr, W.BLUE), (mr, W.AQUA)):  # the same for the second judge and the multiple-choice track
            if m in table:
                ax.plot(table[m], [y, y], color=col, alpha=0.25, linewidth=12, solid_capstyle="butt", zorder=2)
        if data[m].get(g) is not None:
            ax.scatter(data[m][g], y, s=110, facecolors=W.SURFACE, edgecolors=W.BLUE, linewidths=2, zorder=4)
        if data[m].get(e) is not None:
            ax.scatter(data[m][e], y, s=120, marker="D", color=W.ORANGE, edgecolors=W.SURFACE, linewidths=1, zorder=4)
        if data[m].get(mc) is not None:
            ax.scatter(data[m][mc], y, s=110, marker="s", color=W.AQUA, edgecolors=W.SURFACE, linewidths=1, zorder=4)
        if data[m].get(e) is None and ghost.get(m) is not None:  # measured, but not comparable: faded
            ax.scatter(ghost[m], y, s=260, marker="D", color=W.ORANGE, alpha=0.3, edgecolors="none", zorder=6)
        ax.scatter(data[m][q], y, s=130, color=W.BLUE, edgecolors=W.SURFACE, linewidths=1.5, zorder=5)
        ax.text(101.5, y, f"{data[m][q]:.1f}", va="center", ha="left", fontsize=12, color=W.BLUE, weight="semibold")
    ax.set_yticks([-k for k in range(len(models))], [FULL_NAME.get(m, m) for m in models], fontsize=13, color=W.INK2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(30, 100)
    ax.set_ylim(-len(models) + 0.4, 0.6)
    ax.set_xlabel("% of points")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=10, color=W.BLUE, label="official exams, Qwen3.8 judge"),
        plt.Line2D([], [], color=W.BLUE, alpha=0.25, linewidth=10, label="single samples (range)"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=10, markerfacecolor=W.SURFACE, markeredgecolor=W.BLUE,
                   markeredgewidth=2, label="official exams, gpt-oss judge"),
        plt.Line2D([], [], marker="D", linestyle="", markersize=9, color=W.ORANGE, label="9 more courses, drafted keys"),
        plt.Line2D([], [], marker="s", linestyle="", markersize=9, color=W.AQUA, label="multiple choice, no judge"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=3, fontsize=12,
              handlelength=1.5, handletextpad=0.9, columnspacing=1.2)
    fig.text(0.012, 0.93, "Three strong models within sample noise; the same tiers under every evaluation",
             fontsize=18, weight="semibold", va="bottom")
    W.footnote(fig, "Official exams: six exams with official solutions, mean over 3 samples (DeepSeek 6); the bands span "
                    "the overall score of single samples (also under gpt-oss, which re-graded the same answers, and on "
                    "multiple choice). 9 more courses: one exam each, keys drafted by Claude, 1 sample, so no band; Gemma's score includes its answers to other questions "
                    "of the page. Multiple choice: two Moodle exams scored by "
                    "script (strict: Gemma's 50% on one exam includes 20 of 48 answers with no parsable final line).")
    W.save(fig, "18_models_four_evaluations")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    fig_gains_poster()
    fig_overview()
    fig_lines(ext_gemma=extension_scores("Gemma-4"))
    fig_gain_cost()
    d = fig_robustness()
    for m, v in d.items():
        print(m, {k.replace(chr(10), " "): round(x, 1) for k, x in v.items() if x is not None})
