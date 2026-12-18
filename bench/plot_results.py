"""Figures from per-question workspaces (build_workspace.py --per-question + judge_workspace.py).

    python bench/plot_results.py [--out bench/figures]

Writes four PNGs:
  ttp_tools_samples.png     TTP 2022HS, with vs without tools: one dot per sample, tick = mean
  chemie2_rag_judges.png    Chemie II 2023 FS, DeepSeek with vs without RAG, under each judge run
  judge_agreement.png       how often a re-grade gives a different grade, per question
  ttp_per_question.png      TTP 2022HS, share of points per question for every model and arm

Each figure reads the grades straight from bench/workspaces/pages/<ws>/questions/<q>/<evals>/ExamNNN.json, with
mapping.json saying which model and sample each ExamNNN is. To plot another exam, add an entry to FIGURES-style
lists at the bottom; the loaders work for any per-question workspace.
"""
import argparse
import collections
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

WS = Path(__file__).resolve().parent / "workspaces" / "pages"
# deck colours; BASE/HARNESS pass the dataviz palette validator (CVD ΔE 26, contrast >= 3:1 on SURFACE)
BASE, HARNESS = "#1D5FBF", "#B8691C"
INK, MUTED, GRID, SURFACE = "#14213D", "#5B6B86", "#DAD7CE", "#F7F6F2"
NAMES = {"deepseek-ai_DeepSeek-V4.1-Flash": "DeepSeek-V4.1-Flash", "zai-org_GLM-5.3-Flash": "GLM-5.3-Flash",
         "Qwen_Qwen3.6-35B-A3B": "Qwen3.6-35B", "google_gemma-4-31B-it": "Gemma-4-31B",
         "mistralai_Mistral-Small-3.2-24B-Instruct-2506": "Mistral-Small-3.2"}


def model_name(model_dir):
    m = model_dir.split("_", 1)[1]
    return NAMES.get(m, m)


def load(ws_name, evals):
    """-> (grades, qmax): grades[(model, sample)][question] = points; qmax[question] = max points."""
    ws = WS / ws_name
    mapping = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))
    qmax = {i["rubric_item"]: i["max_points"]
            for i in json.loads((ws / "rubric_manifest.json").read_text(encoding="utf-8"))["items"]}
    grades = collections.defaultdict(dict)
    for f in ws.glob(f"questions/*/{evals}/Exam*.json"):
        entry = mapping[f.stem]
        for g in json.loads(f.read_text(encoding="utf-8"))["grades"]:
            grades[(model_name(entry["model_dir"]), entry["sample"])][g["rubric_item"]] = g["awarded_points"]
    missing = [(k, q) for k, v in grades.items() for q in qmax if q not in v]
    if missing:
        raise SystemExit(f"{ws_name}/{evals}: {len(missing)} ungraded (model, sample, question), e.g. {missing[:3]}")
    return grades, qmax


def totals(grades, model):
    """Per-sample totals of one model, ordered by sample."""
    return [sum(v.values()) for (m, s), v in sorted(grades.items()) if m == model]


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def plot_samples(groups, max_points, base_label, harness_label, title, out):
    """groups: [(group label, [base totals], [harness totals])]. One dot per sample, a tick at the mean."""
    fig, ax = plt.subplots(figsize=(9, 1.0 + 1.25 * len(groups)), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    values = [v for _, b, h in groups for v in b + h]
    lo, hi = int(min(values)) - 1, min(max_points, int(max(values)) + 2)
    yticks, ylabels = [], []
    for g, (label, base, harness) in enumerate(groups):
        for r, (vals, colour, arm) in enumerate(((base, BASE, base_label), (harness, HARNESS, harness_label))):
            y = -(g * 3 + r)
            seen = collections.Counter()
            for v in vals:  # identical totals sit side by side vertically instead of hiding each other
                off = 0.2 * seen[v] * (-1) ** seen[v]
                seen[v] += 1
                ax.scatter(v, y + off, s=110, color=colour, edgecolor=SURFACE, linewidth=2, zorder=3)
            mean = statistics.mean(vals)
            ax.plot([mean, mean], [y - 0.32, y + 0.32], color=INK, linewidth=2.5, zorder=4, solid_capstyle="round")
            ax.text(hi + 0.4, y, f"{mean:.1f}", va="center", ha="left", fontsize=12, color=INK)
            yticks.append(y)
            ylabels.append(arm)
        ax.text(lo, -(g * 3) + 0.75, label, fontsize=13, fontweight="bold", color=INK, va="center")
    ax.set_yticks(yticks, ylabels, fontsize=11, color=MUTED)
    ax.set_ylim(-(len(groups) * 3 - 1) - 0.4, 1.2)
    ax.set_xlim(lo, hi)
    ax.set_xlabel(f"points out of {max_points:g}  (mean of the samples on the right)", fontsize=11, color=MUTED)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=9, color=BASE, label=base_label),
               Line2D([], [], marker="o", linestyle="", markersize=9, color=HARNESS, label=harness_label),
               Line2D([], [], marker="|", linestyle="", markersize=14, markeredgewidth=2.5, color=INK,
                      label="mean")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False, fontsize=11,
              labelcolor=INK)
    ax.set_title(title, loc="left", fontsize=14, color=INK, pad=34)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def plot_agreement(pairs, title, out):
    """pairs: [(label, grades_a, grades_b)]; bars count questions by (b - a) points, one panel per pair."""
    fig, axes = plt.subplots(1, len(pairs), figsize=(4.6 * len(pairs), 3.4), dpi=200, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, (label, a, b) in zip(axes, pairs):
        style(ax)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRID, linewidth=1)
        diffs = collections.Counter(b[k][q] - a[k][q] for k in a for q in a[k])
        xs = sorted(set(diffs) | {0})
        n = sum(diffs.values())
        ax.bar(range(len(xs)), [diffs[x] for x in xs], width=0.6,
               color=[BASE if x == 0 else MUTED for x in xs], edgecolor=SURFACE, linewidth=2)
        for i, x in enumerate(xs):
            ax.text(i, diffs[x] + n * 0.015, f"{diffs[x]}", ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_xticks(range(len(xs)), [f"{x:+g}" if x else "same" for x in xs], fontsize=11)
        ax.set_title(f"{label}\n{100 * diffs[0] / n:.0f}% of {n} grades identical", fontsize=12, color=INK,
                     loc="left")
        ax.set_xlabel("second grade minus first (points)", fontsize=10, color=MUTED)
    axes[0].set_ylabel("question grades", fontsize=11, color=MUTED)
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, color=INK)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def plot_per_question(columns, qmax, title, out):
    """columns: [(label, grades, model)]; cell = mean share of the question's points over samples."""
    qs = list(qmax)
    data = [[statistics.mean(v[q] for (m, _), v in g.items() if m == model) / qmax[q] for _, g, model in columns]
            for q in qs]
    cmap = LinearSegmentedColormap.from_list("blue", ["#FFFFFF", "#C9D9F2", BASE, "#123C7A"])
    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(columns), 0.42 * len(qs) + 1.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.imshow(data, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(data):
        for j, share in enumerate(row):
            if share < 0.999:  # label only where points were lost
                ax.text(j, i, f"{share * qmax[qs[i]]:.1f}", ha="center", va="center", fontsize=10,
                        color="#FFFFFF" if share > 0.55 else INK)
    ax.set_xticks(range(len(columns)), [c[0] for c in columns], fontsize=10, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(qs)), [f"{q}  ({qmax[q]:g})" for q in qs], fontsize=10, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(columns))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(qs))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title(title, loc="left", fontsize=13, color=INK, pad=12)
    fig.text(0.01, 0.005, "Cells: mean points over samples, shown only where points were lost; "
             "dark = full marks. Question max in brackets.", fontsize=9, color=MUTED)
    fig.tight_layout()
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # TTP 2022HS, tools vs none, graded by gpt-oss-120b
    ttp = "Thermal and Transport Properties_TTP_2022HS__official"
    t_base, qmax = load(f"{ttp}__perq", "evals_gptoss")
    t_tools, _ = load(f"{ttp}__h-tools__perq", "evals_gptoss")
    models = ["GLM-5.3-Flash", "Mistral-Small-3.2"]
    plot_samples([(m, totals(t_base, m), totals(t_tools, m)) for m in models], sum(qmax.values()),
                 "without tools", "with tools", "TTP 2022HS: the calculator does not move the score",
                 args.out / "ttp_tools_samples.png")
    plot_per_question([(f"{m.split('-')[0]}\n{arm}", g, m) for m in models
                       for arm, g in (("without", t_base), ("tools", t_tools))], qmax,
                      "TTP 2022HS: points per question (gpt-oss judge)", args.out / "ttp_per_question.png")

    # Chemie II 2023 FS, DeepSeek, RAG vs none, under three judge runs
    ch = "Chemie II_Chemie_II_2023_FS_nosol__official"
    judges = [("evals", "Qwen3.8 judge"), ("evals_gptoss", "gpt-oss judge, pass 1"),
              ("evals_gptoss_r2", "gpt-oss judge, pass 2")]
    c = {ev: (load(f"{ch}__perq", ev)[0], load(f"{ch}__h-rag-noexams__perq", ev)[0]) for ev, _ in judges}
    cmax = sum(load(f"{ch}__perq", "evals")[1].values())
    ds = "DeepSeek-V4.1-Flash"
    plot_samples([(label, totals(c[ev][0], ds), totals(c[ev][1], ds)) for ev, label in judges], cmax,
                 "without RAG", "with RAG", "Chemie II 2023 FS, DeepSeek: RAG gain under three judge runs",
                 args.out / "chemie2_rag_judges.png")

    # judge agreement on the same Chemie II answers (both arms pooled)
    def pooled(ev):
        base, rag = c[ev]
        return {**{("base",) + k: v for k, v in base.items()}, **{("rag",) + k: v for k, v in rag.items()}}
    plot_agreement([("gpt-oss pass 1 → pass 2", pooled("evals_gptoss"), pooled("evals_gptoss_r2")),
                    ("Qwen3.8 → gpt-oss pass 1", pooled("evals"), pooled("evals_gptoss"))],
                   "Chemie II: re-grading the same answers", args.out / "judge_agreement.png")


if __name__ == "__main__":
    main()
