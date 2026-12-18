"""Report analyses from data already on disk (no model calls). Writes bench/results/wrapup/report_analyses.md and
figure 17. Run bench/wrapup_analysis.py first (tables.md).

    python -I bench/report_analyses.py

1. Best of 3: how much a perfect picker of each model's best sample per question would add (the ceiling of voting,
   checking and selection harnesses), per model and exam.
2. Open questions vs multiple choice: the same models on judged open answers and on script-scored MC items.
3. Cost against score: output tokens per answer and score, one point per model (figure 17).
4. Rank agreement: Kendall's tau between the model rankings of the four evaluations of figure 16.
"""
from __future__ import annotations

import itertools
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrapup_analysis as W  # noqa: E402
import make_poster_figures as P  # noqa: E402


def best_of_3():
    lines = ["## 1. Best of 3: what a perfect choice among a model's own samples would add", "",
             "Mean of single samples → best sample per question (chosen with the key, an upper bound), % of the exam's "
             "points, first 3 samples. The gap is the most any voting, checking or selection harness could gain.", "",
             "| Model | " + " | ".join(lab for _, _, lab in W.EXAMS) + " | Overall gap |",
             "|---" * (len(W.EXAMS) + 2) + "|"]
    for m in W.MODELS:
        cells, gaps = [], []
        for c, x, _ in W.EXAMS:
            if (m, x) in W.INVALID:
                cells.append("n/a")
                continue
            g, qmax, _ = W.baseline(m, x, c)
            ss = sorted(g)[:3]
            if len(ss) < 2:
                cells.append("–")
                continue
            total = sum(qmax.values())
            mean = st.mean(sum(g[s].values()) for s in ss)
            best = sum(max(g[s].get(q, 0) for s in ss) for q in qmax)
            gaps.append(100 * (best - mean) / total)
            cells.append(f"{100 * mean / total:.0f} → {100 * best / total:.0f}")
        lines.append(f"| {m} | " + " | ".join(cells) + f" | **+{st.mean(gaps):.1f}** |" if gaps else "")
    return "\n".join(lines)


def open_vs_mc(data):
    lines = ["## 2. Open questions against multiple choice", "",
             "Official exams (judged open answers, Qwen3.8) against the two multiple-choice exams (script-scored), % of "
             "points. Different courses, so compare the gap between models, not the levels.", "",
             "| Model | Open (official exams) | Multiple choice | Difference |", "|---|---|---|---|"]
    for m in W.MODELS:
        o, mc = data[m].get("Official exams\nQwen3.8 judge"), data[m].get("Multiple choice\nno judge")
        if o is not None and mc is not None:
            lines.append(f"| {m} | {o:.1f} | {mc:.1f} | {mc - o:+.1f} |")
    return "\n".join(lines)


def cost_vs_score():
    """figure 17: output tokens per answer against score (six official exams, all samples)"""
    t = (W.OUT / "tables.md").read_text(encoding="utf-8")
    cost = {r[0]: r for r in P.table_rows(t, "## 2. Cost")[1:]}
    score = {r[0]: P.num(r[P.table_rows(t, "## 1. Spread")[0].index("Overall")]) for r in P.table_rows(t, "## 1. Spread")[1:]}
    pts = []
    for m, (_, _, col) in W.MODELS.items():
        if m in cost and score.get(m) is not None:
            out_k = float(cost[m][3].rstrip("k"))
            pts.append((m, out_k, score[m], col, cost[m][7]))
    plt = W.plt
    fig, ax = plt.subplots(figsize=W.SLIDE)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.84, bottom=0.15)
    for m, x, y, col, per_point in pts:
        ax.scatter(x, y, s=140, color=col, edgecolors=W.SURFACE, linewidths=2, zorder=3)
        left = m == "DeepSeek-1017"  # its label would run into GLM's
        ax.text(x - 0.15 if left else x + 0.15, y + 1.2, f"{W.disp(m)}\n{per_point} tokens per point", fontsize=11, color=col,
                va="bottom", ha="right" if left else "left")
    ax.set_xlabel("output tokens per answer, thousands (reasoning included)")
    ax.set_ylabel("score, % of points (six official exams)")
    ax.set_xlim(0, max(p[1] for p in pts) * 1.3)
    ax.set_ylim(30, 100)
    ax.grid(True)
    ax.set_axisbelow(True)
    fig.text(0.012, 0.93, "The strong models reason 5-8k tokens per answer; DeepSeek gets the most per token, Mistral "
             "is cheapest but 30 points lower", fontsize=16, weight="semibold", va="bottom")
    W.footnote(fig, "Mean output tokens per answer over all exams and samples (b7 settings, 32k limit), against the "
                    "3-sample score of figure 12. Tokens per point = output tokens per point earned.")
    W.save(fig, "17_cost_vs_score")
    lines = ["## 3. Cost against score (figure 17)", "", "| Model | Output tokens per answer | Score | Tokens per point |",
             "|---|---|---|---|"] + [f"| {m} | {x:.1f}k | {y:.1f} | {pp} |" for m, x, y, _, pp in pts]
    return "\n".join(lines)


def kendall(a: list[float], b: list[float]) -> float:
    c = d = 0
    for i, j in itertools.combinations(range(len(a)), 2):
        s = (a[i] - a[j]) * (b[i] - b[j])
        c += s > 0
        d += s < 0
    return (c - d) / (c + d) if c + d else float("nan")


def rank_agreement(data):
    cols = ["Official exams\nQwen3.8 judge", "Official exams\ngpt-oss judge", "9 more courses\ndrafted keys",
            "Multiple choice\nno judge"]
    short = ["Official, Qwen3.8", "Official, gpt-oss", "Extension", "Multiple choice"]
    lines = ["## 4. Rank agreement between the four evaluations (Kendall's tau)", "",
             "Over the models scored by both evaluations (Gemma has no extension score). 1 = same order, 0 = unrelated.", "",
             "| | " + " | ".join(short) + " |", "|---" * (len(cols) + 1) + "|"]
    for i, a in enumerate(cols):
        row = []
        for j, b in enumerate(cols):
            ms = [m for m in W.MODELS if data[m].get(a) is not None and data[m].get(b) is not None]
            row.append("–" if i == j else f"{kendall([data[m][a] for m in ms], [data[m][b] for m in ms]):.2f} ({len(ms)})")
        lines.append(f"| {short[i]} | " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    data = P.robustness_data()
    parts = [best_of_3(), open_vs_mc(data), cost_vs_score(), rank_agreement(data)]
    text = "# Report analyses (generated by bench/report_analyses.py)\n\n" + "\n\n".join(parts) + "\n"
    (W.OUT / "report_analyses.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
