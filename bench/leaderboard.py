"""Leaderboard over several exams: one per-question workspace per exam, all graded into the same evals folder.

    python bench/leaderboard.py [--pattern "*__official__r-b7__perq"] [--evals evals] [--out bench/figures]

Prints, per model, the mean % per exam (mean over samples) and the overall mean (every exam weighted equally), with
the min-max over samples; writes leaderboard.csv plus two figures:
  leaderboard_models.png   one row per model: a dot per exam, a tick at the overall mean
  leaderboard_heatmap.png  model x exam, mean % per cell
Answers that are not graded yet are skipped and counted, so the script also works on a run that is still going.
"""
import argparse
import collections
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_results import BASE, INK, MUTED, SURFACE, model_name, style  # noqa: E402

WS = Path(__file__).resolve().parent / "workspaces" / "pages"
SHORT = {"Mechanik_FS2022_EN": "Mechanik FS22", "Mechanik_HS2022": "Mechanik HS22", "TTP_2022HS": "TTP 22HS",
         "TTP_2023FS": "TTP 23FS", "Chemie_II_2022_FS_nosol": "Chemie II 22FS", "Chemie_II_2023_FS_nosol": "Chemie II 23FS",
         "Physik_I_2021HS": "Physik I 21HS"}


def exam_label(ws_name: str) -> str:
    exam = ws_name.split("_", 1)[1].split("__")[0] if "_" in ws_name else ws_name
    for key, short in SHORT.items():
        if key in ws_name:
            return short
    return exam


def load(ws: Path, evals: str):
    """-> {(model, sample): percent}, ungraded count. A sample counts only when every question of it is graded."""
    mapping = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))
    qmax = {i["rubric_item"]: i["max_points"]
            for i in json.loads((ws / "rubric_manifest.json").read_text(encoding="utf-8"))["items"]}
    got = collections.defaultdict(dict)
    for f in ws.glob(f"questions/*/{evals}/Exam*.json"):
        for g in json.loads(f.read_text(encoding="utf-8"))["grades"]:
            got[f.stem][g["rubric_item"]] = g["awarded_points"]
    out, ungraded = {}, 0
    for exam_id, entry in mapping.items():
        grades = got.get(exam_id, {})
        if set(grades) >= set(qmax):
            out[(model_name(entry["model_dir"]), entry["sample"])] = 100 * sum(grades[q] for q in qmax) / sum(qmax.values())
        else:
            ungraded += 1
    return out, ungraded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default="*__official__r-b7__perq")
    ap.add_argument("--evals", default="evals")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    table = collections.defaultdict(dict)  # model -> exam -> [percent per sample]
    exams = []
    for ws in sorted(WS.glob(args.pattern)):
        scores, ungraded = load(ws, args.evals)
        label = exam_label(ws.name)
        exams.append(label)
        for (model, _), pct in scores.items():
            table[model].setdefault(label, []).append(pct)
        print(f"{label:16} {len(scores):3} answer sets graded" + (f", {ungraded} not yet" if ungraded else ""))
    if not table:
        raise SystemExit(f"no graded workspace matches {args.pattern}")
    overall = {m: statistics.mean(statistics.mean(v) for v in table[m].values()) for m in table}
    models = sorted(table, key=overall.get, reverse=True)

    print(f"\n{'model':20}" + "".join(f"{e:>16}" for e in exams) + f"{'overall':>10}")
    rows = []
    for m in models:
        cells = []
        for e in exams:
            v = table[m].get(e)
            cells.append(f"{statistics.mean(v):5.1f} ({min(v):.0f}-{max(v):.0f})" if v else "-")
            rows.append({"model": m, "exam": e, "samples": len(v or []), "mean_pct": round(statistics.mean(v), 2) if v else "",
                         "min_pct": round(min(v), 2) if v else "", "max_pct": round(max(v), 2) if v else ""})
        n = len(table[m])
        print(f"{m:20}" + "".join(f"{c:>16}" for c in cells) + f"{overall[m]:9.1f}%" + (f"  (only {n} exams)" if n < len(exams) else ""))
    with open(args.out / "leaderboard.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # one row per model: a dot per exam (its mean over samples), a tick at the overall mean
    fig, ax = plt.subplots(figsize=(9, 0.9 + 0.75 * len(models)), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    for i, m in enumerate(models):
        y = -i
        xs = [statistics.mean(v) for v in table[m].values()]
        ax.scatter(xs, [y] * len(xs), s=90, color=BASE, alpha=0.75, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.plot([overall[m]] * 2, [y - 0.3, y + 0.3], color=INK, linewidth=2.5, zorder=4, solid_capstyle="round")
        ax.text(101.5, y, f"{overall[m]:.0f}%", va="center", fontsize=12, color=INK)
    ax.set_yticks([-i for i in range(len(models))], models, fontsize=12, color=INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(-len(models) + 0.4, 0.6)
    ax.set_xlabel(f"% of points; dot = one exam, tick = mean over {len(exams)} exams", fontsize=11, color=MUTED)
    ax.set_title("Raw models on ETH exams with official solutions", loc="left", fontsize=14, color=INK)
    fig.tight_layout()
    fig.savefig(args.out / "leaderboard_models.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)

    # model x exam heatmap
    data = [[statistics.mean(table[m][e]) if e in table[m] else float("nan") for e in exams] for m in models]
    cmap = LinearSegmentedColormap.from_list("blue", ["#FFFFFF", "#C9D9F2", BASE, "#123C7A"])
    fig, ax = plt.subplots(figsize=(1.8 + 1.25 * len(exams), 0.9 + 0.6 * len(models)), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.imshow(data, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            if v == v:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=11, color="#FFFFFF" if v > 55 else INK)
    ax.set_xticks(range(len(exams)), [e.replace(" ", "\n", 1) for e in exams], fontsize=10, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(models)), models, fontsize=11, color=INK)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(exams))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(models))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=3)
    ax.tick_params(which="minor", length=0)
    ax.set_title("% of points per exam (mean over samples)", loc="left", fontsize=13, color=INK, pad=10)
    fig.tight_layout()
    fig.savefig(args.out / "leaderboard_heatmap.png", facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"\nwrote {args.out / 'leaderboard.csv'}, leaderboard_models.png, leaderboard_heatmap.png")


if __name__ == "__main__":
    main()
