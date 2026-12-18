"""Figure 11: gain and token cost per harness run, side by side (bench/cost_analysis.py writes cost_analysis.json first).

One row per (harness, model, exam); Mechanik FS2022 and HS2022 are combined (196 points). Left: gain in % of the
exam's points (3 samples). Right: tokens per exam attempt (input + output, describer calls included for H-figure, only
the rescue calls for H-budget) relative to the baseline. Bars wear the harness colour of the other figures.

    python -I bench/make_figure_cost.py
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import AXIS, HCOL, INK2, MUTED, NEUTRAL, VIOLET, footnote, plt, save  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
# (key in cost_analysis.json, legend label, colour, hatch)
HARN = [("H-figure crops only", "H-figure, crops only", VIOLET, ""),
        ("H-figure (crops + own description)", "H-figure, crops + own description", VIOLET, "////"),
        ("H-budget (rescue cut-off answers)", "H-budget", HCOL["H-budget"], ""),
        ("H-rag (strict guard, k=4)", "H-rag", HCOL["H-rag"], ""),
        ("H-tools (Python sandbox)", "H-tools", HCOL["H-tools"], "")]
MODEL = {"GLM-5.3-Flash": "GLM", "Qwen3.6": "Qwen3.6", "Mistral-Small-3.2": "Mistral", "Gemma-4": "Gemma"}
EXAM = {"Mechanik_FS2022_EN": "Mechanik", "Mechanik_HS2022": "Mechanik", "Chemie_II_2023_FS_nosol": "Chemie II",
        "TTP_2023FS": "TTP 23FS", "TTP_2022HS": "TTP 22HS", "Physik_I_2021HS": "Physik I"}


def combined(rows):
    """Mechanik FS + HS -> one row per (harness, model): points and tokens added."""
    acc = collections.OrderedDict()
    for r in rows:
        k = (r["harness"], r["model"], EXAM[r["exam"]])
        a = acc.setdefault(k, {"gain_points": 0.0, "points": 0.0, "base": 0.0, "arm": 0.0, "mismatch": False})
        a["mismatch"] |= r.get("server_mismatch", False)
        a["gain_points"] += r["gain_points"]
        a["points"] += r["points"]
        a["base"] += r["base_in"] + r["base_out"]
        a["arm"] += r["arm_in"] + r["arm_out"]
    return [(k, 100 * a["gain_points"] / a["points"], a["arm"] / a["base"], a["mismatch"]) for k, a in acc.items()]


def main():
    rows = combined(json.loads((RES / "cost_analysis.json").read_text(encoding="utf-8")))
    order = {h[0]: i for i, h in enumerate(HARN)}
    rows.sort(key=lambda x: (order[x[0][0]], -x[1]))
    style = {h[0]: h for h in HARN}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.33, 9), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    ys = list(range(len(rows)))[::-1]
    for y, ((h, m, e), gain, ratio, mism) in zip(ys, rows):
        _, _, col, hatch = style[h]
        if mism:  # baseline and harness answered by different gateway servers: the gain is not the harness's
            col, hatch = NEUTRAL, "...."
        ax1.barh(y, gain, height=0.62, color=col, hatch=hatch, edgecolor="white", linewidth=0, zorder=2)
        ax1.text(gain + (0.4 if gain >= 0 else -0.4), y, f"{gain:+.1f}", va="center",
                 ha="left" if gain >= 0 else "right", fontsize=10, color=INK2)
        ax2.barh(y, ratio - 1, left=1, height=0.62, color=col, hatch=hatch, edgecolor="white", linewidth=0, zorder=2)
        ax2.text(max(ratio, 1) + 0.05, y, f"×{ratio:.2f}", va="center", ha="left", fontsize=10, color=INK2)
    ax1.set_yticks(ys, [f"{MODEL[m]} · {e}{' *' if mism else ''}" for (h, m, e), _, _, mism in rows], fontsize=10.5)
    ax1.tick_params(axis="y", length=0)
    ax1.axvspan(-2, 2, color="#efeee9", zorder=0)
    ax1.axvline(0, color=AXIS, lw=1, zorder=1)
    ax1.set_xlim(-20, 15)
    ax1.set_xlabel("gain over baseline, % of the exam's points")
    ax2.axvline(1, color=AXIS, lw=1, zorder=1)
    ax2.set_xlim(0.7, 4.4)
    ax2.set_xlabel("tokens per exam attempt, × baseline")
    ax2.tick_params(axis="y", length=0)
    # group separators between harnesses
    prev = None
    for y, ((h, _, _), _, _, _) in zip(ys, rows):
        if prev is not None and h != prev:
            for ax in (ax1, ax2):
                ax.axhline(y + 0.5, color="#e1e0d9", lw=1, zorder=1)
        prev = h
    ax1.legend(handles=[Patch(facecolor=c, hatch=ht, edgecolor="white", label=lab) for _, lab, c, ht in HARN],
               loc="lower left", bbox_to_anchor=(0, 1.01), ncol=5, fontsize=10.5, handlelength=1.6)
    fig.suptitle("What each harness gains, and what it costs in tokens", x=0.012, ha="left", fontsize=18,
                 fontweight="semibold")
    footnote(fig, "Mean over 3 samples, Qwen3.8 judge; Mechanik = FS2022 + HS2022 (196 points), FS2022 with the corrected "
                  "5.a/5.b key. Tokens = input (page images and text) + output (reasoning included); H-figure includes "
                  "its describer calls, H-budget only its rescue calls. Grey band: ±2%, the size of judge and sample "
                  "noise. * grey dotted: Mistral's baseline and harness answers came from different gateway servers, so "
                  "the gain is not the harness's (benchmark-6-exams.md 4.2); Mistral on Mechanik uses a same-server "
                  "baseline (b9).")
    fig.subplots_adjust(left=0.15, right=0.97, top=0.88, bottom=0.13, wspace=0.06)
    save(fig, "11_cost_vs_gain")


if __name__ == "__main__":
    main()
