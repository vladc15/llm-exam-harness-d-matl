"""Where the points go, on the six-exam benchmark (b7 runs, official keys; the models and samples of wrapup_analysis.py).

    python -I bench/loss_breakdown.py classify [--workers 8]   # every answer that lost points -> causes (LLM, cached)
    python -I bench/loss_breakdown.py types                    # every question -> type + needs-a-figure (LLM, cached)
    python -I bench/loss_breakdown.py validate                 # classifier vs the hand labels of Phase C
    python -I bench/loss_breakdown.py report                   # tables (results/wrapup/loss_breakdown.md) + figures

Lost points are split into causes:
- no answer: the answer was cut off (token limit, 30-minute limit) or empty. Decided by script from finish_reason,
  never by the LLM;
- every other lost point: Qwen3.8-27B (SwissAI-Research, the benchmark's judge model; open weights, so the key may be
  sent) reads the question, the reference answer, the judge's explanation and the end of the answer, and splits the
  lost points among figure misread / method or concept / incomplete / arithmetic or algebra / answered another
  question / other. The split is rescaled to the lost points exactly.
Question types (calculation, derivation, conceptual, sketch; and whether answering needs information read from a
figure, plot, structure or table) come from the same model, once per question.

validate re-labels the Phase C answers (Mechanik FS2022, Kimi key as it was then, 5 models x 1 sample) that
harness-experiments.md section 5 sorted by hand, and compares the totals per model and cause.
Caches and tables live under bench/results/ (gitignored: they quote exam questions and keys).
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wrapup_analysis as W  # noqa: E402


def chat(*a, **k):  # imported lazily: report needs no gateway client
    from llm import chat as _chat
    return _chat(*a, **k)


def strict_json(text):
    from llm import strict_json as _sj
    return _sj(text)

MODEL = "SwissAI-Research/Qwen/Qwen3.8-27B"
OUT = W.RES / "loss_breakdown"
CATS = ["figure", "method", "incomplete", "arithmetic", "other_question", "other"]
NAMES = {"no_answer": "No answer (cut off)", "figure": "Figure misread", "method": "Wrong method or concept",
         "incomplete": "Incomplete", "arithmetic": "Arithmetic or algebra",
         "other_question": "Answered another question", "other": "Other"}
ORDER = ["figure", "method", "incomplete", "arithmetic", "other_question", "no_answer", "other"]
TYPES = ["calculation", "derivation", "conceptual", "sketch"]

SYSTEM = """You analyse why an answer in a university exam (materials science, ETH Zurich) lost points. You get the
question, the reference answer with its marking criteria, the grader's explanation, and the end of the answer.
Split the LOST points among these causes (use the grader's explanation as the main evidence):
- figure: the answer misread or misinterpreted information given in a figure, diagram, plot, chemical structure or
  table of the exam (geometry, angles, directions, labels, values read off a plot). Only when the error starts there.
- method: wrong approach, formula, model, physical or chemical concept, or a wrong fact (wrong recall).
- incomplete: the right direction, but required parts are missing or too vague (a sub-result, a justification, a
  case, a sketch detail, units, the final value not stated).
- arithmetic: right method and inputs, but a computation, algebra, sign or unit-conversion error.
- other_question: the answer addresses a different question or sub-part than the one asked.
- other: none of these, or the grader seems to be wrong (say so in the reason).
Reply with JSON only: {"split": {"figure": x, "method": x, "incomplete": x, "arithmetic": x, "other_question": x,
"other": x}, "reason": "<one sentence>"}. The values are points and must sum to the lost points."""

TYPE_SYSTEM = """You classify a university exam question (materials science, ETH Zurich). You get the question and
its reference answer. Reply with JSON only: {"type": "calculation" | "derivation" | "conceptual" | "sketch",
"figure": true | false}.
- calculation: a numerical result is required.
- derivation: a symbolic derivation, proof or formula is required, no number.
- conceptual: explanation, definition, recall of facts, reasoning in words, naming, choosing among options.
- sketch: the main task is a drawing, sketch, diagram or plot.
- figure: true when answering requires reading information from a figure, diagram, plot, chemical structure or table
  printed in the exam (not when the figure only illustrates)."""


def key_items(course: str, exam: str, key_json: dict | None = None) -> dict:
    d = key_json or json.loads((W.ROOT / "reference_llm" / course / f"{exam}__official.json").read_text(encoding="utf-8"))
    return {W.qkey(i["id"]): i for i in d["items"]}


def explanations(ws_name: str, model_dir: str | None, offset: int = 0) -> dict:
    """{(model dir, sample + offset, qkey): (awarded, max, explanation)} from a per-question workspace"""
    ws = W.WS / ws_name
    if not (ws / "mapping.json").exists():
        return {}
    mp = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))
    out = {}
    for f in ws.glob("questions/*/evals/Exam*.json"):
        e = mp[f.stem]
        if model_dir and e["model_dir"] != model_dir:
            continue
        for g in json.loads(f.read_text(encoding="utf-8"))["grades"]:
            out[(e["model_dir"], e["sample"] + offset, W.qkey(g["rubric_item"]))] = (
                g["awarded_points"], g["max_points"], g.get("explanation", ""))
    return out


def benchmark_cases():
    """Every graded answer of the six-exam table: (model, course, exam, sample, qkey, awarded, max, expl, answer)."""
    for m, (md, runs, _) in W.MODELS.items():
        for c, x, _ in W.EXAMS:
            if (m, x) in W.INVALID:
                continue
            g_all, qmax, a_all = W.baseline(m, x, c)
            ex = {}
            for tag, label, off in runs:
                ex.update(explanations(f"{c}_{x}__official__r-{tag}{'__' + label if label else ''}__perq", md, off))
            for s in g_all:
                for q in qmax:
                    aw, mx, expl = ex.get((md, s, q), (g_all[s].get(q, 0), qmax[q], ""))
                    yield m, c, x, s, q, aw, mx, expl, a_all.get((q, s))


def label_prompt(item: dict, lost: float, mx: float, expl: str, answer: str) -> str:
    rub = item.get("rubric")
    rub = rub if isinstance(rub, str) else json.dumps(rub, ensure_ascii=False)
    return (f"QUESTION ({mx:g} points):\n{item.get('question', '')[:3000]}\n\n"
            f"REFERENCE ANSWER:\n{str(item.get('final_answer', ''))[:1500]}\n\nMARKING CRITERIA:\n{rub[:1500]}\n\n"
            f"GRADER'S EXPLANATION:\n{expl[:3000]}\n\nEND OF THE ANSWER:\n{answer[-2500:]}\n\n"
            f"LOST POINTS TO SPLIT: {lost:g}")


def classify_one(path: Path, prompt: str, lost: float) -> str:
    if path.exists():
        return "cached"
    for attempt in range(3):
        try:
            r = chat(MODEL, [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                     max_tokens=6000, temperature=0, reasoning_effort="low", timeout=300)
            d = strict_json(r["content"])
            split = {k: max(0.0, float(d["split"].get(k, 0) or 0)) for k in CATS}
            tot = sum(split.values())
            split = {k: v * lost / tot for k, v in split.items()} if tot > 0 else {**{k: 0.0 for k in CATS},
                                                                                     "other": lost}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"split": split, "reason": d.get("reason", ""), "lost": lost,
                                        "raw_sum": tot, "model": MODEL}, ensure_ascii=False, indent=1),
                            encoding="utf-8")
            return "ok"
        except Exception as e:  # noqa: BLE001  (gateway errors, unparsable JSON: retry, then report)
            err = f"{type(e).__name__}: {e}"[:200]
    return "failed " + err


def label_path(sub: str, m: str, x: str, s: int, q: str) -> Path:
    return OUT / sub / m / f"{x}__{q}__k{s}.json"


def run_jobs(jobs, workers):
    done = collections.Counter()
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(classify_one, *j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            done[r.split()[0]] += 1
            if r.startswith("failed"):
                print("  " + r, flush=True)
    print(dict(done), flush=True)


def cmd_classify(a):
    jobs, keys = [], {}
    for m, c, x, s, q, aw, mx, expl, rec in benchmark_cases():
        lost = mx - aw
        if lost <= 1e-9 or W.empty(rec):
            continue
        keys.setdefault((c, x), key_items(c, x))
        jobs.append((label_path("labels", m, x, s, q),
                     label_prompt(keys[(c, x)].get(q, {}), lost, mx, expl, rec.get("content") or ""), lost))
    print(f"{len(jobs)} answers with lost points to label", flush=True)
    run_jobs(jobs, a.workers)


def cmd_types(a):
    def one(c, x, q, item):
        p = OUT / "types" / f"{x}__{q}.json"
        if p.exists():
            return "cached"
        for _ in range(3):
            try:
                r = chat(MODEL, [{"role": "system", "content": TYPE_SYSTEM},
                                 {"role": "user", "content": f"QUESTION:\n{item.get('question', '')[:3000]}\n\n"
                                  f"REFERENCE ANSWER:\n{str(item.get('solution') or item.get('final_answer'))[:3000]}"}],
                         max_tokens=4000, temperature=0, reasoning_effort="low", timeout=300)
                d = strict_json(r["content"])
                assert d["type"] in TYPES
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps({"type": d["type"], "figure": bool(d["figure"])}), encoding="utf-8")
                return "ok"
            except Exception:  # noqa: BLE001
                pass
        return f"failed {x} {q}"
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, c, x, q, it) for c, x, _ in W.EXAMS for q, it in key_items(c, x).items()]
        res = collections.Counter(f.result() for f in as_completed(futs))
    print(dict(res))


def aggregate(cases, sub: str):
    """{model: {cause: lost points}}, {model: total points}; plus per-question records for the type table"""
    lost = collections.defaultdict(lambda: collections.Counter())
    total = collections.Counter()
    missing = 0
    for m, c, x, s, q, aw, mx, expl, rec in cases:
        total[m] += mx
        if mx - aw <= 1e-9:
            continue
        if W.empty(rec):
            lost[m]["no_answer"] += mx - aw
            continue
        p = label_path(sub, m, x, s, q)
        if not p.exists():
            missing += 1
            lost[m]["unlabelled"] += mx - aw
            continue
        for k, v in json.loads(p.read_text(encoding="utf-8"))["split"].items():
            lost[m][k] += v
    return lost, total, missing


# Phase C hand labels (harness-experiments.md section 5): figure, method+incomplete, other question, no answer, arithm.
HAND = {"DeepSeek-V4.1-Flash": [8.5, 1, 0, 0, 0], "GLM-5.3-Flash": [7, 0.5, 0, 5, 0], "Qwen3.6": [0, 4, 0, 16, 0],
        "Gemma-4": [11, 12, 25, 0, 0], "Mistral-Small-3.2": [16, 39.5, 0, 0, 6]}
PHASEC = {"DeepSeek-V4.1-Flash": "RCP-AIaaS_deepseek-ai_DeepSeek-V4.1-Flash", "GLM-5.3-Flash": W.MODELS["GLM-5.3-Flash"][0],
          "Qwen3.6": W.MODELS["Qwen3.6"][0], "Gemma-4": W.MODELS["Gemma-4"][0],
          "Mistral-Small-3.2": W.MODELS["Mistral-Small-3.2"][0]}


def phasec_cases():
    ws = "Mechanik_Mechanik_FS2022_EN__kimi__perq"
    old = subprocess.run(["git", "show", "HEAD:bench/reference_llm/Mechanik/Mechanik_FS2022_EN__kimi.json"],
                         capture_output=True, cwd=W.ROOT, check=True).stdout.decode("utf-8")
    keys = key_items("Mechanik", "Mechanik_FS2022_EN", json.loads(old))
    lay = json.loads((W.WS / ws / "bench_layout.json").read_text(encoding="utf-8"))
    ex = explanations(ws, None)
    by_dir = {v: k for k, v in PHASEC.items()}
    for (md, s, q), (aw, mx, expl) in ex.items():
        if md not in by_dir or q == "1_b":
            continue
        d = W.RES / md / f"Mechanik__Mechanik_FS2022_EN__pages__kimi{'__r-' + lay['run_tag'] if lay.get('run_tag') else ''}"
        f = d / f"{q}__k{s}.json"
        rec = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        yield by_dir[md], "Mechanik", "Mechanik_FS2022_EN", s, q, aw, mx, expl, rec, keys


def cmd_validate(a):
    cases = list(phasec_cases())
    missing_ans = sum(r[8] is None for r in cases)
    print(f"Phase C: {len(cases)} graded answers, {missing_ans} answer files not found")
    jobs = []
    for m, c, x, s, q, aw, mx, expl, rec, keys in cases:
        if mx - aw > 1e-9 and not W.empty(rec):
            jobs.append((label_path("validate", m, x, s, q),
                         label_prompt(keys.get(q, {}), mx - aw, mx, expl, rec.get("content") or ""), mx - aw))
    run_jobs(jobs, a.workers)
    lost, total, missing = aggregate([r[:9] for r in cases], "validate")
    rows = ["| Model | Figure | Method + incomplete | Other question | No answer | Arithmetic | Other | Total |",
            "|---|---|---|---|---|---|---|---|"]
    overlap = hand_total = 0.0
    for m, h in HAND.items():
        L = lost[m]
        auto = [L["figure"], L["method"] + L["incomplete"], L["other_question"], L["no_answer"], L["arithmetic"]]
        overlap += sum(min(u, v) for u, v in zip(auto, h))
        hand_total += sum(h)
        rows.append(f"| {m} | " + " | ".join(f"{u:.1f} ({v:g})" for u, v in zip(auto, h))
                    + f" | {L['other']:.1f} | {sum(L.values()):.1f} ({sum(h):g}) |")
    txt = ("Classifier (hand label in brackets), points lost on Mechanik FS2022 Phase C, 1 sample per model, without "
           f"1.b. Unlabelled answers: {missing}.\n\n" + "\n".join(rows)
           + f"\n\nShare of hand-labelled lost points that the classifier puts in the same cause: "
             f"{100 * overlap / hand_total:.0f}%\n")
    (OUT / "validate.md").write_text(txt, encoding="utf-8")
    print(txt)


def cmd_report(a):
    cases = list(benchmark_cases())
    lost, total, missing = aggregate(cases, "labels")
    ms = [m for m in W.MODELS if total[m]]
    cols = ORDER + (["unlabelled"] if missing else [])
    lines = ["# Where the points go (six-exam benchmark, b7, official keys)", "",
             f"Lost points by cause, as % of all exam points the model sat (all exams and samples pooled). "
             f"Unlabelled answers: {missing}.", "",
             "| Model | " + " | ".join(NAMES.get(k, k) for k in cols) + " | Lost | Score |",
             "|---" * (len(cols) + 3) + "|"]
    for m in ms:
        L = lost[m]
        lines.append(f"| {m} | " + " | ".join(f"{100 * L[k] / total[m]:.1f}" for k in cols)
                     + f" | {100 * sum(L.values()) / total[m]:.1f} | {100 - 100 * sum(L.values()) / total[m]:.1f} |")
    allL = collections.Counter()
    for m in ms:
        allL.update(lost[m])
    T = sum(allL.values())
    lines += ["", "Share of all lost points: " + ", ".join(f"{NAMES.get(k, k)} {100 * allL[k] / T:.0f}%" for k in cols)]

    # score by question type
    types = {}
    for c, x, _ in W.EXAMS:
        for q in key_items(c, x):
            p = OUT / "types" / f"{x}__{q}.json"
            if p.exists():
                types[(x, q)] = json.loads(p.read_text(encoding="utf-8"))
    if types:
        got = collections.defaultdict(collections.Counter)
        mx_ = collections.defaultdict(collections.Counter)
        nq = collections.Counter()
        for (x, q), t in types.items():
            nq[t["type"]] += 1
            nq["figure" if t["figure"] else "no figure"] += 1
        for m, c, x, s, q, aw, mx, *_ in cases:
            t = types.get((x, q))
            if not t:
                continue
            for k in (t["type"], "figure" if t["figure"] else "no figure"):
                got[m][k] += aw
                mx_[m][k] += mx
        ks = TYPES + ["figure", "no figure"]
        lines += ["", "## Score by question type (% of the points of that type)", "",
                  "| Model | " + " | ".join(f"{k} ({nq[k]} q)" for k in ks) + " |", "|---" * (len(ks) + 1) + "|"]
        for m in ms:
            lines.append(f"| {m} | " + " | ".join(f"{100 * got[m][k] / mx_[m][k]:.1f}" if mx_[m][k] else "-"
                                                  for k in ks) + " |")
    W.OUT.mkdir(parents=True, exist_ok=True)
    (W.OUT / "loss_breakdown.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    json.dump({"lost": {m: dict(lost[m]) for m in ms}, "total": dict(total)},
              open(OUT / "summary.json", "w", encoding="utf-8"), indent=1)
    fig_losses(lost, total, ms)
    if types:
        fig_figure_questions(got, mx_, ms)


COLORS = {"figure": W.BLUE, "method": W.ORANGE, "incomplete": "#f3a988", "arithmetic": "#e87ba4",
          "other_question": W.AQUA, "no_answer": W.YELLOW, "other": W.NEUTRAL}


def fig_losses(lost, total, ms):
    """figure 14: lost points by cause per model, % of all exam points (six exams, all samples)"""
    plt = W.plt
    fig, ax = plt.subplots(figsize=W.SLIDE)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.78, bottom=0.17)
    names = ms[::-1]
    for y, m in enumerate(names):
        left = 0.0
        for k in ORDER:
            v = 100 * lost[m][k] / total[m]
            if v > 0.05:
                ax.barh(y, v - 0.15, left=left, height=0.55, color=COLORS[k], linewidth=0)
                if v >= 3.5:
                    ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=10.5,
                            color="#ffffff" if k in ("figure", "method") else W.INK)
            left += v
        ax.text(left + 0.6, y, f"{left:.0f}", va="center", fontsize=12, color=W.INK2)
    ax.set_yticks(range(len(names)), [W.disp(n) for n in names])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 70)
    ax.set_xlabel("points lost, % of all exam points (six exams, every sample)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    allL = collections.Counter()
    for m in ms:
        allL.update(lost[m])
    T = sum(allL[k] for k in ORDER)
    shown = [k for k in ORDER if allL[k] / T >= 0.005]
    ax.legend([W.Patch(color=COLORS[k]) for k in shown], [f"{NAMES[k]} ({100 * allL[k] / T:.0f}%)" for k in shown],
              loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, handlelength=1, handleheight=1, fontsize=11)
    fig.text(0.012, 0.945, "Strong models lose points to cut-off answers and figures, weak ones to method; arithmetic is 4%",
             fontsize=17, weight="semibold", va="bottom")
    W.footnote(fig, "Every lost point of the six-exam benchmark (official keys, Qwen3.8 judge) split by cause: cut-off "
                    "answers by script, the rest by a Qwen3.8 classifier reading the judge's explanation (87% agreement "
                    "with hand labels; it under-counts figure misreads). Apertus cannot see images at all.")
    W.save(fig, "14_points_lost_by_cause")


def fig_figure_questions(got, mx_, ms):
    """figure 15: score on questions that need a figure against the others, per model"""
    plt = W.plt
    fig, ax = plt.subplots(figsize=W.SLIDE)
    fig.subplots_adjust(left=0.17, right=0.95, top=0.80, bottom=0.17)
    names = ms[::-1]
    for y, m in enumerate(names):
        a = 100 * got[m]["figure"] / mx_[m]["figure"]
        b = 100 * got[m]["no figure"] / mx_[m]["no figure"]
        ax.plot([a, b], [y, y], color=W.NEUTRAL, linewidth=3, zorder=1, solid_capstyle="round")
        ax.scatter(a, y, s=90, color=W.ORANGE, zorder=3, edgecolors=W.SURFACE, linewidths=1.5)
        ax.scatter(b, y, s=90, color=W.BLUE, zorder=3, edgecolors=W.SURFACE, linewidths=1.5)
        ax.text(max(a, b) + 1.5, y, f"−{b - a:.0f}" if b >= a else f"+{a - b:.0f}", va="center", fontsize=12,
                color=W.INK2)
    ax.set_yticks(range(len(names)), [W.disp(n) for n in names])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(20, 103)
    ax.set_xlabel("% of the points of these questions (six exams, every sample)")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[W.Line2D([], [], marker="o", color=W.ORANGE, linestyle="", markersize=9,
                                label="questions that need a figure, plot, structure or table"),
                       W.Line2D([], [], marker="o", color=W.BLUE, linestyle="", markersize=9, label="all other questions")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=11)
    fig.text(0.012, 0.93, "Every model scores lower when the question needs the figure", fontsize=18,
             weight="semibold", va="bottom")
    W.footnote(fig, "Question types tagged once per question by Qwen3.8 from the question and the official answer "
                    "(53 of 113 questions need a figure). Apertus is text-only: the figure questions are blind for it.")
    W.save(fig, "15_figure_questions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["classify", "types", "validate", "report"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"classify": cmd_classify, "types": cmd_types, "validate": cmd_validate, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
