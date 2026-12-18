"""Rebuild the missing PDFs (Rubrics/rubric.pdf, RawExams/ExamNNN.pdf) of per-question workspaces, so they can be
graded again (e.g. by a second judge). Workspaces copied from another machine without their PDFs (Radu's b7 zip,
2026-12-09) keep mapping.json, bench_layout.json and the grades; everything else is rebuilt from the same sources
build_workspace.py used: the answer key reference_llm/<course>/<exam>__<ref tag>.json and the answer files in
results/<model>/<course>__<exam>__pages__<ref tag>[__r-<run>][__h-<harness>]/.

    python -I bench/restore_workspace_pdfs.py bench/workspaces/pages/<name> ... [--dry-run]

Check: for every answer set, the questions without a usable answer must be exactly mapping.json's no_answer_items
(what the first judge saw as NO ANSWER). A workspace with any mismatch is reported and left untouched. Existing PDFs are
never overwritten.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_workspace import BENCH, answer_block, file_id, rubric_block, write_pdf  # noqa: E402


def course_exam(ws_name: str, ref_tag: str) -> tuple[str, str]:
    course = max((d.name for d in (BENCH / "reference_llm").iterdir() if d.is_dir() and ws_name.startswith(d.name + "_")),
                 key=len)
    rest = ws_name[len(course) + 1:]
    return course, rest.split(f"__{ref_tag}")[0]


def restore(ws: Path, dry: bool) -> str:
    lay = json.loads((ws / "bench_layout.json").read_text(encoding="utf-8"))
    if lay.get("layout") != "per_question":
        return f"skip {ws.name}: not per-question"
    mp = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))
    tag = lay.get("ref_tag") or ""
    course, exam = course_exam(ws.name, tag)
    ref = json.loads((BENCH / "reference_llm" / course / f"{exam}{'__' + tag if tag else ''}.json").read_text(encoding="utf-8"))
    items = {it["id"]: it for it in ref["items"]}
    suffix = (f"__{tag}" if tag else "") + (f"__r-{lay['run_tag']}" if lay.get("run_tag") else "") \
        + (f"__h-{lay['harness']}" if lay.get("harness") else "")
    sets, problems = {}, []
    for name, e in mp.items():
        d = BENCH / "results" / e["model_dir"] / f"{course}__{exam}__pages{suffix}"
        ans = {}
        for q in lay["questions"]:
            f = d / f"{file_id(q)}__k{e['sample']}.json"
            if not f.exists():  # never written (e.g. lost to a timeout): build_workspace graded it as NO ANSWER
                ans[q] = None
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            ans[q] = r["content"] if r.get("finish_reason") == "stop" and (r.get("content") or "").strip() else None
        none = {q for q in lay["questions"] if q in ans and ans[q] is None}
        if none != set(e["no_answer_items"]):
            problems.append(f"{name} ({e['model_dir']} k{e['sample']}): unanswered now {sorted(none)}, "
                            f"at grading {sorted(e['no_answer_items'])}")
        sets[name] = ans
    if problems:
        return f"MISMATCH {ws.name}: {len(problems)} problems, untouched\n    " + "\n    ".join(problems[:8])
    n = 0
    for q in lay["questions"]:
        tws = ws / "questions" / file_id(q)
        title = f"{course} {exam} raw vision-model benchmark, question {q}"
        rub = tws / "Rubrics" / "rubric.pdf"
        if not rub.exists():
            n += 1
            if not dry:
                rub.parent.mkdir(parents=True, exist_ok=True)
                write_pdf(rub, f"<h2>Reference solution and marking scheme: {title}</h2>" + rubric_block(items[q]))
        for name, ans in sets.items():
            p = tws / "RawExams" / f"{name}.pdf"
            if not p.exists():
                n += 1
                if not dry:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    write_pdf(p, "<h2>Answers</h2>" + answer_block(q, ans.get(q)))
    return f"{'would write' if dry else 'wrote'} {n} PDFs in {ws.name}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("workspaces", nargs="+", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    bad = 0
    for ws in a.workspaces:
        msg = restore(ws, a.dry_run)
        bad += msg.startswith("MISMATCH")
        print(msg, flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
