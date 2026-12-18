"""Stage 3a: build a command_line_scoring workspace for one exam from the LLM reference (stage 1) and the tested models'
pages-mode answers (stage 2).

    python bench/build_workspace.py --course Mechanik --exam FS2022 [--ref-tag kimi] [--name NAME] [--per-question]
        [--judge RCP-AIaaS/openai/gpt-oss-120b] [--judge-effort medium] [--models DIR ...]

--ref-tag uses the reference reference_llm/<course>/<exam>__<tag>.json and the answers solved from it
(results/<model>/<course>__<exam>__pages__<tag>/). An existing workspace is never touched: it holds finished grades, so
building into it again is refused; pick a new --name instead.

--harness <name> takes the answers of that solve.py harness (results/<model>/<course>__<exam>__pages__<tag>__h-<name>/)
and builds into <course>_<exam>__<tag>__h-<name>[__perq], with the same reference, rubric and judge notes as the baseline.

Two grading layouts (grade either with bench/judge_workspace.py):
- whole-set (default): one toolkit workspace; the judge grades all questions of one answer set in one request.
- --per-question: one toolkit workspace per question under questions/<id>/, each with a one-question rubric and one
  answer PDF per answer set holding only that question's answer. The judge cannot credit work written under another
  question, and a stalled request loses one question instead of a whole set. Follow-through between questions is not
  visible to the judge in this layout. Default workspace name gets the suffix __perq.

Writes bench/workspaces/pages/<name, default <course>_<exam>[__<tag>][__perq]>/ (gitignored):
- rubric_manifest.json: one item per question (id, points), score step 0.5 where the points allow it;
- Rubrics/rubric.pdf: per question a heading line "<id> - Question <id> - <points> points:", the question, the reference
  final answer, the worked solution and the marking criteria;
- RawExams/ExamNNN.pdf: one per (model, sample), all questions in order, anonymous and shuffled; mapping.json says who is who;
- .env for the judge (text transport: all PDFs here are machine-generated text, so the judge needs no vision);
- bench_layout.json: which layout this is (read by judge_workspace.py).
In per-question mode the top level keeps rubric_manifest.json, mapping.json and bench_layout.json (for report.py) and
each questions/<id>/ is a complete toolkit workspace of its own.
The user decided to trust the LLM reference, so the workspace is written as approved_for_scoring=true.
"""
import argparse
import html
import json
import random
import re
import shutil
import sys
from pathlib import Path

import pymupdf
from dotenv import dotenv_values

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH))
from llm import check_roles
TEMPLATE = REPO / "command_line_scoring" / "examples" / "minimal_exam" / "Prompts" / "prompt.template.txt"
CSS = "body{font-family:sans-serif;font-size:10pt} h2{font-size:12pt;margin-top:14pt} p{margin:3pt 0}"
NOTES_COMMON = ("The rubric is an LLM-generated reference solution with marking criteria; treat it as the answer key. Student "
                "answers are typed model outputs (markdown with LaTeX), not scans; ignore formatting. Sketches were not "
                "possible, so a correct verbal description of the required sketch earns the sketch criteria. Accept "
                "equivalent methods and notation; numerical answers are correct when they agree with the reference within "
                "rounding (about 2 percent). ")
EXAM_NOTES = (NOTES_COMMON + "Use follow-through credit: do not penalise the same earlier mistake twice. "
              "Grade each question only on the text under its own 'Answer to question <id>' heading: content written "
              "under another question's heading earns no credit here, even if it would be correct. "
              "A question marked as having no answer scores 0.")
QUESTION_NOTES = (NOTES_COMMON + "The student file holds the answer to this one question only; grade only what it "
                  "contains. If the answer correctly uses a value carried over from an earlier part that differs from the "
                  "reference, give the method credit (follow-through). An answer marked as having no answer scores 0.")
NO_ANSWER = "[NO ANSWER: the model's output for this question was empty or truncated]"


def para(text: str) -> str:
    text = re.sub(r"\n\s*\n(\s*\n)+", "\n\n", text)  # long runs of blank lines would otherwise fill whole pages
    return "".join(f"<p>{html.escape(line) if line.strip() else '&nbsp;'}</p>" for line in text.split("\n"))


def write_pdf(path: Path, body_html: str) -> None:
    story = pymupdf.Story(html=f"<body>{body_html}</body>", user_css=CSS)
    writer = pymupdf.DocumentWriter(str(path))
    page = pymupdf.paper_rect("a4")
    more = True
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(page + (50, 50, -50, -50))
        story.draw(dev)
        writer.end_page()
    writer.close()


def file_id(item_id: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", item_id)


def manifest_item(it: dict) -> dict:
    pts = float(it["points"])
    mode = {"score_mode": "step", "score_step": 0.5} if (pts * 2).is_integer() else {"score_mode": "continuous"}
    return {"rubric_item": it["id"], "rubric_name": f"Question {it['id']}", "max_points": pts, "part_id": it["id"],
            "problem_id": it["id"].split(".")[0], **mode, "notes": "", "dependencies": []}


def rubric_block(it: dict) -> str:
    pts = float(it["points"])
    heading = f"{it['id']} - Question {it['id']} - {pts:g} point" + ("s" if pts != 1 else "") + ":"
    return (f"<p><b>{html.escape(heading)}</b></p>" + para("Question: " + it["question"])
            + para("Reference final answer: " + it["final_answer"]) + para("Reference solution: " + it["solution"])
            + para("Marking criteria:\n" + "\n".join(f"- {c['points']:g} pt: {c['criterion']}" for c in it["rubric"])))


def answer_block(item_id: str, text: str | None) -> str:
    return f"<h2>Answer to question {html.escape(item_id)}</h2>" + para((text or NO_ANSWER).strip())


def write_toolkit_ws(ws: Path, items: list, title: str, exam_id: str, sets: list, notes: str, env_lines: list) -> float:
    """One complete toolkit workspace: manifest, rubric PDF, one answer PDF per answer set, config, prompt template, .env.
    `sets` is [(ExamNNN, {item_id: answer text or None})] in mapping order."""
    for sub in ("Rubrics", "RawExams", "Prompts"):
        (ws / sub).mkdir(parents=True)
    manifest_items = [manifest_item(it) for it in items]
    total = sum(m["max_points"] for m in manifest_items)
    (ws / "rubric_manifest.json").write_text(json.dumps(
        {"exam_id": exam_id, "expected_total_max_points": total, "items": manifest_items}, indent=2), encoding="utf-8")
    write_pdf(ws / "Rubrics" / "rubric.pdf", f"<h2>Reference solution and marking scheme: {html.escape(title)}</h2>"
              + "".join(rubric_block(it) for it in items))
    for name, ans in sets:
        write_pdf(ws / "RawExams" / f"{name}.pdf",
                  "<h2>Answers</h2>" + "".join(answer_block(it["id"], ans.get(it["id"])) for it in items))
    (ws / "exam_config.json").write_text(json.dumps({
        "schema_version": 1, "exam_id": exam_id, "exam_title": title, "approved_for_scoring": True,
        "paths": {"manifest": "rubric_manifest.json", "rubric": "Rubrics/rubric.pdf",
                  "prompt_template": "Prompts/prompt.template.txt", "prompt": "Prompts/prompt.txt",
                  "exams": "RawExams", "evals": "evals"},
        "filename_pattern": "^(?:(?:exam|student)_?)?(?P<id>[0-9]+)$", "identity_mode": "numeric",
        "max_combined_pdf_bytes": 50000000, "rubric_validation": {"mode": "headings", "approved_sha256": ""},
        "notes": notes}, indent=2), encoding="utf-8")
    shutil.copy(TEMPLATE, ws / "Prompts" / "prompt.template.txt")
    (ws / ".env").write_text("\n".join(env_lines + [""]), encoding="utf-8")
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--judge", default="RCP-AIaaS/openai/gpt-oss-120b")
    ap.add_argument("--judge-effort", default="medium",
                    help="reasoning effort sent to the judge; '' sends none (for models that reject the parameter)")
    ap.add_argument("--models", nargs="*", help="result directory names to include (default: all with answers)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, help="keep only samples 1..N (default: every sample on disk)")
    ap.add_argument("--from-sample", type=int, default=1,
                    help="keep only samples from this one on, e.g. 4 with --samples 5 to grade only new samples")
    ap.add_argument("--ref-tag", help="use reference_llm/<course>/<exam>__<tag>.json and the answers solved from it")
    ap.add_argument("--per-question", action="store_true", help="one toolkit workspace per question (see docstring)")
    ap.add_argument("--run-tag", help="write/read samples in a separate results dir <...>__r-<tag>, so a fresh set of samples is never mixed with older ones (Gemma-4 changed behaviour between runs, docs/harness-experiments.md 3.4)")
    ap.add_argument("--harness", help="judge the answers solved with solve.py --harness <name> (results dirs ending "
                                      "__h-<name>; the default workspace name gets the same suffix)")
    ap.add_argument("--name", help="workspace directory name (default <course>_<exam>[__<tag>][__h-<harness>][__perq])")
    ap.add_argument("--items", nargs="+", help="grade only these question ids (e.g. 3.a 3.b), for runs that solved a "
                    "subset with solve.py --items; give the workspace a --name that says so")
    args = ap.parse_args()

    tag = f"__{args.ref_tag}" if args.ref_tag else ""
    h = f"__h-{args.harness}" if args.harness else ""
    run = f"__r-{args.run_tag}" if args.run_tag else ""
    ref = json.loads((BENCH / "reference_llm" / args.course / f"{args.exam}{tag}.json").read_text(encoding="utf-8"))
    if args.items:
        unknown = set(args.items) - {it["id"] for it in ref["items"]}
        if unknown:
            raise SystemExit(f"--items not in the reference: {sorted(unknown)}")
        ref["items"] = [it for it in ref["items"] if it["id"] in set(args.items)]
    dirs =[d for d in sorted((BENCH / "results").glob(f"*/{args.course}__{args.exam}__pages{tag}{run}{h}"))
            if not args.models or d.parent.name in args.models]
    if not dirs:
        raise SystemExit(f"no answers in results/*/{args.course}__{args.exam}__pages{tag}{run}{h}; run solve.py first")
    check_roles(ref["reference_model"], args.judge, [d.parent.name for d in dirs])
    layout = "per_question" if args.per_question else "whole_set"
    ws = BENCH / "workspaces" / "pages" / (args.name or f"{args.course}_{args.exam}{tag}{run}{h}{'__perq' if args.per_question else ''}")
    if ws.exists():
        raise SystemExit(f"{ws.relative_to(REPO)} already exists and may hold finished grades; refusing to touch it. "
                         "Use --name for a new workspace.")

    # answers: one set per (model, sample), anonymous and shuffled
    answers = {}
    for d in dirs:
        model = d.parent.name
        for f in d.glob("*.json"):
            r = json.loads(f.read_text(encoding="utf-8"))
            if (args.samples and r["sample"] > args.samples) or r["sample"] < args.from_sample:
                continue
            ok =r["finish_reason"] == "stop" and r["content"].strip()
            answers.setdefault((model, r["sample"]), {})[r["item_id"]] = r["content"] if ok else None
        unsolved = sorted({it["id"] for it in ref["items"]} - {r for (m, _), a in answers.items() if m == model for r in a})
        if unsolved:  # never asked, as opposed to asked and failed: these would be graded as NO ANSWER
            raise SystemExit(f"{model} has no answer files for {unsolved}; run solve.py for them first")
    keys = sorted(answers)
    random.Random(args.seed).shuffle(keys)
    sets = [(f"Exam{n:03d}", answers[key]) for n, key in enumerate(keys, 1)]
    mapping = {name: {"model_dir": key[0], "sample": key[1],
                      "no_answer_items": [it["id"] for it in ref["items"] if answers[key].get(it["id"]) is None]}
               for (name, _), key in zip(sets, keys)}

    env = dotenv_values(BENCH / ".env")
    env_lines = ["SCORING_PROVIDER=openai", f"OPENAI_BASE_URL={env['OPENAI_BASE_URL']}",
                 f"OPENAI_API_KEY={env['OPENAI_API_KEY']}", f"OPENAI_MODEL={args.judge}",
                 f"OPENAI_REASONING_EFFORT={args.judge_effort}", "OPENAI_MAX_OUTPUT_TOKENS=30000",
                 "OPENAI_TIMEOUT_SECONDS=1800", "SCORING_PDF_TRANSPORT=text"]
    exam_id = re.sub(r"[^0-9A-Za-z]+", "_", f"{args.course}_{args.exam}").upper()
    title = f"{args.course} {args.exam} raw vision-model benchmark"
    if args.per_question:
        ws.mkdir(parents=True)
        for it in ref["items"]:
            write_toolkit_ws(ws / "questions" / file_id(it["id"]), [it], f"{title}, question {it['id']}",
                             f"{exam_id}_Q{file_id(it['id']).upper()}", sets, QUESTION_NOTES, env_lines)
        (ws / "rubric_manifest.json").write_text(json.dumps(
            {"exam_id": exam_id, "expected_total_max_points": sum(float(it["points"]) for it in ref["items"]),
             "items": [manifest_item(it) for it in ref["items"]]}, indent=2), encoding="utf-8")
    else:
        write_toolkit_ws(ws, ref["items"], title, exam_id, sets, EXAM_NOTES, env_lines)
    (ws / "mapping.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    (ws / "bench_layout.json").write_text(json.dumps({
        "layout": layout, "questions": [it["id"] for it in ref["items"]], "judge": args.judge,
        "judge_effort": args.judge_effort, "reference_model": ref["reference_model"], "ref_tag": args.ref_tag,
        "harness": args.harness, "run_tag": args.run_tag}, indent=2),
        encoding="utf-8")
    n_missing = sum(len(v["no_answer_items"]) for v in mapping.values())
    print(f"workspace {ws.relative_to(REPO)} ({layout}): {len(ref['items'])} questions, "
          f"{sum(float(it['points']) for it in ref['items']):g} points, {len(sets)} answer sets, "
          f"{n_missing} empty/truncated answers marked as NO ANSWER")
    return 0


if __name__ == "__main__":
    sys.exit(main())
