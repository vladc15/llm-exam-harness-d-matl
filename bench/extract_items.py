"""Exam PDF -> one JSON file per gradable item (bench/items/<course>/<exam>/<id>.json).

The output is a draft: proofread it by hand (points, symbols, matrices) before using it.

    python bench/extract_items.py --pdf "data/Mechanik/exams/Mechanik FS2022 EN.pdf" \
        --course Mechanik --exam FS2022 --model CSCS-Inference/google/gemma-4-31B-it
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import BENCH_DIR, chat, render_pages, strict_json

ANSWER_TYPES = ["numeric", "symbolic", "derivation", "sketch", "text", "multiple_choice"]

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["stated_total_points", "items"],
    "properties": {
        "stated_total_points": {"type": "number"},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "part", "points", "context", "question", "dependencies",
                             "needs_figure", "answer_type"],
                "properties": {
                    "id": {"type": "string"},
                    "part": {"type": "string"},
                    "points": {"type": "number"},
                    "context": {"type": "string"},
                    "question": {"type": "string"},
                    "dependencies": {"type": "array", "items": {"type": "string"}},
                    "needs_figure": {"type": "boolean"},
                    "answer_type": {"type": "string", "enum": ANSWER_TYPES},
                },
            },
        },
    },
}

PROMPT = """You transcribe one university exam into gradable items. You get each page as an image plus its embedded text layer (the text layer loses symbols, matrices and fractions; trust the image for those).

Return JSON only. One item per lowest-level sub-question that carries its own points (e.g. "1.a", "1.b", "2.c"; if a part has no sub-questions, use "1").
- id: "<part number>.<letter>" in exam order, e.g. "1.a".
- part: the part number as a string.
- points: the points printed for that sub-question.
- context: text shared by all sub-questions of the part (given data, setup, equations, the matrix) copied verbatim, so that this item can be answered alone together with `question`. Empty string if none. Do not include other sub-questions' text or any answers.
- question: this sub-question's text verbatim, without the points marker.
- dependencies: ids of earlier items whose results this item needs (e.g. 'using the result of part a'). Otherwise [].
- needs_figure: true if the question cannot be answered without looking at a figure/drawing that is not reproduced in the text, or if the answer must be a drawing or sketch.
- answer_type: one of {types}.
- stated_total_points: the exam's stated total.
Write mathematics as LaTeX ($...$) and matrices as \\begin{{pmatrix}}. Keep the exam's language. Do not solve anything. Ignore name/ID boxes and any handwritten or pre-filled answers."""


def validate(data: dict) -> list[str]:
    errors = []
    ids = [i["id"] for i in data["items"]]
    if len(set(ids)) != len(ids):
        errors.append("duplicate item ids")
    known = set()
    for it in data["items"]:
        for d in it["dependencies"]:
            if d not in known:
                errors.append(f"{it['id']}: dependency {d!r} is not an earlier item")
        known.add(it["id"])
        if it["points"] <= 0:
            errors.append(f"{it['id']}: non-positive points")
        if not it["question"].strip():
            errors.append(f"{it['id']}: empty question")
    total = sum(i["points"] for i in data["items"])
    if abs(total - data["stated_total_points"]) > 1e-6:
        errors.append(f"item points sum to {total}, exam states {data['stated_total_points']}")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--course", required=True)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--no-schema", action="store_true",
                    help="no response_format; the JSON schema goes into the prompt (for models that 500 on strict schemas)")
    ap.add_argument("--out", type=Path, default=BENCH_DIR / "items")
    args = ap.parse_args()

    system = PROMPT.format(types=", ".join(ANSWER_TYPES))
    if args.no_schema:
        system += ("\n\nReply with a single JSON object (no prose, no code fence) matching this JSON schema:\n"
                   + json.dumps(SCHEMA))
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": [{"type": "text", "text": "The exam:"}, *render_pages(args.pdf, args.dpi),
                                     {"type": "text", "text": "Return the JSON now."}]},
    ]
    res = chat(args.model, messages, temperature=0,
               response_format=None if args.no_schema else
               {"type": "json_schema", "json_schema": {"name": "exam_items", "strict": True, "schema": SCHEMA}})
    out_dir = args.out / args.course / args.exam
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "_raw_response.json").write_text(json.dumps({**res, "source_pdf": str(args.pdf)}, indent=2,
                                                          ensure_ascii=False), encoding="utf-8")
    if res["finish_reason"] != "stop":
        print(f"model stopped with {res['finish_reason']}; nothing written", file=sys.stderr)
        return 1
    data = strict_json(res["content"])
    errors = validate(data)

    for old in out_dir.glob("item_*.json"):
        old.unlink()
    for it in data["items"]:
        extra = {"course": args.course, "exam": args.exam, "source_pdf": args.pdf.name,
                 "extracted_by": res["reported_model"], "proofread": False}
        name = "item_" + re.sub(r"[^0-9A-Za-z]+", "_", it["id"]).strip("_") + ".json"
        (out_dir / name).write_text(json.dumps({**it, **extra}, indent=2, ensure_ascii=False),
                                    encoding="utf-8")
    print(f"wrote {len(data['items'])} items to {out_dir} (total {sum(i['points'] for i in data['items'])})")
    for e in errors:
        print("WARNING:", e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
