"""Stage 1: one strong vision model reads a whole exam (page images + text layer) and writes the reference solution and
marking scheme for every question. We trust its output.

Two steps, so that no single response is huge (one giant response for a whole exam stalled for 30+ minutes):
  a) index:    one call lists the questions (id, points, short question text);
  b) per item: one call per question writes solution, final answer and marking criteria, always with the whole exam attached.
Each response is cached under bench/reference_llm/<course>/_cache_<exam>/, so a re-run only redoes what is missing.

    python bench/make_reference.py --pdf "data/Mechanik/exams/Mechanik FS2022 EN.pdf" --course Mechanik \
        --exam Mechanik_FS2022_EN --model RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash

Writes bench/reference_llm/<course>/<exam>.json.

--solutions-pdf: where an official solution exists, its pages are attached to every per-question call and the model must
base the reference on it (it still writes the worked solution and the marking criteria, and puts drawn answers such as
chemical structures into words for the text-only judge). Only the per-question calls see the solution; the index, and
so the pages the tested models get, still come from --pdf, which must then be the exam without its solution pages.
Added 2026-11-02 after Kimi misread the structure in Chemie II 2023 FS Aufgabe 1 and got 1.a-1.g wrong.
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import BENCH_DIR, chat, render_pages, strict_json

ROLE = ("You are an expert ETH Zurich examiner in materials science. You receive one complete exam as page images, each "
        "preceded by its embedded text layer (the text layer loses symbols and figures; trust the images). "
        "Return ONE JSON object only, with no prose and no code fence.")

INDEX = """List every question of this exam that is answered separately, in exam order, as JSON:
{"exam_title": str, "stated_total_points": number or null, "formula_pages": [int],
 "items": [{"id": str, "points": number, "points_inferred": bool, "question": str, "pages": [int]}]}
- pages: every 1-based page number needed to answer this question on its own: the page(s) with the question text, the pages with the part's shared setup and given data, and every page with a figure, graph or table the question uses.
- formula_pages: pages that are a formula sheet or reference tables useful for the whole exam ([] if none).
- id: the lowest-level sub-question that carries its own answer, e.g. "1.a", "1.b", "2.c"; use "3" if a part has no sub-questions.
- points: as printed. If no points are printed anywhere, use 1 per item and set points_inferred to true.
- question: one or two sentences identifying the question, close to the exam's wording and in the exam's language.
- stated_total_points: the total printed on the exam, or null."""

ITEM = """Write the official reference for question {id} ({points:g} points) of this exam, as JSON:
{{"solution": str, "final_answer": str, "rubric": [{{"criterion": str, "points": number}}]}}
- solution: complete worked solution: method, key steps, intermediate and final numbers with units. Read numbers, figures and graphs carefully from the images.
- final_answer: concise final result(s).
- rubric: partial-credit criteria whose points sum exactly to {points:g}.
- If the question asks for a sketch or diagram, describe in words what a correct one must show and mark that content.
Write mathematics in LaTeX."""

OFFICIAL = """
The OFFICIAL SOLUTION of this exam is attached after the exam pages. Base the reference for question {id} on it: the
final answer must be the official one, even where you would have answered differently. Add the explanation and the
marking criteria yourself. Where the official answer is a drawing (a structure, a mechanism, a sketch), state it in
words that a reader without the drawing can check: compound names (IUPAC), SMILES, stereodescriptors, and the key
arrows or steps. If the official solution has nothing for this question, say so in the solution and solve it yourself."""


RETRY_FAILED = False
TIMEOUT = 300  # seconds per call; successes took <=2 min on Mechanik, but a busy gateway or many pages need more


def ask(model, pages, instruction, cache: Path, max_tokens: int, tries: int = 3, extra: list | None = None) -> dict:
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["parsed"]
    failed_marker = cache.with_suffix(".failed.json")
    if failed_marker.exists() and not RETRY_FAILED:
        error = json.loads(failed_marker.read_text(encoding="utf-8"))["error"]
        raise RuntimeError(f"{cache.stem}: failed in an earlier run ({error}); pass --retry-failed to try again")
    last = None
    for attempt in range(tries):
        try:
            res = chat(model, [{"role": "system", "content": ROLE},
                               {"role": "user", "content": [{"type": "text", "text": "The complete exam:"}, *pages,
                                                            *(extra or []), {"type": "text", "text": instruction}]}],
                       max_tokens=max_tokens, temperature=0, timeout=TIMEOUT)  # hangs get retried
            if res["finish_reason"] != "stop":
                raise ValueError(f"finish_reason={res['finish_reason']}")
            parsed = strict_json(res["content"])
            cache.write_text(json.dumps({**res, "instruction": instruction, "parsed": parsed}, indent=2, ensure_ascii=False),
                             encoding="utf-8")
            return parsed
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(5 * (attempt + 1))
    failed_marker.write_text(json.dumps({"error": last, "tries": tries}), encoding="utf-8")
    raise RuntimeError(f"{cache.stem}: failed after {tries} tries: {last}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--course", required=True)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retry-failed", action="store_true", help="retry questions that failed in an earlier run")
    ap.add_argument("--timeout", type=int, default=300, help="seconds per call before it is retried")
    ap.add_argument("--solutions-pdf", type=Path, help="official solution pages; the reference must follow them")
    args = ap.parse_args()
    global RETRY_FAILED, TIMEOUT
    RETRY_FAILED, TIMEOUT = args.retry_failed, args.timeout

    out_dir = BENCH_DIR / "reference_llm" / args.course
    cache = out_dir / f"_cache_{args.exam}"
    cache.mkdir(parents=True, exist_ok=True)
    pages = render_pages(args.pdf, args.dpi)
    official = ([{"type": "text", "text": "The OFFICIAL SOLUTION of this exam:"}, *render_pages(args.solutions_pdf, args.dpi)]
                if args.solutions_pdf else None)
    t0 = time.time()

    index = ask(args.model, pages, INDEX, cache / "index.json", max_tokens=16000)
    print(f"{args.course}/{args.exam}: index has {len(index['items'])} questions ({time.time() - t0:.0f}s)", flush=True)

    def one(it):
        name = "item_" + re.sub(r"[^0-9A-Za-z]+", "_", it["id"]) + ".json"
        try:
            instruction = ITEM.format(id=it["id"], points=float(it["points"] or 1))  # placeholder when the exam prints no points
            if official:
                instruction += OFFICIAL.format(id=it["id"])
            return it["id"], ask(args.model, pages, instruction, cache / name, max_tokens=16000, extra=official)
        except Exception as e:
            return it["id"], e

    items, unreferenced, warnings = [], [], []
    with ThreadPoolExecutor(args.workers) as ex:
        for (item_id, res), it in zip(ex.map(one, index["items"]), index["items"]):
            if isinstance(res, Exception):  # the reference model could not answer it: leave it out of scoring
                unreferenced.append({"id": item_id, "points": it["points"], "reason": str(res)})
                continue
            items.append({**it, **res})
            s = sum(c["points"] for c in res["rubric"])
            if abs(s - float(it["points"] or 0)) > 1e-6:  # points may be null when the exam prints none
                warnings.append(f"{item_id}: rubric sums to {s:g}, item has {it['points']}")
    total = sum(float(it["points"] or 0) for it in index["items"])
    if index.get("stated_total_points") not in (None, total):
        warnings.append(f"items sum to {total:g}, exam states {index['stated_total_points']}")
    data = {"exam_title": index["exam_title"], "stated_total_points": index.get("stated_total_points"),
            "formula_pages": index.get("formula_pages", []), "items": items,
            "course": args.course, "exam": args.exam, "source_pdf": str(args.pdf), "reference_model": args.model,
            "unreferenced": unreferenced, "warnings": warnings,
            "official_solutions_pdf": str(args.solutions_pdf) if args.solutions_pdf else None,
            **({"points_note": index["points_note"]} if index.get("points_note") else {})}
    (out_dir / f"{args.exam}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    lost = sum(float(u["points"] or 0) for u in unreferenced)
    print(f"{args.course}/{args.exam}: {len(items)} of {len(index['items'])} questions referenced, {total - lost:g} of "
          f"{total:g} points, {time.time() - t0:.0f}s" + "".join(f"\n  WARNING {w}" for w in warnings)
          + "".join(f"\n  UNREFERENCED {u['id']} ({float(u['points'] or 0):g} pt): {u['reason'][:120]}" for u in unreferenced))
    return 0


if __name__ == "__main__":
    sys.exit(main())
