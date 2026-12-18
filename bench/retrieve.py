"""H-rag, step 2: find the course-material pages that help with one exam question, without leaking the exam.

Retrieval: the query (question text plus the text layer of its exam pages) is embedded with the instruction format of
Qwen3-Embedding and compared by cosine similarity with every page of the course index (bench/ingest_materials.py).
The top pages are kept, at most --per-file from any one file so that one long summary does not fill every slot.
The gateway lists rerankers (Qwen3-Reranker-8B, bge-reranker-v2-m3), but no rerank route is reachable (checked
2026-11-01: /rerank, /v1/rerank, /v2/rerank and /score all 404), so there is no reranking step.

Leakage guard, against the text of the target exam PDF (word 6-grams after lower-casing):
- a whole FILE is dropped if it contains at least FILE_OVERLAP of the exam's 6-grams, or is byte-identical to it.
  This catches copies of the exam, such as Chemie II's "exams-solutions/... (Solution).pdf", which are the exams
  themselves with the solutions inside, including solution pages that are only drawings and have no text to match;
- a single PAGE is dropped if at least PAGE_OVERLAP of its own 6-grams occur in the exam (and it has at least 10),
  for example a summary page that copies an exam question with its answer;
- --exclude-exams additionally drops every file under materials/exams-solutions/ and every file whose name looks like
  an exam, so that old exams of other years are not used either (a stricter variant).

    python -I bench/retrieve.py --course "Chemie II" --exam-pdf <exam.pdf> --query "Wie reagiert ein Alkohol mit HCl?"
    python -I bench/retrieve.py --course "Chemie II" --exam-pdf <exam.pdf> --leakage-test

The leakage test uses every page of the exam as a query, once without and once with the guard, and lists what the guard
removed and the largest overlap that is left. With the guard, no retrieved page may come from a dropped file.
"""
import argparse
import base64
import hashlib
import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import REPO_DIR, client
from ingest_materials import INDEX_DIR

QUERY_INSTRUCT = "Given a university exam question, retrieve pages of course material that help to answer it"
FILE_OVERLAP = 0.25
PAGE_OVERLAP = 0.30
EXAM_NAME = re.compile(r"exam|prüfung|pruefung|klausur|(\b|_)(fs|hs) ?20\d\d", re.I)


def shingles(text: str, n: int = 6) -> set:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


@lru_cache(maxsize=None)
def load_index(course: str):
    d = INDEX_DIR / course
    rows = [json.loads(l) for l in (d / "pages.jsonl").read_text(encoding="utf-8").splitlines()]
    matrix = np.load(d / "embeddings.npy")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert len(rows) == len(matrix), "pages.jsonl and embeddings.npy disagree; rebuild the index"
    return rows, matrix, manifest


@lru_cache(maxsize=None)
def exam_guard(course: str, exam_pdf: str, exclude_exams: bool = False) -> tuple[frozenset, frozenset, dict]:
    """(files to drop, row indices to drop, report) for the target exam."""
    rows, _, _ = load_index(course)
    pdf = Path(exam_pdf)
    with pymupdf.open(pdf) as doc:
        exam = shingles("\n".join(p.get_text() for p in doc))
    exam_sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    by_file = {}
    for i, r in enumerate(rows):
        by_file.setdefault(r["file"], []).append(i)
    drop_files, drop_rows, report = set(), set(), {"files": {}, "pages": []}
    for f, idx in by_file.items():
        file_sh = set().union(*(shingles(rows[i]["text"]) for i in idx))
        share = len(exam & file_sh) / max(len(exam), 1)
        reason = None
        if rows[idx[0]]["sha256"] == exam_sha:
            reason = "identical to the exam"
        elif share >= FILE_OVERLAP:
            reason = f"contains {share:.0%} of the exam's 6-grams"
        elif exclude_exams and ("exams-solutions" in f or EXAM_NAME.search(Path(f).name)):
            reason = "an exam or exam solution (--exclude-exams)"
        if reason:
            drop_files.add(f)
            report["files"][f] = reason
            continue
        for i in idx:
            sh = shingles(rows[i]["text"])
            if len(sh) >= 10 and len(sh & exam) / len(sh) >= PAGE_OVERLAP:
                drop_rows.add(i)
                report["pages"].append(f"{f} p{rows[i]['page']}: {len(sh & exam) / len(sh):.0%} of its 6-grams in the exam")
    return frozenset(drop_files), frozenset(drop_rows), report


@lru_cache(maxsize=4096)  # one request per distinct query; the leakage test asks each query twice
def embed_query(model: str, text: str) -> np.ndarray:
    for attempt in range(5):  # shares the 15/min budget with the solver, so 429s happen; wait them out
        try:
            r = client().embeddings.create(model=model, input=[f"Instruct: {QUERY_INSTRUCT}\nQuery: {text[:8000]}"])
            break
        except Exception as e:
            if attempt == 4:
                raise
            time.sleep(65 if "429" in str(e) else 15)
    v = np.asarray(r.data[0].embedding, dtype=np.float32)
    return v / np.linalg.norm(v)


def retrieve(course: str, query: str, exam_pdf: Path | None, k: int = 4, per_file: int = 2,
             exclude_exams: bool = False, guard: bool = True) -> list[dict]:
    """The k best pages for `query`, as dicts: file, page, source, score, text. No page that the guard drops."""
    rows, matrix, manifest = load_index(course)
    drop_files, drop_rows = frozenset(), frozenset()
    if guard:
        if exam_pdf is None:
            raise ValueError("retrieve() needs the exam PDF for the leakage guard (or guard=False)")
        drop_files, drop_rows, _ = exam_guard(course, str(exam_pdf), exclude_exams)
    scores = matrix @ embed_query(manifest["embed_model"], query)
    hits, per = [], {}
    for i in np.argsort(-scores):
        r = rows[i]
        if r["file"] in drop_files or i in drop_rows or per.get(r["file"], 0) >= per_file:
            continue
        per[r["file"]] = per.get(r["file"], 0) + 1
        hits.append({"file": r["file"], "page": r["page"], "source": r["source"], "score": round(float(scores[i]), 4),
                     "text": r["text"]})
        if len(hits) == k:
            break
    return hits


def material_parts(hit: dict, dpi: int = 100, max_side: int = 1600) -> list[dict]:
    """Message parts for one retrieved page: a header, its text (text layer or transcription) and its image."""
    with pymupdf.open(REPO_DIR / hit["file"]) as doc:
        page = doc[hit["page"] - 1]
        zoom = min(dpi / 72, max_side / max(page.rect.width, page.rect.height))
        png = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
    kind = "transcription" if hit["source"] == "transcript" else "embedded text layer"
    return [{"type": "text", "text": f"[Course material: {Path(hit['file']).name}, page {hit['page']} ({kind})]\n{hit['text']}"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]


def leakage_test(course: str, exam_pdf: Path, exclude_exams: bool, k: int) -> int:
    drop_files, drop_rows, report = exam_guard(course, str(exam_pdf), exclude_exams)
    print(f"guard for {exam_pdf.name}: drops {len(drop_files)} files and {len(drop_rows)} single pages")
    for f, why in report["files"].items():
        print(f"  file  {f}: {why}")
    for p in report["pages"]:
        print(f"  page  {p}")
    with pymupdf.open(exam_pdf) as doc:
        queries = [(i, p.get_text().strip()) for i, p in enumerate(doc, 1) if len(p.get_text().strip()) > 100]
    exam = shingles("\n".join(q for _, q in queries))
    bad, caught, worst = 0, 0, 0.0
    for page_no, q in queries:
        raw = retrieve(course, q, exam_pdf, k=k, guard=False)
        caught += sum(h["file"] in drop_files for h in raw)
        for h in retrieve(course, q, exam_pdf, k=k, exclude_exams=exclude_exams):
            sh = shingles(h["text"])
            ov = len(sh & exam) / max(len(sh), 1)
            worst = max(worst, ov)
            if h["file"] in drop_files:
                bad += 1
                print(f"  LEAK exam p{page_no} -> {h['file']} p{h['page']}")
    print(f"{len(queries)} exam pages used as queries: without the guard {caught} of {len(queries) * k} top-{k} hits "
          f"came from dropped files; with the guard {bad} (must be 0). Largest 6-gram overlap of a page still "
          f"retrieved: {worst:.0%}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True)
    ap.add_argument("--exam-pdf", required=True, type=Path, help="the exam being tested (for the leakage guard)")
    ap.add_argument("--query")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--exclude-exams", action="store_true", help="also drop old exams of other years")
    ap.add_argument("--leakage-test", action="store_true")
    args = ap.parse_args()
    if args.leakage_test:
        return leakage_test(args.course, args.exam_pdf, args.exclude_exams, args.k)
    for h in retrieve(args.course, args.query, args.exam_pdf, k=args.k, exclude_exams=args.exclude_exams):
        print(f"{h['score']:.3f}  {h['file']} p{h['page']} ({h['source']})\n    {h['text'][:200]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
