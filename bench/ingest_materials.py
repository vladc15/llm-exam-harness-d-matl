"""H-rag, step 1: build a page index of one course's materials (data/<course>/materials/**/*.pdf).

One entry per PDF page:
- text: the page's text layer if it has at least --min-chars characters; otherwise (scans, handwriting, lecture posters)
  a Markdown transcription of the page image by a vision model (default Qwen3.8-27B on SwissAI-Research, which reads
  images and is outside the shared 15/min budget);
- an embedding of that text (default Qwen3-Embedding-8B on RCP, batched, paced to stay inside the shared budget).

The text is only used to *find* pages. The solver gets retrieved pages as images plus text (bench/retrieve.py), because
the text layer misses drawings such as chemical structures.

    python -I bench/ingest_materials.py --course "Chemie II"
    python -I bench/ingest_materials.py --course "Chemie II" --no-transcribe   # text-layer pages only, no vision calls

Writes bench/materials_index/<course>/ (gitignored: course material is as private as data/):
- pages.jsonl      one line per page: file (relative to the repo), sha256 of the file, page (1-based), source
                   ("text_layer" | "transcript"), chars, text
- embeddings.npy   float32, one L2-normalised row per line of pages.jsonl
- manifest.json    models, settings, counts, time
- transcripts/     one cached transcription per scanned page (<sha12>_p<page>.json); reruns skip finished pages
Embeddings of unchanged pages are reused on a rerun (matched by a hash of the text).
"""
import argparse
import base64
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import BENCH_DIR, DATA_DIR, REPO_DIR, chat, client

INDEX_DIR = BENCH_DIR / "materials_index"
EMBED_MODEL = "RCP-AIaaS/Qwen/Qwen3-Embedding-8B"
TRANSCRIBE_MODEL = "SwissAI-Research/Qwen/Qwen3.8-27B"
EMBED_CHARS = 8000  # text sent to the embedder per page; summaries rarely have more on one page

TRANSCRIBE_PROMPT = (
    "This is one page of a student's course notes or lecture material (ETH Zurich, materials science; often German). "
    "Transcribe it faithfully to Markdown, in its original language. Write formulas in LaTeX. For chemical structures, "
    "reaction schemes, plots and sketches write [Figure: ...] with what they show: compound names, reagents, arrows, "
    "labels and values. Keep the reading order of columns and boxes. Do not add, explain or correct anything; write "
    "[illegible] where you cannot read the page. Reply with the transcription only.")


def page_image_url(page: pymupdf.Page, dpi: int, max_side: int) -> str:
    """PNG data URL of the page at `dpi`, scaled down so that its longer side is at most `max_side` pixels (posters)."""
    zoom = min(dpi / 72, max_side / max(page.rect.width, page.rect.height))
    png = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transcribe(model: str, pdf: Path, page_no: int, cache: Path, dpi: int, max_side: int) -> str:
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["text"]
    with pymupdf.open(pdf) as doc:
        url = page_image_url(doc[page_no - 1], dpi, max_side)
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                             {"type": "text", "text": TRANSCRIBE_PROMPT}]}]
    for attempt in range(3):
        try:
            r = chat(model, messages, max_tokens=12000, temperature=0, reasoning_effort="low", timeout=600)
            if r["finish_reason"] == "stop" and r["content"].strip():
                break
            err = f"finish={r['finish_reason']}, {len(r['content'])} chars"
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:200]}"
        time.sleep(20 * (attempt + 1))
    else:
        raise RuntimeError(f"{pdf.name} p{page_no}: transcription failed ({err})")
    cache.write_text(json.dumps({"file": str(pdf.relative_to(REPO_DIR)), "page": page_no, "model": model,
                                 "dpi": dpi, "max_side": max_side, "text": r["content"].strip(), "usage": r["usage"],
                                 "elapsed_seconds": r["elapsed_seconds"], "timestamp": r["timestamp"]},
                                indent=1, ensure_ascii=False), encoding="utf-8")
    return r["content"].strip()


def embed(model: str, texts: list[str], batch: int = 16, pause: float = 5.0) -> np.ndarray:
    """Embeddings for `texts`, L2-normalised. Batched; `pause` seconds between requests keeps us under 15/min."""
    out = []
    for i in range(0, len(texts), batch):
        chunk = [t[:EMBED_CHARS] or " " for t in texts[i:i + batch]]
        for attempt in range(4):
            try:
                r = client().embeddings.create(model=model, input=chunk)
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"  embed retry ({type(e).__name__}: {str(e)[:120]})", flush=True)
                time.sleep(65 if "429" in str(e) else 20)
        out += [d.embedding for d in sorted(r.data, key=lambda d: d.index)]
        print(f"  embedded {min(i + batch, len(texts))}/{len(texts)}", flush=True)
        if i + batch < len(texts):
            time.sleep(pause)
    m = np.asarray(out, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True)
    ap.add_argument("--min-chars", type=int, default=150, help="pages with less text layer than this are transcribed")
    ap.add_argument("--transcribe-model", default=TRANSCRIBE_MODEL)
    ap.add_argument("--embed-model", default=EMBED_MODEL)
    ap.add_argument("--no-transcribe", action="store_true", help="skip pages without a usable text layer")
    ap.add_argument("--workers", type=int, default=6, help="parallel transcription calls")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--max-side", type=int, default=2400, help="longest side in pixels of a page sent for transcription")
    args = ap.parse_args()

    src = DATA_DIR / args.course / "materials"
    # os.walk skips folders that vanish mid-walk (temporary folders such as "~BROMIUM" did); rglob raised instead
    pdfs = sorted(Path(d) / f for d, _, files in os.walk(src) for f in files
                  if f.lower().endswith(".pdf") and not f.startswith("~"))
    if not pdfs:
        raise SystemExit(f"no PDFs under {src}")
    out = INDEX_DIR / args.course
    (out / "transcripts").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1. every page: text layer, or mark for transcription
    rows, todo = [], []
    for pdf in pdfs:
        digest = sha256(pdf)
        try:
            doc = pymupdf.open(pdf)
        except Exception as e:
            print(f"skip {pdf.name}: {e}")
            continue
        with doc:
            for i, page in enumerate(doc, 1):
                text = page.get_text().strip()
                row = {"file": str(pdf.relative_to(REPO_DIR)), "sha256": digest, "page": i}
                if len(text) >= args.min_chars:
                    rows.append({**row, "source": "text_layer", "text": text})
                elif not args.no_transcribe:
                    rows.append({**row, "source": "transcript", "text": None})
                    todo.append((len(rows) - 1, pdf, i, out / "transcripts" / f"{digest[:12]}_p{i}.json"))
    print(f"{args.course}: {len(pdfs)} PDFs, {len(rows)} pages, {len(todo)} to transcribe "
          f"({sum(c.exists() for *_, c in todo)} cached)", flush=True)

    # 2. transcribe the scanned pages (cached per page)
    failed = []

    def work(job):
        idx, pdf, page_no, cache = job
        try:
            return idx, transcribe(args.transcribe_model, pdf, page_no, cache, args.dpi, args.max_side)
        except Exception as e:
            return idx, e

    with ThreadPoolExecutor(args.workers) as ex:
        for n, (idx, res) in enumerate(ex.map(work, todo), 1):
            if isinstance(res, Exception):
                failed.append(str(res))
                print(f"  FAILED {res}", flush=True)
            else:
                rows[idx]["text"] = res
            if n % 10 == 0 or n == len(todo):
                print(f"  transcribed {n}/{len(todo)}", flush=True)
    rows = [r for r in rows if r["text"]]
    for r in rows:
        r["chars"] = len(r["text"])

    # 3. embed, reusing vectors of pages whose text did not change
    old = {}
    if (out / "pages.jsonl").exists() and (out / "embeddings.npy").exists():
        old_rows = [json.loads(l) for l in (out / "pages.jsonl").read_text(encoding="utf-8").splitlines()]
        old_m = np.load(out / "embeddings.npy")
        manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("embed_model") == args.embed_model and len(old_rows) == len(old_m):
            old = {text_hash(r["text"]): v for r, v in zip(old_rows, old_m)}
    need = [i for i, r in enumerate(rows) if text_hash(r["text"]) not in old]
    print(f"embedding {len(need)} pages ({len(rows) - len(need)} reused)", flush=True)
    new = embed(args.embed_model, [rows[i]["text"] for i in need]) if need else np.zeros((0, 1), np.float32)
    fresh = dict(zip(need, new))
    matrix = np.stack([fresh[i] if i in fresh else old[text_hash(r["text"])] for i, r in enumerate(rows)])

    with open(out / "pages.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    np.save(out / "embeddings.npy", matrix.astype(np.float32))
    (out / "manifest.json").write_text(json.dumps({
        "course": args.course, "pdfs": len(pdfs), "pages": len(rows),
        "text_layer_pages": sum(r["source"] == "text_layer" for r in rows),
        "transcribed_pages": sum(r["source"] == "transcript" for r in rows), "failed_transcriptions": failed,
        "embed_model": args.embed_model, "transcribe_model": args.transcribe_model, "min_chars": args.min_chars,
        "dpi": args.dpi, "max_side": args.max_side, "embed_chars": EMBED_CHARS,
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seconds": round(time.time() - t0)},
        indent=2), encoding="utf-8")
    print(f"done: {len(rows)} pages indexed in {out.relative_to(REPO_DIR)} ({len(failed)} failed) "
          f"in {time.time() - t0:.0f}s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
