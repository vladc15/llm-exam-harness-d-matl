"""H-figure perception stage (docs/harness-roadmap.md, item 4): find the figures on an exam page, render zoomed crops,
and have a vision model write a structured description of them before any solver sees the question.

Why: figure misreads are the main loss of the strong models on Mechanik (FS2022 1.b plane ABC in Figure 2, 3.b/3.c the
vertical cable of design (ii) in Figure 8, 5.a/5.b which points lie on the spherical cap; HS2022 1.b the cube points).
At the default 100 dpi a small 3D sketch is a few hundred pixels wide.

- Figures: embedded images plus clusters of vector drawings (`page.cluster_drawings`), padded so nearby labels are
  inside, merged when they touch. Thin rules (answer lines, underlines) and images covering most of the page (a scan:
  the page image already is the figure) are left out.
- Descriptions are made once per (describer, exam PDF, page) and cached under results/_figure_descriptions/, so every
  model and sample gets the same text. The describer sees the page and the crops, not the questions: it describes,
  it does not solve.

Inspect what a page yields (crops are written as PNG, the description printed):

    python -I bench/perceive.py "data/Mechanik/exams/Mechanik FS2022 EN.pdf" 2 7 --out /tmp/fig [--describer MODEL]
"""
import argparse
import base64
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import BENCH_DIR, chat, slug

CROP_DPI = 200
MAX_CROP_PX = 1600   # longest side of a crop; larger figures are rendered at a lower dpi
PAD = 18             # points around a figure, so labels set beside the drawing are inside the crop
MIN_W, MIN_H = 50, 40  # points; smaller clusters are rules, arrows of the text or decoration
SCAN_SHARE = 0.6     # an image covering more of the page than this is a scanned page, not a figure
LABEL_MAX_W = 160    # points; a text line touching a figure and no wider than this is one of its labels
CACHE = BENCH_DIR / "results" / "_figure_descriptions"

DESCRIBE_SYSTEM = (
    "You are the figure-reading step of an exam pipeline. You get one exam page (its image and its embedded text "
    "layer) and zoomed crops of the figures on it. Someone who cannot see the page will answer questions about these "
    "figures from your text alone, so be exact and complete. Do not answer or solve any question and do not "
    "calculate results: only report what the figures show.")
DESCRIBE_USER = """Describe every figure on this page. For each figure give:
1. Its number or caption, and what kind of figure it is (3D sketch, technical drawing, plot, schematic, ...).
2. Coordinate axes: their labels and the direction each one points in the drawing.
3. Every labelled point, body, support, load, cable, line or vector: where it is relative to the others, and what it
   connects. If the figure is a cube, grid or other body with known dimensions, give coordinates (say which corner,
   edge midpoint or face centre each point is).
4. Every angle and length printed in the figure: its value and exactly which two lines or which segment it belongs to.
   Say which lines are vertical, horizontal or parallel to an axis. If a label sits near two possible features, say
   which one it belongs to and why.
5. For plots: the quantity and unit on each axis, linear or log scale, the tick values, the shape of each curve, and
   the values read at labelled or key points.
6. If the figure shows several variants (e.g. designs (i) and (ii)), describe each one separately and then list how
   they differ.
Mark anything you cannot read with certainty as (uncertain). Write plain text or Markdown, figure by figure."""
DESCRIBE_MAX_TOKENS = 6000
DESCRIBE_TIMEOUT = 600
# Reading, not reasoning: with thinking on, GLM-5.3 spent 10-12k tokens and 2.5 min per page and ran out of tokens on
# all three pages tried (FS2022 pp. 2, 7, 9; 2026-11-29), the figure-reading loop seen when solving. With low effort
# it wrote a correct description of page 9 in 700 tokens and 11 s.
def describe_settings(model: str) -> dict:
    m = model.lower()
    if "glm" in m:  # ignores enable_thinking (docs/harness-experiments.md 2.3), honours the effort
        return {"reasoning_effort": "low"}
    if "qwen" in m or "deepseek" in m:
        return {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    return {}  # Mistral and Gemma do not think by default; Mistral's engine rejects chat_template_kwargs with a 400


def _merge(rects: list) -> list:
    rects = [pymupdf.Rect(r) for r in rects]
    merged = True
    while merged:
        merged = False
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                if rects[i].intersects(rects[j]):
                    rects[i] |= rects.pop(j)
                    merged = True
                    break
            if merged:
                break
    return rects


def figure_rects(page) -> list:
    """Bounding boxes (PDF points) of the figures on a page, top to bottom."""
    area = page.rect.width * page.rect.height
    rects = []
    for img in page.get_images(full=True):
        for r in page.get_image_rects(img[0]):
            if r.width * r.height < SCAN_SHARE * area:
                rects.append(r)
    rects += list(page.cluster_drawings())
    rects = [r for r in rects if r.width >= MIN_W or r.height >= MIN_H]
    rects = [r for r in rects if min(r.width, r.height) >= 8]  # a long thin rule is not a figure
    rects = _merge([(r + (-PAD, -PAD, PAD, PAD)) & page.rect for r in rects])
    # labels typeset as text beside a vector drawing ("Thickness t", "Pressure P" in Mechanik FS2022 Figure 10) stick
    # out of its padding: take in every short text line that touches the figure, but not body text running past it
    lines = [pymupdf.Rect(ln["bbox"]) for b in page.get_text("dict")["blocks"] if b["type"] == 0 for ln in b["lines"]]
    for i in range(len(rects)):
        for ln in lines:
            if ln.width <= LABEL_MAX_W and rects[i].intersects(ln):
                rects[i] = rects[i] | (ln + (-4, -4, 4, 4))
    return sorted(_merge([r & page.rect for r in rects]), key=lambda r: (r.y0, r.x0))


def crop_parts(pdf: Path, page_no: int, dpi: int = CROP_DPI) -> list[dict]:
    """One label plus one image part per figure on page `page_no` (1-based)."""
    parts = []
    with pymupdf.open(pdf) as doc:
        page = doc[page_no - 1]
        for n, r in enumerate(figure_rects(page), 1):
            d = min(dpi, MAX_CROP_PX * 72 / max(r.width, r.height))
            png = page.get_pixmap(dpi=d, clip=r).tobytes("png")
            parts.append({"type": "text", "text": f"[Page {page_no}, figure region {n}, zoomed]"})
            parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}})
    return parts


def describe(describer: str, pdf: Path, page_no: int, page_parts: list[dict], call) -> dict:
    """The cached description of the figures on one page, made by `describer`. `call(model, messages, **kw)` is
    solve.call (retries, deadline). Returns the record; record["text"] is empty if the describer gave nothing usable."""
    path = CACHE / slug(describer) / f"{slug(pdf.stem)}__p{page_no}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    crops = crop_parts(pdf, page_no)
    content = [*page_parts, *crops, {"type": "text", "text": DESCRIBE_USER}]
    messages = [{"role": "system", "content": DESCRIBE_SYSTEM}, {"role": "user", "content": content}]
    res, err = call(describer, messages, temperature=0.2, max_tokens=DESCRIBE_MAX_TOKENS, timeout=DESCRIBE_TIMEOUT,
                    **describe_settings(describer))
    rec = {"describer": describer, "pdf": pdf.name, "page": page_no, "crops": len(crops) // 2,
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if res is None:
        rec.update(text="", error=err)
        return rec  # not cached: retried on the next run
    usable = res["finish_reason"] == "stop" and res["content"].strip()
    rec.update(text=res["content"].strip() if usable else "", finish_reason=res["finish_reason"],
               usage=res["usage"], elapsed_seconds=res["elapsed_seconds"], reported_model=res["reported_model"],
               settings=res["settings"])
    if usable:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return rec


def main() -> int:
    from llm import render_pages
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("pages", type=int, nargs="+")
    ap.add_argument("--out", type=Path, required=True, help="folder for the crop PNGs")
    ap.add_argument("--describer", help="also describe the figures with this model (cached like a solve run)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(args.pdf) as doc:
        for p in args.pages:
            page = doc[p - 1]
            for n, r in enumerate(figure_rects(page), 1):
                d = min(CROP_DPI, MAX_CROP_PX * 72 / max(r.width, r.height))
                out = args.out / f"p{p}_fig{n}.png"
                pix = page.get_pixmap(dpi=d, clip=r)
                pix.save(out)
                print(f"page {p} figure {n}: {tuple(round(x) for x in r)} pt -> {out.name} {pix.width}x{pix.height}px")
    if args.describer:
        def call(model, messages, **kw):
            try:
                return chat(model, messages, **kw), None
            except Exception as e:
                return None, f"{type(e).__name__}: {e}"
        for p in args.pages:
            rec = describe(args.describer, args.pdf, p, render_pages(args.pdf, 100, {p}), call)
            print(f"\n=== page {p} ({rec.get('usage')}, {rec.get('elapsed_seconds')} s) ===\n{rec['text'] or rec}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
