"""Transcribe course material (e.g. a handwritten cheat sheet) to Markdown with a vision model, for H-cheatsheet.

    python bench/transcribe_materials.py "data/Mechanik/materials/Mechanik Spick Palma Joos.pdf" \
        [--model RCP-AIaaS/Qwen/Qwen3.5-397B-A17B] [--dpi 200] [--pages 1 2] [--out bench/materials/...md]
    # another OpenAI-compatible endpoint (a local Ollama/vLLM server, another provider):
    python bench/transcribe_materials.py <pdf> --base-url http://localhost:11434/v1 --api-key-env OLLAMA_API_KEY \
        --model qwen2.5vl:7b --allow-external

Each page is rendered at --dpi and sent as an image, one call per page, with a prompt to transcribe faithfully: formulas
in LaTeX, sketches as [Figure: ...] descriptions, nothing added or corrected, [illegible] where unreadable. The PDF's
own text layer is not sent by default: on handwritten iPad notes it comes from the note app's handwriting recognition
and can mislead (--text-layer adds it as a hint). Pages are cached in <out>.pages/ (resumable). The Markdown starts with
a provenance header (source, model, endpoint, dpi, date), and solve.py takes it with --harness cheatsheet --cheatsheet.
Spot-check the transcription against the PDF before using it: errors here reach every solver.

Endpoint: by default the CSCS/RCP gateway from bench/.env. Any other --base-url needs --allow-external: course
material is not an exam solution or rubric, so the project rule (no solutions or rubrics to closed APIs) does not
forbid it, but it is the students' work and leaves the gateway, so it should be a deliberate choice. The key is read
from the environment variable --api-key-env (or bench/.env).
"""
import argparse
import base64
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import pymupdf
from dotenv import dotenv_values
from openai import OpenAI

BENCH = Path(__file__).resolve().parent
PROMPT = ("This is page {page} of {pages} of a student's course summary for '{course}'. Transcribe it into Markdown, "
          "completely and faithfully:\n"
          "- keep the structure: headings, lists, tables, boxed parts as their own sections, in reading order;\n"
          "- write every formula in LaTeX ($...$ inline, $$...$$ for display), with all indices, signs and units;\n"
          "- for a sketch or figure write [Figure: what it shows, with its labels, values and directions];\n"
          "- do not add, correct, complete or explain anything; keep the student's language and abbreviations;\n"
          "- write [illegible] for anything you cannot read.\n"
          "Output only the transcription.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--model", default="RCP-AIaaS/Qwen/Qwen3.5-397B-A17B",
                    help="a model that reads images (bench/README.md lists which gateway models do)")
    ap.add_argument("--base-url", help="OpenAI-compatible endpoint (default: OPENAI_BASE_URL from bench/.env)")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="environment variable (or bench/.env entry) with the key")
    ap.add_argument("--allow-external", action="store_true", help="needed for any endpoint other than the gateway")
    ap.add_argument("--dpi", type=int, default=200, help="handwriting needs more than the 100 dpi used for exam pages")
    ap.add_argument("--pages", nargs="*", type=int, help="only these pages (1-based)")
    ap.add_argument("--text-layer", action="store_true", help="also send the PDF's text layer as a hint")
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--out", type=Path, help="default: bench/materials/<course>/<pdf name>.md")
    args = ap.parse_args()

    env = dotenv_values(BENCH / ".env")
    gateway = env.get("OPENAI_BASE_URL", "")
    base_url = args.base_url or gateway
    if urlparse(base_url).netloc != urlparse(gateway).netloc and not args.allow_external:
        raise SystemExit(f"{base_url} is not the CSCS/RCP gateway; pass --allow-external to send this material there "
                         "(see the docstring)")
    key = os.environ.get(args.api_key_env) or env.get(args.api_key_env) or "none"  # local servers often need no key
    client = OpenAI(base_url=base_url, api_key=key, timeout=600, max_retries=1)

    course = args.pdf.parent.parent.name if args.pdf.parent.name == "materials" else args.pdf.parent.name
    out = args.out or BENCH / "materials" / course / f"{args.pdf.stem}.md"
    cache = out.with_suffix(".pages")
    cache.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(args.pdf) as doc:
        n = doc.page_count
        wanted = args.pages or list(range(1, n + 1))
        for i in wanted:
            f = cache / f"page-{i:03d}.json"
            if f.exists():
                continue
            page = doc[i - 1]
            png = base64.b64encode(page.get_pixmap(dpi=args.dpi).tobytes("png")).decode()
            content = [{"type": "text", "text": PROMPT.format(page=i, pages=n, course=course)}]
            if args.text_layer and page.get_text().strip():
                content.append({"type": "text", "text": "The PDF's own text layer for this page (may be wrong, trust "
                                                        "the image):\n" + page.get_text().strip()})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}})
            for attempt in range(3):
                try:
                    t0 = time.time()
                    r = client.chat.completions.create(model=args.model, max_tokens=args.max_tokens, temperature=0,
                                                       messages=[{"role": "user", "content": content}])
                    break
                except Exception as e:
                    err = f"{type(e).__name__}: {str(e)[:200]}"
                    time.sleep(30 * (attempt + 1))
            else:
                raise SystemExit(f"page {i} failed: {err}")
            ch = r.choices[0]
            rec = {"page": i, "text": ch.message.content or "", "finish_reason": ch.finish_reason,
                   "usage": {"input_tokens": r.usage.prompt_tokens, "output_tokens": r.usage.completion_tokens},
                   "seconds": round(time.time() - t0, 1), "system_fingerprint": r.system_fingerprint}
            f.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            flag = "" if ch.finish_reason == "stop" else f"  !! finish={ch.finish_reason}"
            print(f"page {i}/{n}: {rec['usage']['output_tokens']} tokens, {rec['seconds']} s{flag}", flush=True)

    pages = [json.loads((cache / f"page-{i:03d}.json").read_text(encoding="utf-8")) for i in wanted]
    header = (f"<!-- transcribed from {args.pdf.name} ({len(wanted)} of {n} pages) by {args.model} at "
              f"{urlparse(base_url).netloc}, {args.dpi} dpi, {datetime.now(timezone.utc):%Y-%m-%d}. "
              "Machine transcription: spot-check against the PDF. -->\n\n")
    out.write_text(header + "\n\n".join(f"## Page {p['page']}\n\n{p['text'].strip()}" for p in pages) + "\n",
                   encoding="utf-8")
    print(f"wrote {out} ({sum(p['usage']['output_tokens'] for p in pages)} output tokens)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
