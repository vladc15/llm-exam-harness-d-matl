"""Which gateway models actually read page images? Sends page 1 of Mechanik FS2022 as a PNG with no text layer and asks
for the stress tensor; only a model that reads the image can return 90 0 0 / 0 -90 10 / 0 10 -90.

    python -I bench/probe_vision.py out.json                 # every chat model on the gateway
    python -I bench/probe_vision.py out.json MODEL [MODEL ...]  # only these, one at a time

Verdicts: reads (correct tensor), wrong (accepted the request but answered wrongly or "NO IMAGE": the image was ignored or
not understood), empty, error (e.g. 400 "not a multimodal model"). 429s are waited out. One printed matrix is an easy
test: passing it does not mean the model reads figures or graphs reliably.
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import REPO_DIR, chat, client, render_pages

SKIP = re.compile(r"Embedding|Reranker|whisper|^vvmoskvoretskii/", re.I)  # not chat models / personal endpoints
TARGET = [90, 0, 0, 0, -90, 10, 0, 10, -90]
PROMPT = ("Read the stress tensor sigma_ij printed in this exam page image. Reply with just its 9 numbers row by row, "
          "space separated. If you cannot see an image, reply exactly NO IMAGE.")
PDF = REPO_DIR / "data" / "Mechanik" / "exams" / "Mechanik FS2022 EN.pdf"


def probe(model: str, image: list) -> dict:
    for attempt in range(4):
        try:
            r = chat(model, [{"role": "user", "content": [{"type": "text", "text": PROMPT}, *image]}],
                     max_tokens=12000, temperature=0, timeout=300)
            break
        except Exception as e:
            if "429" in str(e) and attempt < 3:  # 15 requests/minute per key on RCP models
                time.sleep(65)
                continue
            return {"model": model, "verdict": "error", "detail": f"{type(e).__name__}: {str(e)[:200]}"}
    text = r["content"].strip()
    nums = [int(float(x)) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace("−", "-"))]
    ok = any(nums[i:i + 9] == TARGET for i in range(len(nums) - 8))
    return {"model": model, "verdict": "reads" if ok else ("wrong" if text else "empty"), "finish": r["finish_reason"],
            "in_tok": r["usage"]["input_tokens"], "out_tok": r["usage"]["output_tokens"], "s": r["elapsed_seconds"],
            "answer": text[-200:]}


def main() -> int:
    models = sys.argv[2:] or sorted({m.id for m in client().models.list().data if not SKIP.search(m.id)})
    image = [p for p in render_pages(PDF, 100, {1}) if p["type"] == "image_url"]
    with ThreadPoolExecutor(1 if sys.argv[2:] else 8) as ex:
        rows = list(ex.map(lambda m: probe(m, image), models))
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
