"""Deterministic checks and normalisation for extracted items (idempotent, safe to re-run).

    python bench/check_items.py --pdf "data/Mechanik/exams/Mechanik FS2022 EN.pdf" \
        --items bench/items/Mechanik/FS2022

- needs_figure is derived from the text (the model's own guess is kept as needs_figure_model).
  Set "needs_figure_locked": true in an item to keep a hand-set value.
- text_only = not needs_figure: the baseline subset. Items that ask for a sketch are included and answered in words.
- Prose that does not occur in the PDF text layer (transcription glitches), stray "S" tokens,
  dependencies without a textual cue, and cross-part references are listed as warnings.
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import pymupdf

FIGURE_RE = re.compile(r"\bFig(?:ure|\.)?s?\s*[A-Z]?\d+|\bshown\s+(?:in\s+the\s+)?(?:below|above)\b"
                       r"|\bfollowing\s+(?:figure|diagram|graph|plot)\b", re.I)
DEP_CUE_RE = re.compile(r"\b(?:previous|preceding|last)\s+(?:question|part|result|answer)|\b(?:part|question)\s+\(?[a-g]\)?"
                        r"|\b(?:answers?|results?)\s+(?:from|of|to)\b|\babove\b", re.I)
CROSS_PART_RE = re.compile(r"\b(?:from|of|in)\s+Part\s+\d", re.I)
LATEX_RE = re.compile(r"\$\$.*?\$\$|\$[^$]*\$", re.S)
STRAY_S_RE = re.compile(r"[0-9.,)]S(?![a-z_{])|(?<![A-Za-z\\])S(?![a-z_{])")
SEP = "\x00"


def _norm_tokens(text: str) -> list[str]:
    text = text.replace("’", "'").replace("‘", "'")
    return re.findall(r"[a-z]+", text.lower())


def check_dir(pdf: Path, items_dir: Path) -> list[str]:
    with pymupdf.open(pdf) as doc:
        raw = "".join(p.get_text() for p in doc)
    src = _norm_tokens(re.sub(r"-\s*\n\s*", "", raw))  # undo line-end hyphenation
    vocab = set(src)
    trigrams = {tuple(src[i:i + 3]) for i in range(len(src) - 2)}

    warnings = []
    for f in sorted(glob.glob(str(items_dir / "item_*.json"))):
        path = Path(f)
        d = json.loads(path.read_text(encoding="utf-8"))
        full = d["context"] + "\n" + d["question"]

        d.setdefault("needs_figure_model", d["needs_figure"])
        if not d.get("needs_figure_locked"):
            d["needs_figure"] = bool(FIGURE_RE.search(full))
        d["text_only"] = not d["needs_figure"]  # sketch items are answered in words (see solve.py SKETCH_NOTE)
        path.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")

        for field in ("context", "question"):
            for seg in LATEX_RE.sub(SEP, d[field]).split(SEP):  # prose between formulas only
                toks = _norm_tokens(seg)
                bad = [w for w in toks if w not in vocab and len(w) >= 3]
                bad += [" ".join(toks[i:i + 3]) for i in range(len(toks) - 2) if tuple(toks[i:i + 3]) not in trigrams]
                if bad:
                    warnings.append(f"{d['id']} {field}: differs from PDF text layer near: {bad[:3]}")
        if STRAY_S_RE.search(LATEX_RE.sub(" ", full)):
            warnings.append(f"{d['id']}: stray 'S' token in prose")
        if d["dependencies"] and not DEP_CUE_RE.search(d["question"]):
            warnings.append(f"{d['id']}: dependencies {d['dependencies']} but no textual cue in the question")
        if CROSS_PART_RE.search(full):
            warnings.append(f"{d['id']}: refers to another part; its setup may be missing from `context`")
    return warnings


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    args = ap.parse_args()
    warnings = check_dir(args.pdf, args.items)
    for w in warnings:
        print("WARNING:", w)
    items = [json.loads(Path(f).read_text(encoding="utf-8")) for f in sorted(glob.glob(str(args.items / "item_*.json")))]
    base = [i for i in items if i["text_only"]]
    print(f"{len(items)} items, {sum(i['points'] for i in items)} points; text-only baseline: "
          f"{len(base)} items ({sum(i['points'] for i in base)} points): {[i['id'] for i in base]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
