"""Survey of the materials-course exam PDFs (docs/materials-exams.md).

Per exam: pages, language guess, text per page, and every page with a solution-like marker, with context, so that
"solution" in a chemistry question ("salt solution") can be told apart from an answer page, and Moodle review
exports (graded attempts with "Richtig" marks and "Die richtige Antwort lautet") show up. Prints file names and short
context only; run it locally, never send the output to a closed API.

    python -I bench/survey_exams.py [--context]
"""
import re
import sys
from pathlib import Path

import pymupdf

DATA = Path(__file__).resolve().parent.parent / "data"
BASICS = {"Chemie I", "Chemie II", "Mechanik", "Physik I"}  # first-year courses, surveyed elsewhere
MARKER = re.compile(r"(?i)(solution|lösung|loesung|richtige antwort|correct answer|erreichte punkte|nicht richtig)")


def main():
    show = "--context" in sys.argv
    for course in sorted(p for p in DATA.iterdir() if p.is_dir() and p.name not in BASICS):
        pdfs = sorted((course / "exams").glob("*.pdf"))
        sols = sorted(p.name for p in (course / "materials").rglob("*") if p.is_file()
                      and re.search(r"(?i)solution|lösung|loesung", p.name))
        print(f"== {course.name}: {len(pdfs)} exam PDFs; solution files in materials: {sols or 'none'}")
        for f in pdfs:
            with pymupdf.open(f) as d:
                txt = [re.sub(r"\s+", " ", p.get_text()) for p in d]
            de = sum(t.count(" der ") + t.count(" die ") + t.count(" und ") for t in txt)
            en = sum(t.count(" the ") + t.count(" and ") for t in txt)
            hits = [(i + 1, m) for i, t in enumerate(txt) for m in MARKER.finditer(t)]
            kinds = {}
            for _, m in hits:
                kinds[m.group(0).lower()] = kinds.get(m.group(0).lower(), 0) + 1
            print(f"   {f.name}: {len(txt)} pages, {'de' if de > en else 'en'}, "
                  f"{sum(map(len, txt)) // max(len(txt), 1)} chars/page, markers {kinds or 'none'}")
            if show:
                for page, m in hits[:4]:
                    t = txt[page - 1]
                    print(f"      p{page}: …{t[max(0, m.start() - 60):m.end() + 60]}…")


if __name__ == "__main__":
    main()
