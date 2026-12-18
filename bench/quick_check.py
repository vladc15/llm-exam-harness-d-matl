"""Rough, heuristic final-answer check of solver results against official numeric answers (Mechanik FS2022 baseline items).

NOT a grade: it looks only at the end of each answer and ignores working and partial credit. It exists to sanity-check the
judge later and to give a first accuracy figure. Expected values come from bench/reference (official, script-verified).
"""
import collections
import glob
import json
import re
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
NUM = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:\\times|\\cdot|×|x)\s*10\^\{?\s*(-?\d+)\s*\}?|(-?\d+(?:\.\d+)?(?:[eE]-?\d+)?)")


def numbers(text: str) -> list[float]:
    text = text.replace("−", "-").replace("\\,", "").replace("\\!", "").replace(",", "")
    out = []
    for sci_m, sci_e, plain in NUM.findall(text):
        out.append(float(sci_m) * 10 ** int(sci_e) if sci_m else float(plain))
    return out


def has(text, target, rel=0.03):
    return any(abs(v - target) <= rel * abs(target) for v in numbers(text))


def tail(text, n=700):
    return text[-n:]


def last_mention(text, names):
    low = re.sub(r"[\s‐-―  ?\-]+", " ", text.lower())  # "von-Mises", non-breaking hyphens
    pos = {n: low.rfind(n) for n in names}
    best = max(pos, key=pos.get)
    return best if pos[best] >= 0 else None


CHECKS = {
    "1_d": lambda t: has(tail(t), -1.714e-4),
    "2_c": lambda t: has(tail(t), 545.3),
    "1_e": lambda t: last_mention(tail(t, 500), ["von mises", "tresca"]) == "von mises",
    "2_b": lambda t: has(tail(t, 900), 0.175, 0.03) and bool(re.search(r"\b(no\b|not agree|disagree|independent)", t.lower())),
    "1_f": lambda t: has(tail(t, 900), 9, 0) and has(tail(t, 900), -90, 0),
}
NOTES = {"1_e": "last-mentioned criterion in the final 500 chars is von Mises",
         "2_b": "tan(delta) ~ 0.175 near the end and the answer disagrees / says frequency-independent",
         "1_f": "'9' and '-90' both appear near the end (does not check the middle expression)",
         "1_d": "-1.714e-4 within 3% near the end (sign matters)", "2_c": "545 s within 3% near the end"}


def main() -> int:
    table = collections.defaultdict(dict)
    for f in sorted(glob.glob(str(RESULTS / "*" / "Mechanik__FS2022" / "*.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        item = Path(f).name.split("__")[0]
        model = Path(f).parts[-3]
        table[model].setdefault(item, []).append(CHECKS[item](d["content"]))
    items = list(CHECKS)
    print("heuristic pass counts (samples passing / total) per item")
    print(f"{'model':<45}" + "".join(f"{i:>7}" for i in items))
    for model, per in table.items():
        print(f"{model:<45}" + "".join(f"{str(sum(per[i])) + '/' + str(len(per[i])):>7}" for i in items))
    print()
    for i in items:
        print(f"{i}: {NOTES[i]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
