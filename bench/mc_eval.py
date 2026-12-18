"""No-judge track: multiple-choice / true-false items with keys from graded Moodle exports, scored by script.

Items live in bench/items/<course>/<exam>/mc_items.json (gitignored; built by hand from the Moodle review exports,
see the file's key_source / excluded fields). Each question is asked as text only, never with the page images (the
pages carry one student's marks and the correct answers). Same sampling as the benchmark: T=0.7, 3 samples.

    python -I bench/mc_eval.py --course "Biocompatible Materials" --exam HS2024 --models M1 M2 ... [--samples 3]
    python -I bench/mc_eval.py --course ... --exam ... --models ... --score-only

Answers are cached per (model, item, sample) under results/<model>/<course>__<exam>__mc/, so the command is resumable.
The model must end with one line 'ANSWER: ...' in the format the prompt states; an answer that cannot be parsed
scores 0 and is counted as unparsed; pct_on_parsed (score over the parsed answers only) shows how much of a model's
gap is format failure rather than wrong answers.
"""
import argparse
import json
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import BENCH_DIR, chat, slug  # noqa: E402

SYSTEM = ("You are sitting a university exam in materials science at ETH Zurich. Answer the question. Think it through, "
          "then end your reply with exactly one final line in the format the question asks for.")

FORMATS = {
    "kprim": "For each numbered statement decide true or false. Final line: ANSWER: {\"1\": true, \"2\": false, ...}",
    "tf": "For each numbered statement decide true or false. Final line: ANSWER: {\"1\": true, \"2\": false, ...}",
    "yesno": "For each numbered item decide whether it plays a role (true) or not (false). "
             "Final line: ANSWER: {\"1\": true, \"2\": false, ...}",
    "single": "Exactly one option is correct. Final line: ANSWER: <letter>",
    "order": "Give all letters in the correct order, first to last. Final line: ANSWER: <letter>, <letter>, ...",
    "match": "Assign one option letter to each numbered statement (each option used once). "
             "Final line: ANSWER: {\"1\": \"<letter>\", \"2\": \"<letter>\", ...}",
}


def prompt(it: dict) -> str:
    parts = [it["question"], ""]
    for i, s in enumerate(it.get("statements", []), 1):
        parts.append(f"{i}. {s}")
    if it.get("options"):
        if it.get("statements"):
            parts.append("")
            parts.append("Options:")
        for k, v in it["options"].items():
            parts.append(f"{k}) {v}")
    parts += ["", FORMATS[it["type"]]]
    return "\n".join(parts)


def _last_answer(text: str) -> str | None:
    hits = re.findall(r"ANSWER\s*:\s*(.+)", text or "", flags=re.I)
    return hits[-1].strip().strip("`*").strip() if hits else None


def parse(it: dict, text: str):
    raw = _last_answer(text)
    if raw is None:
        return None
    t = it["type"]
    if t == "single":
        m = re.search(r"\b([A-H])\b", raw.upper())
        return m.group(1) if m else None
    if t == "order":
        letters = re.findall(r"\b([A-H])\b", raw.upper())
        return letters or None
    m = re.search(r"\{.*\}", raw)
    if not m:
        return None
    try:
        d = json.loads(m.group(0).replace("'", '"').replace("True", "true").replace("False", "false"))
    except json.JSONDecodeError:
        return None
    n = len(it["statements"])
    if t == "match":
        out = [str(d.get(str(i), "")).strip().upper()[:1] for i in range(1, n + 1)]
    else:
        out = [d.get(str(i)) for i in range(1, n + 1)]
        out = [v if isinstance(v, bool) else (str(v).lower() in ("true", "yes") if v is not None else None) for v in out]
    return out


def score(it: dict, ans) -> float:
    if ans is None:
        return 0.0
    t, key, pts = it["type"], it["key"], it["points"]
    if t == "single":
        return float(pts) if ans == key else 0.0
    if t == "kprim":
        right = sum(a == k for a, k in zip(ans, key))
        return {4: pts, 3: pts / 2}.get(right, 0.0)
    if t == "order":
        right = sum(a == k for a, k in zip(ans, key))
        return pts * right / len(key)
    right = sum(a == k for a, k in zip(ans, key))   # tf, yesno, match
    return pts * right / len(key)


def run_one(model: str, it: dict, k: int, out: Path, max_tokens: int, timeout: int) -> str:
    path = out / f"{it['id']}__k{k}.json"
    if path.exists():
        return "cached"
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt(it)}]
    last = None
    for attempt in range(3):
        try:
            rec = chat(model, msgs, max_tokens=max_tokens, temperature=0.7, timeout=timeout)
            rec.update(item_id=it["id"], sample=k, prompt=msgs[-1]["content"])
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            return "ok"
        except Exception as e:  # noqa: BLE001 - gateway errors are retried, then reported
            last = e
            time.sleep(30 * (attempt + 1))
    return f"failed: {type(last).__name__}: {str(last)[:120]}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()

    spec = json.loads((BENCH_DIR / "items" / a.course / a.exam / "mc_items.json").read_text(encoding="utf-8"))
    items = spec["items"]
    total = sum(it["points"] for it in items)
    summary = {}
    for model in a.models:
        out = BENCH_DIR / "results" / slug(model) / f"{a.course}__{a.exam}__mc"
        out.mkdir(parents=True, exist_ok=True)
        if not a.score_only:
            jobs = [(it, k) for it in items for k in range(1, a.samples + 1)]
            with ThreadPoolExecutor(a.workers) as ex:
                futs = {ex.submit(run_one, model, it, k, out, a.max_tokens, a.timeout): (it["id"], k) for it, k in jobs}
                for f in as_completed(futs):
                    status = f.result()
                    if status not in ("ok", "cached"):
                        print(f"{model} {futs[f]}: {status}", flush=True)
        per_sample, unparsed, tokens, n_answers, got_parsed, max_parsed = [], 0, [], 0, 0.0, 0.0
        for k in range(1, a.samples + 1):
            pts = 0.0
            for it in items:
                p = out / f"{it['id']}__k{k}.json"
                if not p.exists():
                    continue
                rec = json.loads(p.read_text(encoding="utf-8"))
                ans = parse(it, rec.get("content", ""))
                unparsed += ans is None
                n_answers += 1
                tokens.append(rec.get("usage", {}).get("output_tokens") or 0)
                pts += score(it, ans)
                if ans is not None:
                    got_parsed += score(it, ans)
                    max_parsed += it["points"]
            per_sample.append(pts)
        summary[model] = {"points_per_sample": per_sample, "total": total,
                          "mean_pct": round(100 * statistics.mean(per_sample) / total, 1),
                          "sd_pct": round(100 * statistics.pstdev(per_sample) / total, 1),
                          "unparsed": unparsed, "answers": n_answers,
                          # upper bound that ignores format failures (the strict mean_pct is the reported score)
                          "pct_on_parsed": round(100 * got_parsed / max_parsed, 1) if max_parsed else None,
                          "mean_output_tokens": round(statistics.mean(tokens)) if tokens else None}
        print(f"{model}: {summary[model]}", flush=True)
    (BENCH_DIR / "results" / f"mc_{slug(a.course)}_{a.exam}.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
