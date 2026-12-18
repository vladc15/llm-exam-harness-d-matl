"""Read a meta-harness candidate's search run the way the proposer needs it (docs/meta-harness.md).

    python -I bench/meta_traces.py <candidate id> [--split search] [--min-diff 1] [--chars 600]

For each exam of the run: per question the candidate's and the baseline's mean points, and for every question where
they differ by at least --min-diff points, each sample's judge explanation and the start of the candidate's answer
(plus the number of model calls and what each call returned, for multi-call candidates). Reads only the search split's
results (bench/results/meta/runs/<id>/<split>.json and the files it points to).
"""
import argparse
import json
import re
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent


def explanations(ws: Path, qid: str, model_dir: str) -> dict:
    mp = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))
    out = {}
    for f in (ws / "questions" / re.sub(r"[^0-9A-Za-z]+", "_", qid) / "evals").glob("Exam*.json"):
        if mp[f.stem]["model_dir"] == model_dir:
            g = json.loads(f.read_text(encoding="utf-8"))["grades"][0]
            out[mp[f.stem]["sample"]] = (g["awarded_points"], g["explanation"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cid")
    ap.add_argument("--split", default="search")
    ap.add_argument("--min-diff", type=float, default=1.0)
    ap.add_argument("--chars", type=int, default=600)
    args = ap.parse_args()
    run = json.loads((BENCH / "results" / "meta" / "runs" / args.cid / f"{args.split}.json").read_text(encoding="utf-8"))
    mdir = re.sub(r"[^0-9A-Za-z.-]+", "_", run["model"])
    print(f"{args.cid} on {args.split}: {run['score']}% vs baseline {run['baseline']}% ({run['delta']:+.1f})")
    for e in run["exams"]:
        print(f"\n=== {e['exam']}: {e['candidate_points']} vs {e['baseline_points']} of {e['points']:g}; "
              f"no answer {e['no_answer']}; {e['calls']} calls; {e['output_tokens']} output tokens")
        ws = REPO / e["workspace"]
        for qid, q in e["questions"].items():
            c, b = q["candidate"], q["baseline"]
            mark = "" if c is None or b is None or abs(c - b) < args.min_diff else ("  <-- GAIN" if c > b else "  <-- LOSS")
            print(f"  {qid:6} /{q['max']:<4g} cand {c if c is not None else '-':>5}  base {b if b is not None else '-':>5}{mark}")
        for qid, q in e["questions"].items():
            c, b = q["candidate"], q["baseline"]
            if c is None or b is None or abs(c - b) < args.min_diff:
                continue
            print(f"\n--- {e['exam']} {qid} ({q['max']:g} pts): candidate {c} vs baseline {b}")
            for s, (pts, why) in sorted(explanations(ws, qid, mdir).items()):
                print(f"  [judge, sample {s}: {pts}] {why[:args.chars]}")
            for f in sorted((REPO / e["answers_dir"]).glob(re.sub(r"[^0-9A-Za-z]+", "_", qid) + "__k*.json")):
                r = json.loads(f.read_text(encoding="utf-8"))
                calls = r.get("meta", {}).get("calls", [])
                print(f"  [answer {f.stem}, {len(calls)} call(s), finish {r['finish_reason']}] "
                      f"{(r['content'] or '')[:args.chars]!r}")
                for i, cl in enumerate(calls[:-1] if len(calls) > 1 else []):
                    print(f"     call {i + 1} ({cl.get('purpose')}): {(cl.get('content') or cl.get('error') or '')[:300]!r}")


if __name__ == "__main__":
    main()
