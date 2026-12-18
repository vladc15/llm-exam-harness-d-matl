"""Evaluate one meta-harness candidate on a split: solve, judge, score against the b7 baseline (docs/meta-harness.md).

    python -I bench/meta_eval.py bench/meta/candidates/<id>.py [--split search] [--model MODEL] [--samples 2]
        [--items 1.a 2.b ...] [--workers 4] [--label apertus]

For each exam of the split (bench/meta/splits.json): solve.py --harness-file (up to 3 passes, so answers lost to
gateway errors are asked again), build_workspace.py --per-question with the Qwen3.8 judge, judge_workspace.py, then
the per-question mean points over samples 1..N, beside the b7 baseline answers of the same model and samples, graded by
the same judge. Written to bench/results/meta/runs/<id>/<split>.json (gitignored: it holds per-question scores) and
one summary line appended to bench/results/meta/leaderboard.jsonl. The score of a split is the mean over its exams of
% of points, so a short exam counts as much as a long one.

Traces for the proposer: the answer files (with every call of the candidate under meta.calls) in
bench/results/<model dir>/<course>__<exam>__pages__official__r-b7__h-meta-<id>/ and the judge's reasons in the
workspace bench/workspaces/pages/<course>_<exam>__official__r-b7__h-meta-<id>__s<N>[__<items>]__perq/questions/*/evals/.
"""
import argparse
import collections
import json
import re
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
sys.path.insert(0, str(BENCH))
from llm import slug

JUDGE = ["--judge", "SwissAI-Research/Qwen/Qwen3.8-27B", "--judge-effort", "medium"]
COMMON = ["--mode", "pages", "--ref-tag", "official", "--run-tag", "b7", "--max-tokens", "32000"]
WS = BENCH / "workspaces" / "pages"
OUT = BENCH / "results" / "meta"


def run(cmd: list) -> str:  # cmd: script path and its arguments
    print("$ " + " ".join(cmd), flush=True)
    p = subprocess.run([sys.executable, "-I", *cmd], cwd=REPO, capture_output=True, text=True)
    out = p.stdout + p.stderr
    for line in out.splitlines():
        if not line.startswith("ok "):  # per-answer lines are many; failures and summaries are what matter
            print("  " + line, flush=True)
    if p.returncode:
        raise SystemExit(f"failed ({p.returncode}): {' '.join(cmd)}")
    return out


def grades(ws: Path, model_dir: str, samples: int) -> dict:
    """question -> [points of samples 1..samples] for one model, from a per-question workspace."""
    if not (ws / "mapping.json").exists():
        return {}
    mp = json.loads((ws / "mapping.json").read_text(encoding="utf-8"))
    pts = collections.defaultdict(list)
    for f in ws.glob("questions/*/evals/Exam*.json"):
        m = mp[f.stem]
        if m["model_dir"] != model_dir or m["sample"] > samples:
            continue
        for g in json.loads(f.read_text(encoding="utf-8"))["grades"]:
            pts[g["rubric_item"]].append(g["awarded_points"])
    return pts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--split", default="search")
    ap.add_argument("--model", default="RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--items", nargs="+", help="only these question ids (a quick check; not comparable with full runs)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--label", default="", help="model label for a model other than Mistral (e.g. apertus): goes into "
                    "the workspace names, and the b7 fallback baseline is <course>_<exam>__official__r-b7__<label>__perq")
    ap.add_argument("--baseline", default="c000_baseline",
                    help="candidate whose run is the baseline (same server, same samples); the b7 answers when it has "
                         "no workspace for an exam, or for itself. Mistral's gateway server changed after b7 "
                         "(vLLM 0.32.0 -> 0.34.0, 2026-11-29) and the same prompt scores higher, so b7 is not comparable")
    args = ap.parse_args()
    lab = f"__{args.label}" if args.label else ""
    cid = args.candidate.stem
    exams = json.loads((BENCH / "meta" / "splits.json").read_text(encoding="utf-8"))[args.split]
    mdir = slug(args.model)
    rows, per_exam = {}, []
    for course, exam in exams:
        ref = json.loads((BENCH / "reference_llm" / course / f"{exam}__official.json").read_text(encoding="utf-8"))
        qmax = {it["id"]: float(it["points"]) for it in ref["items"]}
        ids = [q for q in qmax if not args.items or q in args.items]
        if not ids:
            continue
        sel = ["--items", *ids] if args.items else []
        for attempt in range(3):
            out = run(["bench/solve.py", "--course", course, "--exam", exam, *COMMON,
                       "--samples", str(args.samples), "--workers", str(args.workers), "--models", args.model,
                       "--harness-file", str(args.candidate), "--all-items", *sel])
            if "FAILED" not in out:
                break
        tag = "" if not args.items else "__" + re.sub(r"[^0-9A-Za-z]+", "", "-".join(ids))[:40]
        name = f"{course}_{exam}__official__r-b7__h-meta-{cid}{lab}__s{args.samples}{tag}__perq"
        if not (WS / name).exists():
            run(["bench/build_workspace.py", "--course", course, "--exam", exam, "--ref-tag", "official",
                 "--run-tag", "b7", "--harness", f"meta-{cid}", "--per-question", *JUDGE, "--models", mdir,
                 "--samples", str(args.samples), "--name", name, *sel])
        run(["bench/judge_workspace.py", str(WS / name), "--workers", "6", "--per-minute", "600",
             "--timeout", "900"])  # long Apertus answers need more than the 180 s default
        cand = grades(WS / name, mdir, args.samples)
        bws = WS / f"{course}_{exam}__official__r-b7__h-meta-{args.baseline}{lab}__s{args.samples}{tag}__perq"
        if cid == args.baseline or not bws.exists():
            bws = WS / f"{course}_{exam}__official__r-b7{lab}__perq"
        base = grades(bws, mdir, args.samples)
        rdir = BENCH / "results" / mdir / f"{course}__{exam}__pages__official__r-b7__h-meta-{cid}"
        recs = [json.loads(f.read_text(encoding="utf-8")) for f in rdir.glob("*.json")]
        recs = [r for r in recs if r["sample"] <= args.samples and r["item_id"] in ids]
        q = {}
        for i in ids:
            c, b = cand.get(i), base.get(i)
            q[i] = {"max": qmax[i], "candidate": statistics.mean(c) if c else None,
                    "baseline": statistics.mean(b) if b else None, "candidate_samples": c, "baseline_samples": b}
        total = sum(qmax[i] for i in ids)
        cs = sum(v["candidate"] or 0 for v in q.values())
        bs = sum(v["baseline"] or 0 for v in q.values())
        missing = [i for i, v in q.items() if v["candidate"] is None or len(v["candidate_samples"]) < args.samples]
        e = {"course": course, "exam": exam, "points": total, "candidate_points": round(cs, 2),
             "baseline_points": round(bs, 2), "candidate_pct": round(100 * cs / total, 1),
             "baseline_pct": round(100 * bs / total, 1), "ungraded": missing,
             "no_answer": sum(1 for r in recs if not (r["finish_reason"] == "stop" and r["content"].strip())),
             "output_tokens": sum((r.get("usage") or {}).get("output_tokens") or 0 for r in recs),
             "calls": sum(len(r.get("meta", {}).get("calls", [])) for r in recs),
             "answers_dir": str(rdir.relative_to(REPO)), "workspace": str((WS / name).relative_to(REPO)),
             "baseline_workspace": str(bws.relative_to(REPO)),
             "questions": q}
        per_exam.append(e)
        print(f"{exam}: candidate {e['candidate_pct']}% vs baseline {e['baseline_pct']}% "
              f"({cs:.1f} vs {bs:.1f} of {total:g}); no answer {e['no_answer']}; ungraded {missing or 'none'}")
    score = round(statistics.mean(e["candidate_pct"] for e in per_exam), 1)
    base = round(statistics.mean(e["baseline_pct"] for e in per_exam), 1)
    res = {"candidate": cid, "split": args.split, "model": args.model, "samples": args.samples, "items": args.items,
           "score": score, "baseline": base, "delta": round(score - base, 1),
           "time": datetime.now().isoformat(timespec="seconds"), "exams": per_exam}
    (OUT / "runs" / cid).mkdir(parents=True, exist_ok=True)
    (OUT / "runs" / cid / f"{args.split}{lab}{'_items' if args.items else ''}.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "leaderboard.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({k: res[k] for k in ("candidate", "split", "model", "samples", "items", "score", "baseline",
                                                "delta", "time")}
                           | {"baseline_from": sorted({Path(e["baseline_workspace"]).name for e in per_exam})}
                           | {"per_exam": {e["exam"]: [e["candidate_pct"], e["baseline_pct"]] for e in per_exam}}) + "\n")
    print(f"\n{cid} on {args.split}: {score}% vs baseline {base}% ({res['delta']:+.1f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
