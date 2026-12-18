"""Stage 3b: grade a workspace built by build_workspace.py with the scoring toolkit, in parallel, with retries.

    python bench/judge_workspace.py bench/workspaces/pages/<name> [--workers 3] [--passes 3] [--output-dir evals]
        [--per-minute 12] [--timeout SECONDS]

Requests start at most --per-minute times a minute in total (the RCP gateway allows 15 and holds the rest, so bursts
stall). Each request has its own timeout (180 s per-question, 1800 s whole-set by default) with no in-request retry;
a stuck request fails and is retried in the next pass.

Whole-set layout: each answer set is one request (score_exams.py --exam ExamNNN.pdf), `workers` at a time.
Per-question layout: each (question, answer set) pair is one request in questions/<id>/, `workers` at a time. Afterwards
the per-question grades are merged into <ws>/<output-dir>/ExamNNN.json, but only for answer sets whose every question is
graded, so report.py, aggregate.py and compare_judges.py read both layouts the same way. The merged files are derived:
the toolkit's own results and provenance stay in questions/<id>/<output-dir>/.

Calibration: --sample 0.1 grades a fixed random 10% of the requests (into its own --output-dir, normally with another
judge set via OPENAI_MODEL) and reports how it compares with the main judge's results in --compare-to; the report is
also written to <ws>/calibration_<output-dir>.json.

The judge model comes from each toolkit workspace's .env; OPENAI_MODEL / OPENAI_REASONING_EFFORT set in the shell
override it (the toolkit loads .env without overriding), which is how another judge is tried on the same workspace:
always together with a fresh --output-dir. Finished grades are never redone, so re-running continues where it stopped.
Run from the repo root in the dslab environment.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BENCH = Path(__file__).resolve().parent
TOOLKIT = BENCH.parent / "command_line_scoring"
sys.path.insert(0, str(BENCH))
from build_workspace import file_id


def toolkit_workspaces(ws: Path) -> list[Path]:
    """The toolkit workspaces to grade: ws itself (whole-set; also workspaces built before bench_layout.json existed)
    or questions/<id>/ for every question, in question order (per-question)."""
    layout = json.loads((ws / "bench_layout.json").read_text()) if (ws / "bench_layout.json").exists() else {}
    if layout.get("layout") == "per_question":
        return [ws / "questions" / file_id(q) for q in layout["questions"]]
    return [ws]


class RateLimit:
    """At most `per_minute` request starts per minute across all workers. The RCP gateway allows 15 per minute and
    holds requests beyond that instead of rejecting them, so bursts stall."""

    def __init__(self, per_minute: float):
        self.gap, self.next, self.lock = 60.0 / per_minute, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.gap
        time.sleep(max(0.0, start - now))


def grade_one(tws: Path, exam: str, out: Path, attempt: int, limit: RateLimit, timeout: float) -> str:
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"{exam}.pass{attempt}.log"
    limit.wait()
    # the timeout bounds one request; a stuck one fails and is retried in the next pass
    env = {**os.environ, "OPENAI_TIMEOUT_SECONDS": str(timeout), "SCORING_MAX_RETRIES": "0"}
    with log.open("w", encoding="utf-8") as fh:
        subprocess.run([sys.executable, "score_exams.py", "--config", tws / "exam_config.json", "--exam", f"{exam}.pdf",
                        "--output-dir", out], cwd=TOOLKIT, stdout=fh, stderr=subprocess.STDOUT, env=env)
    if (out / f"{exam}.json").exists():
        return "ok"
    fails = [line.strip() for line in log.read_text(encoding="utf-8").splitlines() if "FAILED" in line]
    return f"failed {tws.name}/{exam}: {(fails or ['no FAILED line, see ' + str(log)])[0][:160]}"


def merge(ws: Path, tws_list: list[Path], out_name: str) -> tuple[int, int]:
    """Per-question grades -> one file per answer set, in question order; only for complete answer sets."""
    mapping = json.loads((ws / "mapping.json").read_text())
    merged = 0
    for exam in mapping:
        parts = [tws / out_name / f"{exam}.json" for tws in tws_list]
        if not all(p.exists() for p in parts):
            continue
        results = [json.loads(p.read_text(encoding="utf-8")) for p in parts]
        reasons = [f"{tws.name}: {r['human_review_reason']}" for tws, r in zip(tws_list, results) if r["human_review_recommended"]]
        (ws / out_name).mkdir(exist_ok=True)
        (ws / out_name / f"{exam}.json").write_text(json.dumps({
            "grades": [g for r in results for g in r["grades"]],
            "human_review_recommended": bool(reasons), "human_review_reason": "; ".join(reasons),
            "merged_from_per_question": [str(p.relative_to(ws)) for p in parts]}, indent=2, ensure_ascii=False),
            encoding="utf-8")
        merged += 1
    return merged, len(mapping)


def calibration_report(jobs: list, calib: str, main_dir: str, ws: Path) -> None:
    """Calibration judge vs main judge on the sampled requests, per grade: agreement, mean gap and its sign.
    Written to <ws>/calibration_<calib>.json and printed."""
    rows = []
    for tws, e in jobs:
        a, b = tws / main_dir / f"{e}.json", tws / calib / f"{e}.json"
        if a.exists() and b.exists():
            ga = {g["rubric_item"]: g for g in json.loads(a.read_text(encoding="utf-8"))["grades"]}
            for g in json.loads(b.read_text(encoding="utf-8"))["grades"]:
                m = ga[g["rubric_item"]]
                rows.append({"exam": e, "item": g["rubric_item"], "max": g["max_points"],
                             "main": m["awarded_points"], "calibration": g["awarded_points"]})
    if not rows:
        print("calibration: no request graded by both judges yet")
        return
    diff = [r["main"] - r["calibration"] for r in rows]
    summary = {"compared": len(rows), "same_score": sum(d == 0 for d in diff), "mean_abs_diff": sum(map(abs, diff)) / len(diff),
               "mean_main_minus_calibration": sum(diff) / len(diff), "diff_ge_2": sum(abs(d) >= 2 for d in diff),
               "main_share_of_max": sum(r["main"] for r in rows) / sum(r["max"] for r in rows),
               "calibration_share_of_max": sum(r["calibration"] for r in rows) / sum(r["max"] for r in rows)}
    (ws / f"calibration_{calib}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(f"calibration ({calib} vs {main_dir}): {summary['compared']} grades, same score {summary['same_score']}, "
          f"mean |diff| {summary['mean_abs_diff']:.2f} pt, main judge higher by {summary['mean_main_minus_calibration']:+.2f} pt "
          f"on average, {summary['diff_ge_2']} differ by >= 2 pt; share of max {summary['main_share_of_max']:.0%} vs "
          f"{summary['calibration_share_of_max']:.0%}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--workers", type=int, default=3, help="requests in flight at once (RCP models allow 15/min)")
    ap.add_argument("--passes", type=int, default=3, help="retry rounds for failed requests")
    ap.add_argument("--output-dir", default="evals", help="results folder name inside each toolkit workspace")
    ap.add_argument("--per-minute", type=float, default=12, help="request starts per minute (RCP limit: 15)")
    ap.add_argument("--timeout", type=float, help="seconds per request (default 180 per-question, 1800 whole-set)")
    ap.add_argument("--sample", type=float, help="calibration: grade only this fraction of the requests (fixed seed), "
                                                 "into --output-dir, and compare them with --compare-to")
    ap.add_argument("--compare-to", default="evals", help="with --sample: the main judge's results folder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only-samples", type=int, nargs="+",
                    help="grade only the answer sets of these sample numbers (mapping.json), e.g. 1 for a quick "
                         "second-judge pass; the rest can be graded by a later run without the option")
    args = ap.parse_args()

    ws = args.workspace.resolve()
    tws_list = toolkit_workspaces(ws)
    timeout = args.timeout or (180 if len(tws_list) > 1 else 1800)  # a per-question answer takes ~5 s, a set ~1.5 min
    limit = RateLimit(args.per_minute)
    mapping = json.loads((ws / "mapping.json").read_text())
    exams = sorted(e for e, v in mapping.items() if not args.only_samples or v.get("sample") in args.only_samples)
    for tws in tws_list:  # writes Prompts/prompt.txt from the notes; skipped when it is already there
        if not (tws / "Prompts" / "prompt.txt").exists():
            subprocess.run([sys.executable, "prepare_exam.py", "--config", tws / "exam_config.json"], cwd=TOOLKIT,
                           check=True, stdout=subprocess.DEVNULL)
    jobs = [(tws, e) for tws in tws_list for e in exams]
    if args.sample:  # the same pairs on every re-run, so a calibration run resumes like any other
        jobs = sorted(random.Random(args.seed).sample(jobs, max(1, round(args.sample * len(jobs)))))
    for attempt in range(1, args.passes + 1):
        todo = [(tws, e) for tws, e in jobs if not (tws / args.output_dir / f"{e}.json").exists()]
        if not todo:
            break
        print(f"pass {attempt}: {len(todo)} of {len(jobs)} requests to grade", flush=True)
        with ThreadPoolExecutor(args.workers) as ex:
            for line in ex.map(lambda j: grade_one(j[0], j[1], j[0] / args.output_dir, attempt, limit, timeout), todo):
                if line != "ok":
                    print("  " + line, flush=True)
    done = sum((tws / args.output_dir / f"{e}.json").exists() for tws, e in jobs)
    print(f"graded {done} of {len(jobs)} requests")
    if args.sample:
        calibration_report(jobs, args.output_dir, args.compare_to, ws)
        return 0 if done == len(jobs) else 1
    if len(tws_list) > 1:
        merged, total = merge(ws, tws_list, args.output_dir)
        print(f"merged {merged} of {total} answer sets into {ws.name}/{args.output_dir}/")
    return 0 if done == len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
