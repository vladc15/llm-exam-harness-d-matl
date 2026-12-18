"""Run the whole raw benchmark over every exam PDF in data/<course>/exams/:

  1. reference  - REF_MODEL reads the whole exam (images + text) and writes solutions + marking criteria (bench/make_reference.py);
                  all files of this reference carry REF_TAG in their names
  2. solve      - each tested vision model answers every question from the same exam pages            (bench/solve.py --mode pages)
  3. judge      - the scoring toolkit grades the answers against the reference with JUDGE_MODEL       (bench/build_workspace.py +
                  bench/judge_workspace.py, parallel and retried because the gateway returns sporadic 500s and stalls);
                  --per-question grades one question per request instead of one whole answer set

Every stage skips work that already exists, so re-running continues where it stopped.

    python bench/run_all.py                         # all exams, all stages
    python bench/run_all.py --only Mechanik --stages reference solve
    python bench/run_all.py --only Mechanik --stages solve judge --per-question --harness tools   # a harness
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
TOOLKIT = REPO / "command_line_scoring"
sys.path.insert(0, str(BENCH))
from llm import check_roles
# Reference chosen 2026-10-17 from the FS2022 comparison (bench/README.md, "Reference model choice"). Its files carry the
# tag, so they never mix with the earlier DeepSeek reference: reference_llm/<course>/<exam>__kimi.json,
# results/<model>/<course>__<exam>__pages__kimi/, workspaces/pages/<course>_<exam>__kimi/.
REF_MODEL, REF_TAG = "CSCS-Inference/moonshotai/Kimi-K2.7-Code", "kimi"
# Judge chosen 2026-10-17 (bench/README.md, "Judge model choice"): Qwen3.8-27B on SwissAI-Research, which is outside the
# shared 15/min RCP + CSCS-Inference budget, so judging needs no rate cap and does not slow the solve stage.
# Calibration: gpt-oss-120b (the strictest judge tested) re-grades a fixed random 10% into evals_calib_gptoss/, and the
# agreement is written to <ws>/calibration_evals_calib_gptoss.json. gpt-oss draws from the shared budget, hence 12/min.
JUDGE_MODEL, JUDGE_EFFORT = "SwissAI-Research/Qwen/Qwen3.8-27B", "medium"  # rejects "high"
JUDGE_WORKERS, JUDGE_PER_MINUTE = 8, 600
CALIB_MODEL, CALIB_EFFORT, CALIB_SAMPLE, CALIB_DIR = "RCP-AIaaS/openai/gpt-oss-120b", "medium", 0.1, "evals_calib_gptoss"
# Every image reader that is neither reference nor judge (2026-10-17). Left out: Qwen3.5-397B (far too slow on the
# gateway), Qwen3.8 (now the judge), the epfl-aiaas aliases, and models that ignore or reject images (see README).
TESTED = ["CSCS-Inference/google/gemma-4-31B-it", "RCP-AIaaS/Qwen/Qwen3.6-35B-A3B",
          "RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506", "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash",
          "RCP-AIaaS/zai-org/GLM-5.3-Flash"]


def exam_key(pdf: Path) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", pdf.stem).strip("_")


def run(cmd, cwd=REPO, env=None) -> int:
    print("  $", " ".join(f"{k}={v}" for k, v in (env or {}).items()), " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=cwd, env={**os.environ, **(env or {})}).returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="substrings; keep exams whose 'course/file' path contains any of them")
    ap.add_argument("--stages", nargs="+", default=["reference", "solve", "judge"])
    ap.add_argument("--models", nargs="+", default=TESTED)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--judge-passes", type=int, default=6)
    ap.add_argument("--per-question", action="store_true",
                    help="judge one question per request (workspace <course>_<exam>__<tag>__perq) instead of whole sets")
    ap.add_argument("--no-calibration", action="store_true", help="skip the gpt-oss re-grading of 10%%")
    ap.add_argument("--harness", choices=["none", "budget", "tools", "rag"], default="none",
                    help="solve with this harness (bench/solve.py) and judge its answers in a workspace of its own "
                         "(cheatsheet needs a --cheatsheet file: run solve.py directly)")
    args = ap.parse_args()
    harness = [] if args.harness == "none" else ["--harness", args.harness]
    htag = "" if args.harness == "none" else f"__h-{args.harness}"
    check_roles(REF_MODEL, JUDGE_MODEL, args.models)
    check_roles(REF_MODEL, CALIB_MODEL, args.models)

    pdfs = sorted(REPO.glob("data/*/exams/*.pdf"))
    if args.only:
        pdfs = [p for p in pdfs if any(s.lower() in f"{p.parent.parent.name}/{p.name}".lower() for s in args.only)]
    summary = []
    for pdf in pdfs:
        course, exam = pdf.parent.parent.name, exam_key(pdf)
        print(f"\n=== {course} / {pdf.name}  ->  {exam}", flush=True)
        ref = BENCH / "reference_llm" / course / f"{exam}__{REF_TAG}.json"
        if "reference" in args.stages and not ref.exists():
            run([sys.executable, "-I", BENCH / "make_reference.py", "--pdf", pdf.relative_to(REPO), "--course", course,
                 "--exam", f"{exam}__{REF_TAG}", "--model", REF_MODEL])
        if not ref.exists():
            summary.append((course, exam, "no reference"))
            continue
        if "solve" in args.stages:
            run([sys.executable, "-I", BENCH / "solve.py", "--mode", "pages", "--course", course, "--exam", exam,
                 "--ref-tag", REF_TAG, "--samples", args.samples, "--workers", 6, "--max-tokens", 32000,
                 *harness, "--models", *args.models])
        if "judge" in args.stages:
            ws = BENCH / "workspaces" / "pages" / f"{course}_{exam}__{REF_TAG}{htag}{'__perq' if args.per_question else ''}"
            if not ws.exists():  # build once; build_workspace.py refuses to touch an existing workspace
                run([sys.executable, "-I", BENCH / "build_workspace.py", "--course", course, "--exam", exam,
                     "--ref-tag", REF_TAG, "--judge", JUDGE_MODEL, "--judge-effort", JUDGE_EFFORT, *harness,
                     *(["--per-question"] if args.per_question else [])])
            run([sys.executable, "-I", BENCH / "judge_workspace.py", ws, "--passes", args.judge_passes,
                 "--workers", JUDGE_WORKERS, "--per-minute", JUDGE_PER_MINUTE])
            if not args.no_calibration:
                run([sys.executable, "-I", BENCH / "judge_workspace.py", ws, "--passes", args.judge_passes,
                     "--sample", CALIB_SAMPLE, "--output-dir", CALIB_DIR, "--compare-to", "evals"],
                    env={"OPENAI_MODEL": CALIB_MODEL, "OPENAI_REASONING_EFFORT": CALIB_EFFORT})
            n_sets = len(json.loads((ws / "mapping.json").read_text()))
            done = len(list((ws / "evals").glob("Exam*.json")))
            summary.append((course, exam, f"judged {done}/{n_sets} answer sets"))
    print("\n=== summary")
    for row in summary:
        print("  ", *row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
