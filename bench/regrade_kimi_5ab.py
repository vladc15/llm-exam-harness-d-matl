"""Regrade Mechanik FS2022 5.a/5.b with the corrected key in every per-question workspace graded against the Kimi key.

The Kimi key (reference_llm/Mechanik/Mechanik_FS2022_EN__kimi.json) had the same Figure 10 error as the b7 "official"
key (A/B and C/D swapped, docs/benchmark-6-exams.md 4.1); its 5.a/5.b were replaced by the corrected ones on
2026-12-09. This is bench/regrade_fs22_5ab.py generalised to those older workspaces (Phase C, H-budget/vote/verify/
tools/cheatsheet, Apertus): targets are found from bench_layout.json, samples may start above 1 (k4-5 workspaces).

For each workspace W: build a temporary workspace with --items 5.a 5.b (same answers, models, samples), check that it
maps ExamNNN to the same (model, sample) and the same answer text as W, judge it with W's judge (Qwen3.8), then move
W's old questions/5_a, 5_b to W/questions_oldkey5ab/ and the new ones in, and re-merge W's evals.

Only the main judge (evals/) is regraded. The second judge's 5.a/5.b grades (evals_gptoss/) move to
questions_oldkey5ab/ with the old question folders; regrade them at the end with
    OPENAI_MODEL=RCP-AIaaS/openai/gpt-oss-120b OPENAI_REASONING_EFFORT=medium \
        python -I bench/judge_workspace.py <W> --output-dir evals_gptoss
which grades only what is missing. Until then, gpt-oss totals of these workspaces lack 5.a/5.b.

    python -I bench/regrade_kimi_5ab.py [--dry-run]     (repo root, WSL; skips workspaces already done)
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pymupdf

REPO = Path(__file__).resolve().parents[1]
WS = REPO / "bench" / "workspaces" / "pages"
QS = ["5_a", "5_b"]


def run(args):
    p = subprocess.run([sys.executable, "-I", *args], cwd=REPO, capture_output=True, text=True)
    tail = (p.stdout + p.stderr).strip().splitlines()[-3:]
    print("   " + " | ".join(tail), flush=True)
    if p.returncode:
        raise RuntimeError(f"failed: {args[0]}")


def text(pdf: Path) -> str:
    with pymupdf.open(pdf) as d:
        return "".join(page.get_text() for page in d)


def targets():
    for w in sorted(WS.glob("Mechanik_Mechanik_FS2022_EN__kimi*__perq")):
        lay_p = w / "bench_layout.json"
        if w.name.endswith("__tmp5ab") or not lay_p.exists():
            continue
        lay = json.loads(lay_p.read_text(encoding="utf-8"))
        if lay.get("ref_tag") == "kimi" and lay.get("layout") == "per_question" and \
                all(q.replace("_", ".") in lay.get("questions", []) for q in QS):
            yield w, lay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for w, lay in targets():
        name = w.name
        if (w / "questions_oldkey5ab").exists():
            print(f"== {name}: already done, skipped")
            continue
        mp = json.loads((w / "mapping.json").read_text(encoding="utf-8"))
        models = sorted({v["model_dir"] for v in mp.values()})
        s_lo, s_hi = min(v["sample"] for v in mp.values()), max(v["sample"] for v in mp.values())
        tmp = WS / (name + "__tmp5ab")
        args = ["bench/build_workspace.py", "--course", "Mechanik", "--exam", "Mechanik_FS2022_EN", "--ref-tag", "kimi",
                "--per-question", "--judge", lay["judge"], "--judge-effort", lay["judge_effort"], "--models", *models,
                "--samples", str(s_hi), "--from-sample", str(s_lo), "--name", tmp.name, "--items", "5.a", "5.b"]
        if lay.get("run_tag"):
            args += ["--run-tag", lay["run_tag"]]
        if lay.get("harness"):
            args += ["--harness", lay["harness"]]
        print(f"== {name}: {len(mp)} answer sets, {len(models)} model(s), samples {s_lo}-{s_hi}, "
              f"harness {lay.get('harness')}, run tag {lay.get('run_tag')}, judge {lay['judge'].split('/')[-1]}",
              flush=True)
        if a.dry_run:
            continue
        if not tmp.exists():
            run(args)
        tmap = json.loads((tmp / "mapping.json").read_text(encoding="utf-8"))
        same = {k: (v["model_dir"], v["sample"]) for k, v in mp.items()} == \
               {k: (v["model_dir"], v["sample"]) for k, v in tmap.items()}
        if not same:
            print("   !! answer sets map differently: skipped (temporary workspace kept)")
            continue
        diff = [(q, e) for q in QS for e in sorted(mp)
                if text(w / "questions" / q / "RawExams" / f"{e}.pdf") != text(tmp / "questions" / q / "RawExams" / f"{e}.pdf")]
        if diff:
            print(f"   !! answer text differs from the graded one: {diff[:6]}: skipped (temporary workspace kept)")
            continue
        run(["bench/judge_workspace.py", str(tmp), "--workers", "6", "--per-minute", "600"])
        missing = [(q, e) for q in QS for e in tmap if not (tmp / "questions" / q / "evals" / f"{e}.json").exists()]
        if missing:
            print(f"   !! not all graded {missing[:6]}: skipped (temporary workspace kept, rerun to continue)")
            continue
        old = w / "questions_oldkey5ab"
        old.mkdir()
        for q in QS:
            shutil.move(str(w / "questions" / q), str(old / q))
            shutil.move(str(tmp / "questions" / q), str(w / "questions" / q))
        shutil.rmtree(tmp)
        run(["bench/judge_workspace.py", str(w), "--workers", "6", "--per-minute", "600"])  # nothing to grade: re-merge
        print(f"   swapped in; old grades in {old.name}/", flush=True)
    print("REGRADE KIMI 5AB DONE")


if __name__ == "__main__":
    main()
