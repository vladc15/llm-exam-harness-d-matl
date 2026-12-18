"""Regrade Mechanik FS2022 5.a/5.b in every per-question workspace after the key correction of 2026-12-08.

For each workspace W: build a temporary workspace with build_workspace.py --items 5.a 5.b (same answers dir, models,
samples), check that it maps ExamNNN to the same (model, sample) and holds the same answer text as W, judge it, then
move W's old questions/5_a, 5_b to W/questions_oldkey5ab/ and the new ones in, and re-merge W's evals.
Run from the repo root in WSL: .venv-linux/bin/python -I bench/regrade_fs22_5ab.py (already run 2026-12-08; it skips workspaces that are done)
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pymupdf

REPO = Path(__file__).resolve().parents[1]
WS = REPO / "bench" / "workspaces" / "pages"
P = "Mechanik_Mechanik_FS2022_EN__official__r-b7"
TARGETS = [f"{P}__perq", f"{P}__k1__perq", f"{P}__deepseek1017__k1__perq", f"{P}__h-figure__full3__perq",
           f"{P}__h-figure__gemma__perq", f"{P}__h-figure__nogemma__perq", f"{P}__h-figure-crops__perq",
           f"{P}__h-figure-Qwen3.6-35B-A3B__perq", f"{P}__h-figure-crops__full-glm-qwen__perq",
           f"{P}__h-figure-crops__full-mis-gem__v2__perq"]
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


def main():
    for name in TARGETS:
        w = WS / name
        if (w / "questions_oldkey5ab").exists():
            print(f"== {name}: already done, skipped")
            continue
        lay = json.loads((w / "bench_layout.json").read_text(encoding="utf-8"))
        mp = json.loads((w / "mapping.json").read_text(encoding="utf-8"))
        models = sorted({v["model_dir"] for v in mp.values()})
        samples = max(v["sample"] for v in mp.values())
        tmp = WS / (name + "__tmp5ab")
        print(f"== {name}: {len(mp)} answer sets, models {[m.split('_', 1)[1] for m in models]}, samples 1-{samples}",
              flush=True)
        if not tmp.exists():
            args = ["bench/build_workspace.py", "--course", "Mechanik", "--exam", "Mechanik_FS2022_EN", "--ref-tag",
                    "official", "--run-tag", lay["run_tag"], "--per-question", "--judge", lay["judge"],
                    "--judge-effort", lay["judge_effort"], "--models", *models, "--samples", str(samples),
                    "--name", tmp.name, "--items", "5.a", "5.b"]
            if lay.get("harness"):
                args += ["--harness", lay["harness"]]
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
    print("REGRADE 5AB DONE")


if __name__ == "__main__":
    main()
