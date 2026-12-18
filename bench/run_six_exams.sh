#!/usr/bin/env bash
# Six-exam benchmark (docs/benchmark-6-exams.md) for one more model, with the b7 settings:
# pages mode, T=0.7, 32k tokens, 30-minute answer limit, every question, official answer keys, Qwen3.8 judge.
#
#   bench/run_six_exams.sh solve <model> <run tag> <workers>
#   bench/run_six_exams.sh judge <model> <run tag> <workspace label>
#
# solve: 3 samples per question, then a second pass that re-asks answers lost to gateway errors (cached answers are
#        skipped, so the command is resumable).
# judge: one per-question workspace per exam, named <course>_<exam>__official__r-<tag>__<label>__perq so it never
#        collides with the b7 workspaces that hold the other models. Run one judge at a time.
#
# Run from the repo root in WSL with the dslab env active.
set -uo pipefail
step=$1; model=$2; tag=$3; arg4=${4:-}
cd "$(dirname "$0")/.."

EXAMS=(
  "Mechanik|Mechanik_FS2022_EN"
  "Mechanik|Mechanik_HS2022"
  "Thermal and Transport Properties|TTP_2022HS"
  "Thermal and Transport Properties|TTP_2023FS"
  "Physik I|Physik_I_2021HS"
  "Chemie II|Chemie_II_2023_FS_nosol"
)
slug=$(python -I -c "import sys; sys.path.insert(0, 'bench'); import llm; print(llm.slug('$model'))")
log="bench/results/six_exams_${slug}_r-${tag}.log"

for entry in "${EXAMS[@]}"; do
  course=${entry%%|*}; exam=${entry##*|}
  if [ "$step" = solve ]; then
    for pass in 1 2; do
      echo "== $(date -Is) solve $exam pass $pass" | tee -a "$log"
      python -I bench/solve.py --mode pages --all-items --course "$course" --exam "$exam" --ref-tag official \
        --run-tag "$tag" --models "$model" --samples 3 --max-tokens 32000 --temperature 0.7 \
        --answer-timeout 1800 --workers "$arg4" >> "$log" 2>&1
    done
  elif [ "$step" = judge ]; then
    ws="${course}_${exam}__official__r-${tag}__${arg4}__perq"
    echo "== $(date -Is) judge $ws" | tee -a "$log"
    python -I bench/build_workspace.py --course "$course" --exam "$exam" --ref-tag official --run-tag "$tag" \
      --models "$slug" --samples 3 --per-question --name "$ws" \
      --judge SwissAI-Research/Qwen/Qwen3.8-27B --judge-effort medium >> "$log" 2>&1
    python -I bench/judge_workspace.py "bench/workspaces/pages/$ws" --workers 8 --per-minute 600 >> "$log" 2>&1
  fi
done
echo "== $(date -Is) $step done" | tee -a "$log"
