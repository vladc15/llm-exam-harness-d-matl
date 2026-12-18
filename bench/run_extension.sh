#!/usr/bin/env bash
# Extension exams with SYNTHETIC answer keys (one exam per materials course; keys drafted by Claude, cross-checked
# against an independent Qwen3.5 key; bench/reference/synthetic/). All six models, 1 sample, b7 settings: pages mode,
# every question, T=0.7, 32k tokens, 30-minute answer limit, Qwen3.8 judge. Report separately from the official-key
# exams.
#
#   bench/run_extension.sh "<course>|<exam>" ...      solve (2 passes, resumable), then build + judge one workspace
#
# Workspaces: <course>_<exam>__synthetic__r-ext1__perq. Run from the repo root in WSL with the dslab env active.
set -uo pipefail
cd "$(dirname "$0")/.."
TAG=${TAG:-ext1}
WORKERS=${WORKERS:-3}
MODELS=(RCP-AIaaS/zai-org/GLM-5.3-Flash RCP-AIaaS/Qwen/Qwen3.6-35B-A3B
        RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017 RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506
        CSCS-Inference/google/gemma-4-31B-it CSCS-Inference/swiss-ai/Apertus-v1.5-70B)
SLUGS=$(python -I -c "import sys; sys.path.insert(0, 'bench'); import llm; print(' '.join(llm.slug(m) for m in sys.argv[1:]))" "${MODELS[@]}")
log="bench/results/extension_r-${TAG}.log"

for entry in "$@"; do
  course=${entry%%|*}; exam=${entry##*|}
  for pass in 1 2; do
    echo "== $(date -Is) solve $exam pass $pass" | tee -a "$log"
    python -I bench/solve.py --mode pages --all-items --course "$course" --exam "$exam" --ref-tag synthetic \
      --run-tag "$TAG" --models "${MODELS[@]}" --samples 1 --max-tokens 32000 --temperature 0.7 \
      --answer-timeout 1800 --workers "$WORKERS" >> "$log" 2>&1
  done
  ws="${course}_${exam}__synthetic__r-${TAG}__perq"
  echo "== $(date -Is) judge $ws" | tee -a "$log"
  # shellcheck disable=SC2086
  python -I bench/build_workspace.py --course "$course" --exam "$exam" --ref-tag synthetic --run-tag "$TAG" \
    --models $SLUGS --samples 1 --per-question --name "$ws" \
    --judge SwissAI-Research/Qwen/Qwen3.8-27B --judge-effort medium >> "$log" 2>&1
  python -I bench/judge_workspace.py "bench/workspaces/pages/$ws" --workers 8 --per-minute 600 >> "$log" 2>&1
done
echo "== $(date -Is) done" | tee -a "$log"
