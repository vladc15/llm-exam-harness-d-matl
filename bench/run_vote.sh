#!/usr/bin/env bash
# H-vote end to end for one model, on a fresh set of samples (docs/harness-experiments.md, section 3):
# gateway check -> solve.py (pool samples) -> vote.py -> two judge workspaces (voted answers, single samples)
# -> both judges -> compare_vote.py.
#
#   bench/run_vote.sh <model id> <pool> <run tag>
#   bench/run_vote.sh CSCS-Inference/google/gemma-4-31B-it 5 2026-10-28
#
# Every sample of the run goes to results/<model>/<course>__<exam>__pages__<ref tag>__r-<run tag>/, so it is never
# mixed with older samples. Each step skips finished work: after an interruption, run the same command again.
# Defaults: COURSE=Mechanik EXAM=Mechanik_FS2022_EN REF_TAG=kimi WORKERS=2 (solver requests in flight), overridable
# from the environment. Run from anywhere in WSL; the dslab environment is activated here.
set -u
MODEL="$1"; POOL="$2"; RUN="$3"
COURSE="${COURSE:-Mechanik}"; EXAM="${EXAM:-Mechanik_FS2022_EN}"; REF_TAG="${REF_TAG:-kimi}"; WORKERS="${WORKERS:-2}"
JUDGE_A="SwissAI-Research/Qwen/Qwen3.8-27B"; JUDGE_B="RCP-AIaaS/openai/gpt-oss-120b"

source ~/miniforge3/etc/profile.d/conda.sh && conda activate dslab
cd "$(dirname "$0")/.."
MDIR=$(echo "$MODEL" | sed 's/[^0-9A-Za-z.-]\+/_/g')
C=(--course "$COURSE" --exam "$EXAM" --ref-tag "$REF_TAG" --run-tag "$RUN")
# the model is part of the names: two models run with the same run tag must not share (or skip into) a workspace
WS_VOTE="${COURSE}_${EXAM}__${REF_TAG}__r-${RUN}__${MDIR}__h-vote__perq"
WS_SINGLE="${COURSE}_${EXAM}__${REF_TAG}__r-${RUN}__${MDIR}__singles__perq"
LOG="bench/results/vote_${MDIR}_r-${RUN}.log"
step() { echo "=== $(date +%H:%M:%S) $*" | tee -a "$LOG"; }

step "gateway check for $MODEL"
python -I - "$MODEL" <<'PY' 2>&1 | tee -a "$LOG"
import sys, time
from dotenv import dotenv_values
from openai import OpenAI
env = dotenv_values("bench/.env")
c = OpenAI(base_url=env["OPENAI_BASE_URL"], api_key=env["OPENAI_API_KEY"], timeout=120, max_retries=0)
t = time.time()
r = c.chat.completions.create(model=sys.argv[1], max_tokens=10, messages=[{"role": "user", "content": "Say ok."}])
dt = time.time() - t
print(f"10-token request: {dt:.1f} s, system_fingerprint {r.system_fingerprint}"
      + ("  !! gateway slow (normal is about 1 s): expect a long run" if dt > 3 else ""))
PY

step "solve: $POOL samples per question"
python -I bench/solve.py --mode pages "${C[@]}" --models "$MODEL" --samples "$POOL" --max-tokens 32000 \
  --workers "$WORKERS" >> "$LOG" 2>&1
step "vote: pool $POOL"
python -I bench/vote.py "${C[@]}" --models "$MODEL" --pool "$POOL" --workers 3 >> "$LOG" 2>&1 || { step "vote FAILED"; exit 1; }

step "build workspaces"
for spec in "vote:$WS_VOTE" "singles:$WS_SINGLE"; do
  kind=${spec%%:*}; ws=${spec#*:}
  [ -d "bench/workspaces/pages/$ws" ] && continue  # built before; judging below resumes it
  if [ "$kind" = vote ]; then extra=(--harness vote --samples 1); else extra=(--samples "$POOL"); fi
  python -I bench/build_workspace.py "${C[@]}" "${extra[@]}" --models "$MDIR" --per-question --name "$ws" \
    --judge "$JUDGE_A" --judge-effort medium >> "$LOG" 2>&1 || { step "build $ws FAILED"; exit 1; }
done

# one judge at a time: the RCP judge shares the 15/min budget with everything else on RCP
for ws in "$WS_VOTE" "$WS_SINGLE"; do
  step "judge $JUDGE_A: $ws"
  python -I bench/judge_workspace.py "bench/workspaces/pages/$ws" --workers 8 --per-minute 600 \
    > "bench/workspaces/pages/$ws/judge_qwen38.log" 2>&1
  tail -n 2 "bench/workspaces/pages/$ws/judge_qwen38.log" >> "$LOG"
  step "judge $JUDGE_B: $ws"
  OPENAI_MODEL="$JUDGE_B" OPENAI_REASONING_EFFORT=medium python -I bench/judge_workspace.py \
    "bench/workspaces/pages/$ws" --output-dir evals_gptoss --passes 5 > "bench/workspaces/pages/$ws/judge_gptoss.log" 2>&1
  tail -n 2 "bench/workspaces/pages/$ws/judge_gptoss.log" >> "$LOG"
done

step "compare"
python -I bench/compare_vote.py --vote-ws "$WS_VOTE" --harness vote --pool "$POOL" --base-ws "$WS_SINGLE" --subset-pools 3 \
  --results-dir "${COURSE}__${EXAM}__pages__${REF_TAG}__r-${RUN}" 2>&1 | tee -a "$LOG"
step "done"
