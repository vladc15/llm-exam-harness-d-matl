#!/usr/bin/env bash
# Independent answer keys (no solution given) for materials-course exams that have no official solution. They are the
# cross-check for the Claude-drafted synthetic keys (reference_llm/<course>/<exam>__synthetic.json), not keys of record.
#
#   MODEL=<gateway model> TAG=<short tag> bench/run_crosscheck_refs.sh [list file]
#
# The list file has one exam per line: <course>|<exam PDF under data/<course>/exams/>|<exam id>. Default list: one exam
# per materials course (2026-12-09). Defaults: MODEL Qwen3.5-397B, TAG qwen35 (Kimi-K2.7 answered 503 "No provider
# found" that day; Qwen3.5-397B is the strongest image reader that is neither a tested model nor a judge).
# Run from the repo root in WSL with the dslab env active; resumable (per-question cache).
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-RCP-AIaaS/Qwen/Qwen3.5-397B-A17B}
TAG=${TAG:-qwen35}
LIST=${1:-}
log="bench/results/crosscheck_refs_${TAG}.log"
default_list() {
  cat <<'EOF'
Thermal and Transport Properties|TTP_ExamFS2026.pdf|TTP_2026FS
Size Effects in Materials|Size Effects in Materials Size Effects FS 19.pdf|SizeEffects_FS2019
Materials Synthesis I|Materials Synthesis I PR_MatSynth1Part1_21HS.pdf|MatSynth_I_2021HS
Simulationstechniken in der Materialwissenschaft|Simulationstechniken in der Materialwissenschaft Exam HS2020 (MATLAB).pdf|SimTech_2020HS
Quantenmechanik und Festkoerperphysik II|Quantenmechanik und Festkörperphysik II Probeprüfung_SST.pdf|QMFKP_II_Probe
Materials Processing|Materials Processing FS 2024 Mock Exam.pdf|MatProc_FS2024mock
Materials Characterization I|Materials Characterization I MatChar Exam HS 2021.pdf|MatChar_I_2021HS
Materials Characterization II|Materials Characterization II FS2022.pdf|MatChar_II_2022FS
Materials Synthesis II|Materials Synthesis II MatSynth II FS2022.pdf|MatSynth_II_2022FS
EOF
}
{ if [ -n "$LIST" ]; then cat "$LIST"; else default_list; fi; } | while IFS='|' read -r course pdf exam; do
  [ -z "$course" ] && continue
  for pass in 1 2; do
    echo "== $(date -Is) $course / $exam pass $pass ($MODEL)" | tee -a "$log"
    python -I bench/make_reference.py --pdf "data/$course/exams/$pdf" --course "$course" --exam "${exam}__${TAG}" \
      --model "$MODEL" --workers 2 --timeout 600 --retry-failed >> "$log" 2>&1 < /dev/null
  done
done
echo "== $(date -Is) done" | tee -a "$log"
