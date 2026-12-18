# LLM harnesses on ETH materials-science exams

How well do open-weight large language models (LLMs) solve real ETH Zurich exams from the Department of Materials
(D-MATL), and which **inference-time harnesses** improve their scores? This repository holds the benchmark pipeline,
the seven harnesses, an automated harness search, and the aggregate figures of our Data Science Lab project
(ETH Zurich, Fall 2026).

- **Benchmark:** six exams with official solutions from four courses (Mechanik, Thermal and Transport Properties,
  Physik I, Chemie II), 113 questions in German and English, many with figures.
- **Solving:** each model answers every question from its page images and text layer, three independent samples.
- **Grading:** an open-weight LLM judge (Qwen3.8-27B) grades each question with partial credit against a reference
  with marking criteria; gpt-oss-120b re-grades every answer as a second judge.

## Results

Mean % of points over the six exams (three samples per model; six for DeepSeek):

| Model | Qwen3.8 judge | gpt-oss judge |
|---|---:|---:|
| DeepSeek-V4.1-Flash | 90.2 | 84.9 |
| GLM-5.3-Flash | 88.3 | 83.9 |
| Qwen3.6-35B-A3B | 86.9 | 79.3 |
| Mistral-Small-3.2-24B | 59.5 | 51.5 |
| Gemma-4-31B | 50.0 | 43.3 |
| Apertus-v1.5-70B (text only) | 41.6 | 36.1 |

- The top three are tied within sample noise. The ranking holds under the second judge, on nine further courses with
  LLM-drafted keys, and on two multiple-choice exams scored by script.
- Strong models lose their points mainly to answers cut off while reasoning and to misread figures, not to arithmetic.
  On questions that need a figure, every model scores lower.
- Harnesses help only where their failure occurs. Re-asking cut-off answers and figure crops are nearly free and help
  the models that need them; retrieval helps on an exam that follows the lecture derivations; a stronger checker gains
  7–8 points at 7–17× the tokens. Voting and self-checking gain only by replacing cut-off answers, and cheatsheets and
  Python tools do not help.
- An automated harness search tuned on two exams did not carry over to four held-out exams.

![Each model under four evaluations](bench/results/figures/18_models_four_evaluations.png)

![Gain and token cost of the harnesses](bench/results/figures/11d_harnesses_representative.png)

All figures are in [`bench/results/figures/`](bench/results/figures/) (aggregate scores only).

## What is not in this repository

The exams, their official solutions, the answer keys and rubrics derived from them, the course materials, the model
answers and the grades are **not** published. The exams come from the exam collection of the D-MATL student
association ([exams.smw.ethz.ch](https://exams.smw.ethz.ch/)) and were used for evaluation only. To run the pipeline
you need your own exam PDFs and must build the reference keys with `bench/make_reference.py` (see below).

## Repository layout

| Path | What it holds |
|---|---|
| `bench/llm.py` | Shared client for an OpenAI-compatible endpoint; renders PDF pages to images plus text layer |
| `bench/make_reference.py` | Stage 1: a model turns an exam (and its official solution) into per-question references with marking criteria |
| `bench/solve.py` | Stage 2: tested models answer each question; `--harness` selects a harness |
| `bench/build_workspace.py`, `bench/judge_workspace.py` | Stage 3: anonymous, shuffled answer PDFs graded by the LLM judge |
| `bench/leaderboard.py`, `bench/aggregate.py`, `bench/report.py` | Score tables over models, exams and questions |
| `bench/run_six_exams.sh` | The whole six-exam benchmark for one model (solve, then judge) |
| `bench/vote.py`, `bench/verify.py` | Vote and verify harnesses over existing samples |
| `bench/sandbox.py`, `bench/sandbox_image/` | Python sandbox for the tools harness |
| `bench/perceive.py` | Figure crops and figure descriptions for the figure harness |
| `bench/ingest_materials.py`, `bench/retrieve.py`, `bench/transcribe_materials.py` | Course-material index, retrieval with a leakage guard, and transcription |
| `bench/meta_harness.py`, `bench/meta_eval.py`, `bench/meta/` | Automated harness search: candidates, search/held-out split, evaluation |
| `bench/mc_eval.py` | Multiple-choice track, scored by script |
| `bench/make_figures*.py`, `bench/make_poster_figures.py`, `bench/loss_breakdown.py` | Figures and the points-lost analysis |
| `command_line_scoring/` | The adapted exam-scoring toolkit used by the judge (own license, see below) |

## Setup

Python 3.10 or newer.

```bash
pip install -r command_line_scoring/requirements.txt   # openai, python-dotenv, pymupdf, ...
pip install numpy matplotlib                           # figures
```

Create `bench/.env` with the endpoint of an OpenAI-compatible model gateway:

```bash
OPENAI_BASE_URL=https://...
OPENAI_API_KEY=...
```

The model names in the examples are those of the Swiss AI / CSCS inference gateway we used; replace them with the
names your endpoint serves. The tools harness also needs Docker:

```bash
docker build -t bench-sandbox:1 bench/sandbox_image
```

Exams and course materials go in `data/<course>/exams/*.pdf` and `data/<course>/materials/**/*.pdf` (gitignored).

## Running the benchmark

Run every command from the repository root.

```bash
# 1. reference: per-question solution, final answer and marking criteria, based on the official solution
python -I bench/make_reference.py --pdf "data/<course>/exams/<exam>.pdf" --course "<course>" \
    --exam <exam>__official --model <reference model> --solutions-pdf "<official solution>.pdf"

# 2. solve: page images + text layer, 3 samples, 32k tokens, 30-minute limit per answer
python -I bench/solve.py --mode pages --all-items --course "<course>" --exam <exam> --ref-tag official \
    --models <model> --samples 3 --max-tokens 32000 --temperature 0.7 --answer-timeout 1800

# 3. judge: one request per question, Qwen3.8 judge
python -I bench/build_workspace.py --course "<course>" --exam <exam> --ref-tag official --per-question \
    --judge SwissAI-Research/Qwen/Qwen3.8-27B --judge-effort medium
python -I bench/judge_workspace.py "bench/workspaces/pages/<workspace>"

# 4. scores
python -I bench/leaderboard.py --pattern "*__official__*perq"
```

`bench/run_six_exams.sh solve|judge <model> <run tag> ...` runs steps 2 and 3 over all six exams.
Runs never overwrite each other: `--ref-tag`, `--run-tag` and `--harness` each write to their own folders.

## Harnesses

Each harness is added on its own to the plain model and graded like a plain run.

| Harness | What it does | How to run it |
|---|---|---|
| Figure | Adds zoomed crops of the question's figures, optionally with a description written first | `solve.py ... --harness figure [--figure-describer none\|self\|<model>]` |
| Budget | Re-asks an answer cut off at the token limit to commit to a final answer | `solve.py ... --harness budget` |
| Vote | Majority vote over 3–5 samples, compared by an extractor model | `vote.py --pool 5 ...` |
| Verify | A checker (the solver or a stronger model) picks the best of N answers | `verify.py --checker <model> ...` |
| Cheatsheet | A student's course summary before the exam pages | `solve.py ... --harness cheatsheet --cheatsheet <pdf>` |
| Tools | A sandboxed Python tool (numpy, scipy, sympy, pint) | `solve.py ... --harness tools` |
| RAG | The top-4 retrieved course pages, with the exam, its copies and old exams excluded | `ingest_materials.py --course "<course>"`, then `solve.py ... --harness rag --rag-exclude-exams` |
| Meta-harness | A coding agent writes harness programs, scored on two search exams and tested once on four held-out exams | `meta_eval.py bench/meta/candidates/<id>.py --split search` |

Grade a harness run with `build_workspace.py ... --harness <name>`.

## Authors

Vlad Ciuperceanu and Radu-Stefan Tipurita (ETH Zurich), supervised by Arnout Devos
(ETH AI Center). Data Science Lab, ETH Zurich, Fall 2026.

## License

The code is released under the [MIT License](LICENSE), except `command_line_scoring/`, the adapted exam-scoring
toolkit, which keeps its own license (`command_line_scoring/LICENSE`).
