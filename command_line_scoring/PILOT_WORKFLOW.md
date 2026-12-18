# Live pilot workflow (personal notes)

Not part of the toolkit's official docs/ narrative set — just a saved runbook for
running a first live scoring pilot against a real model provider, written while
testing against Azure OpenAI. Adapt the provider-specific bits (step 2) for other
providers; everything else is generic.

## Why a fresh workspace

Reuse the synthetic rubric/PDFs from `examples/minimal_exam`, but copy them into
a **fresh workspace** first — not `examples/minimal_exam` itself (the test suite
depends on it staying pristine/byte-identical) and not `demo_workspace` (already
has fake fixtures copied into `evals` that would conflict with real results).
This only costs one or two small API calls to see a real model actually read the
rubric and a scanned PDF and apply it.

`score_exams.py`'s live mode needs `fcntl`, so run all of this from WSL/Linux/macOS,
not native Windows.

## 1. Create a clean workspace from the synthetic fixtures

```bash
cd /intended-path
mkdir -p workspaces/azure_pilot
cp -r examples/minimal_exam/Rubrics examples/minimal_exam/RawExams examples/minimal_exam/Prompts workspaces/azure_pilot/
cp examples/minimal_exam/exam_config.json examples/minimal_exam/rubric_manifest.json workspaces/azure_pilot/
rm workspaces/azure_pilot/Prompts/prompt.txt   # force a clean regeneration, don't trust the copied one
```

## 2. Add real credentials

```bash
cp .env.example workspaces/azure_pilot/.env
```

Edit `workspaces/azure_pilot/.env` and fill in real values. For Azure:

```dotenv
SCORING_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://YOUR-RESOURCE.openai.azure.com/
AZURE_OPENAI_API_KEY=<your real key>
AZURE_OPENAI_DEPLOYMENT=<your deployed model name, e.g. gpt-4o or gpt-4.1>
```

The deployment/model must support **PDF/vision input + structured JSON output**
via the OpenAI **Responses API** (`POST /v1/responses`) — `score_exams.py` only
ever calls `client.responses.create(...)`, never chat completions. Confirm the
provider actually implements that endpoint, not just `/v1/chat/completions`,
before relying on it (self-hosted/third-party OpenAI-compatible gateways — e.g.
vLLM-based ones — often only implement chat completions, which this toolkit
cannot use as written).

For an OpenAI-compatible endpoint instead of Azure:

```dotenv
SCORING_PROVIDER=openai
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://your-gateway/v1
OPENAI_MODEL=<exact model id from that gateway's /v1/models>
OPENAI_REASONING_EFFORT=
SCORING_PDF_DETAIL=
SCORING_PDF_TRANSPORT=inline   # if the gateway has no Files API (/v1/files)
```

Leave `OPENAI_REASONING_EFFORT` / `SCORING_PDF_DETAIL` blank unless you've
confirmed the gateway understands those OpenAI-specific request fields — blank
omits them from the request entirely.

`SCORING_PDF_TRANSPORT=inline` only removes the need for `/v1/files`. It does
not help if the gateway rejects `input_file` content parts altogether (see the
CSCS section below).

Credentials exported in the shell **override** `.env` (`load_dotenv(override=False)`).
If you get an unexpected "invalid API key", run
`env | grep -E '^(OPENAI|AZURE_OPENAI|SCORING)_'` and `unset` any stale values.

## 3. Regenerate the prompt and validate everything locally (no network, no cost)

```bash
python prepare_exam.py --config workspaces/azure_pilot/exam_config.json
python score_exams.py --config workspaces/azure_pilot/exam_config.json --check
```

## 4. Approve for scoring

Edit `workspaces/azure_pilot/exam_config.json`, flip:

```json
"approved_for_scoring": true
```

This flag is the explicit "yes, call a real model" gate — it stays `false`
until deliberately set.

## 5. Pilot exactly one exam (real money, real API call)

```bash
python score_exams.py --config workspaces/azure_pilot/exam_config.json --exam Exam001.pdf
```

## 6. Inspect the result before scoring the second one

```bash
cat workspaces/azure_pilot/evals/Exam001.json
```

Compare it against `examples/minimal_exam/synthetic_evals/Exam001.json` — the
hand-authored fixture — to see how close a real model gets on the exact same
rubric/PDF the fixture was written to simulate.

## 7. If that looks right, score the second one and compile

```bash
python score_exams.py --config workspaces/azure_pilot/exam_config.json --exam Exam002.pdf
python compile_ai_grades.py --config workspaces/azure_pilot/exam_config.json --require-complete
```

`Exam002` is the one with a deliberately ambiguous MC answer in the synthetic
fixture — worth watching whether a real model also flags it for human review
the way the fixture did, or scores it differently.

## Provider compatibility checklist (established before relying on any new endpoint)

Confirm all of these on a candidate provider/model before wiring up `.env` for
a real exam:

1. Implements `POST /v1/responses` (not just `/v1/chat/completions`).
2. The specific model accepts PDF/image input (`input_file` content parts),
   not just text.
3. Supports strict `json_schema` structured output
   (`text.format = {"type": "json_schema", "strict": true, ...}`).
4. Has a Files API (`/v1/files`) for uploads, or needs
   `SCORING_PDF_TRANSPORT=inline` to embed PDF bytes directly in the request.

If (1) fails, nothing in `.env` can fix it — the toolkit has no chat-completions
code path. If (2) fails, even a working Responses endpoint can't read scanned
handwriting through that model.

Note that (1) can hold for some models on a gateway and not others, and that
(1) passing does not imply (2): test per model, with `input_file`, not just
`GET /v1/models` or a chat completion.

## CSCS Swiss AI gateway (tested; does NOT work with the scorer as written)

Findings from a pilot against `https://api.swissai.svc.cscs.ch/v1`:

- **Base URL:** `OPENAI_BASE_URL=https://api.swissai.svc.cscs.ch/v1`. The same key
  gives 401/403 on `https://api.inference.cscs.ch/v1`, which looks like a bad key
  but is the wrong host.
- **Model ids** are prefixed and change over time; copy them from
  `GET /v1/models` (e.g. `CSCS-Inference/google/gemma-4-31B-it`,
  `RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506`). Ids shown in the
  CSCS docs examples (`swiss-ai/Apertus-8B-Instruct-2509`) were not in the list.
- **`/v1/files` returns 404** for every model tried.
- **`/v1/responses`** exists for `SwissAI-Research/*`, `CSCS-Inference/*` and
  `rwindesheim/*` models, but returns 404 for all `RCP-AIaaS/*` models.
- **`input_file` is rejected on every model tried** (501 "Unknown part type" or
  400 "Unsupported chat content part type"), so `SCORING_PDF_TRANSPORT=inline`
  does not help. No model on this gateway accepts PDFs.
- **`/v1/chat/completions` accepts images.** `gemma-4-31B-it` and
  `Mistral-Small-3.2-24B-Instruct-2506` correctly read text from a test image.
  The Qwen3.5/3.6 models returned empty content with a small token cap
  (probably reasoning tokens); not confirmed either way. Text-only models
  (e.g. Qwen3-8B) cannot read scanned exams.
- **Workaround, not implemented in the toolkit:** render each PDF page to PNG
  and send it as `image_url` parts to `/v1/chat/completions` with a vision
  model, keeping `validate_result` and the provenance logic unchanged. A draft
  was written and reverted; it was never run against the gateway.
- Until then, use Azure OpenAI or direct OpenAI for live scoring.
