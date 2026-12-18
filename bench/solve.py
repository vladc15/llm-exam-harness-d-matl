"""Solver run: each tested model answers each item (no rubric, no tools; --harness adds one, see docs/harness-roadmap.md).

Modes: `text` (default) sends only the extracted question text (+ formula sheet); `pages` sends the whole exam as page
images with the text layer and asks for one question (vision models only); results of pages mode go to `<course>__<exam>__pages`.

    python bench/solve.py --course Mechanik --exam FS2022 --models CSCS-Inference/swiss-ai/Apertus-v1.5-70B ... \
        --samples 3 [--items 1.d 1.e] [--all-items]

By default only the text-only baseline items (`text_only: true`) are run. Results go to
bench/results/<model>/<course>__<exam>/<item>__k<sample>.json and existing files are skipped (resumable).

Harnesses (docs/harness-roadmap.md); answers go to the same folder name plus `__h-<harness>`, so they never mix.
budget, cheatsheet and tools are described at their constants below.
- rag: --rag-k pages of the course materials, retrieved for each question (bench/retrieve.py, index built by
  bench/ingest_materials.py), go before the exam pages as text plus image. The retrieval is done once per question and
  cached (bench/materials_index/<course>/retrievals/), so every model and sample gets the same pages; each answer JSON
  lists them under `rag`. A leakage guard removes the exam itself and copies of it; --rag-exclude-exams also removes
  old exams of other years (answers then go to __h-rag-noexams).
- figure: zoomed crops of the figures on the question's pages, plus a structured text description of them written
  beforehand by a separate perception call (bench/perceive.py), go after the exam pages. --figure-describer self (the
  solver describes its own figures: __h-figure), MODEL (a stronger reader: __h-figure-<model>, a system result), or
  none (crops only: __h-figure-crops). Questions whose pages have no figure get the baseline prompt unchanged.
"""
import argparse
import concurrent.futures
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from functools import lru_cache

import pymupdf

from llm import BENCH_DIR, DATA_DIR, chat, render_pages, slug

SYSTEM = ("You are sitting a university exam in materials science at ETH Zurich. Answer the question below. "
          "Give concise reasoning and show your calculations, as the exam instructions ask, and state your final answer "
          "clearly at the end. Write mathematics in LaTeX.")


SYSTEM_PAGES = ("You are sitting a university exam in materials science at ETH Zurich. The exam pages you need are given as "
                "page images, each preceded by its embedded text layer (which loses symbols and figures; trust the images). "
                "Answer only the question you are asked to. Give concise reasoning and show your calculations, as the exam "
                "instructions ask, and state your final answer clearly at the end. Write mathematics in LaTeX. You cannot "
                "draw: where a question asks for a sketch or diagram, describe in words what it would show, giving every "
                "quantity, label and direction that would appear in it.")

RAG_NOTE = ("\n\nBefore the exam pages you also get a few pages of course material (student summaries, lecture notes, "
            "exercises), found automatically for this question. They may be incomplete, wrong or irrelevant: use them "
            "only where they help, and answer the exam question as asked.")

SKETCH_NOTE = ("You cannot draw here. Where the question asks you to sketch or show something graphically, answer in "
               "words and numbers instead: describe what the drawing would show, giving every quantity, label and "
               "direction that would appear in it.")


def build_prompt(item: dict, formula_sheet: str | None) -> str:
    parts = []
    if formula_sheet:
        parts.append("Formula sheet provided with the exam:\n\n" + formula_sheet.strip())
    if item["context"].strip():
        parts.append(item["context"].strip())
    parts.append(f"Question {item['id']} ({item['points']:g} points):\n{item['question'].strip()}")
    if item["answer_type"] == "sketch":
        parts.append(SKETCH_NOTE)
    return "\n\n---\n\n".join(parts)


@lru_cache(maxsize=None)
def exam_pages(pdf: str, dpi: int, pages: tuple) -> tuple:
    return tuple(render_pages(Path(pdf), dpi, set(pages)))


def build_pages_messages(item: dict, pdf: Path, dpi: int) -> tuple[list, str]:
    # Only the pages this question needs (+ formula sheet): with all pages of an exam some models (Gemma-4) degenerate
    # into repeated tokens; with the relevant pages they answer normally.
    pages = tuple(sorted(set(item["pages"]) | set(item["formula_pages"])))
    question = (f"Answer question {item['id']} ({item['points']:g} points) only. "
                f"For orientation, the question is: {item['question']}")
    content = [{"type": "text", "text": f"The exam pages relevant to this question (pages {', '.join(map(str, pages))}):"},
               *exam_pages(str(pdf), dpi, pages), {"type": "text", "text": question}]
    log = f"[pages mode] {pdf.name} pages {list(pages)} at {dpi} dpi with text layer; {question}"
    return [{"role": "system", "content": SYSTEM_PAGES}, {"role": "user", "content": content}], log


# --harness budget: a run cut off at max_tokens (Qwen3.6 on 3.b-3.d: 32,000 tokens of reasoning, empty answer) gets one
# more call that shows the model the start and end of its own working and asks it to commit to an answer. The token cap
# itself stays: answers that finished normally used up to 28k tokens, so a lower cap would cut off good answers.
RESCUE_HEAD, RESCUE_TAIL = 4000, 16000  # characters of the cut-off working shown back to the model
RESCUE_MAX_TOKENS = 8000
# With thinking left on, Qwen3.6 restarted its analysis in the rescue call and fell into the same loop (3.b, 3.c:
# rereading Figure 8 until the 8k budget ran out). Thinking off makes it write the answer directly. Honoured by Qwen3.6
# and DeepSeek-V4.1 on the gateway; GLM-5.3 ignores it; Gemma-4 and Mistral do not think by default.
RESCUE_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}
RESCUE = ("You ran out of space while working on question {qid}, before writing your answer. Your unfinished working "
          "began and ended as follows:\n\n<<<\n{working}\n>>>\n\nDo not restart the analysis and do not reason at "
          "length. Using that working, write your answer to question {qid} now: brief reasoning, the key calculations, "
          "and the final answer stated clearly at the end. If the working did not reach a result, finish it as "
          "directly as you can.")


# --harness cheatsheet: the pages of a course cheat sheet (bench/... or data/<course>/materials/<file>.pdf), as images
# plus text layer like the exam pages, go into the prompt before the exam pages
CHEATSHEET_INTRO = ("A cheat sheet for this course, written by a student, which you may use like a summary you brought "
                    "to the exam (pages {pages}):")

# --harness tools: the model may call run_python (bench/sandbox.py) up to MAX_TOOL_STEPS times, then must answer
MAX_TOOL_STEPS = 6
TOOL_TURN_MAX_TOKENS = 4000
# Output tokens are budgeted over the whole answer (all turns together get --max-tokens, like a plain answer): before,
# each turn got the full 32k, so a model looping on a figure could use several times that (DeepSeek on 3.b, 2026-10-28).
# FINAL_RESERVE is kept back for the final answer turn.
FINAL_RESERVE = 4000
TOOLS_NOTE = (" You have a tool, run_python, that runs a Python script (numpy, scipy, sympy, pint installed) and returns "
              "what it prints. Use it for calculations, algebra and unit checks where that helps. To run code you must "
              "call the tool: code written into your answer is not run, and you must never write down a script's "
              "output yourself. Your final answer must still be complete written text with your reasoning, as the "
              "exam asks; the grader sees only that text, not your tool calls.")
# Mistral-Small-3.2 with the long exam prompt wrote code into its answer and invented the output instead of calling
# the tool (2.c, 2026-10-28). --tools-force-first sets TOOLS_FIRST_CHOICE="required", which forces a real call on the
# first turn; later turns are free. Off by default: models that call the tool themselves (DeepSeek, Qwen3.6) do not
# need it, and a forced, token-capped turn could cut off a reasoning model mid-thought.
TOOLS_FIRST_CHOICE = None
TOOLS_FINAL = "Write your complete final answer now, without further tool calls."


def solve_with_tools(model, messages, temperature, max_tokens, effort):
    """Answer with run_python available. Returns (final response with summed usage and time, trajectory) or
    (None, error). The trajectory lists every script, its output and timing, for the answer JSON."""
    from sandbox import TOOL_SPEC, run_python  # imported here: only this harness needs the sandbox
    msgs, steps, total = list(messages), [], []
    texts, reasonings, dropped = [], [], 0  # the text of every kept turn: together they are the answer (see below)
    used = 0  # output tokens over all turns: the whole answer gets max_tokens, as a plain answer does
    for step in range(MAX_TOOL_STEPS + 1):
        left = max_tokens - used
        # last turn when the call limit is reached or the token budget is nearly gone (FINAL_RESERVE kept for it)
        final = step == MAX_TOOL_STEPS or left <= FINAL_RESERVE * 2
        if final:  # ask for the answer, tools still declared so the history renders
            msgs.append({"role": "user", "content": TOOLS_FINAL})
        choice = "none" if final else (TOOLS_FIRST_CHOICE if step == 0 else None)
        # a forced call ("required") gets TOOL_TURN_MAX_TOKENS: Mistral can otherwise write one script until max_tokens
        # (a 2-question smoke test ran 9 minutes, 2026-10-28). A free turn may be the answer itself, so it gets what is
        # left, minus a reserve for a final turn; the final turn gets everything left (at least FINAL_RESERVE).
        cap = (max(left, FINAL_RESERVE) if final else
               min(left - FINAL_RESERVE, TOOL_TURN_MAX_TOKENS) if choice == "required" else left - FINAL_RESERVE)
        res, err = call(model, msgs, temperature=temperature, max_tokens=cap, reasoning_effort=effort,
                        tools=[TOOL_SPEC], tool_choice=choice)
        if res is None:
            return None, err
        total.append(res)
        used += res["usage"]["output_tokens"]
        if choice == "required" and not res["tool_calls"]:
            # a forced turn without a call: Mistral then wrote its answer as text and padded it until the 4000-token
            # cap, and that cut-off text became the answer (9 of 63 answers, 2026-10-28). Drop the turn (its tokens
            # stay counted) and ask again with a free turn.
            dropped += 1
            continue
        texts.append(res.get("content") or "")
        reasonings.append(res.get("reasoning") or "")
        if not res["tool_calls"] or final:
            break
        # the history must stay valid: Mistral once returned a call with an empty name, and sending that back was
        # rejected with HTTP 400 (2026-10-28). Such a call is recorded as run_python and answered with an error below.
        msgs.append({"role": "assistant", "content": res["content"] or "",
                     "tool_calls": [{"id": c["id"], "type": "function",
                                     "function": {"name": "run_python", "arguments": c["arguments"] or "{}"}}
                                    for c in res["tool_calls"]]})
        for c in res["tool_calls"]:
            try:
                code = json.loads(c["arguments"])["code"]
            except Exception:
                code = None
            out = (run_python(code) if c["name"] == "run_python" and isinstance(code, str) else
                   {"output": "[invalid call: use run_python with a 'code' string]", "returncode": None, "seconds": 0})
            steps.append({"step": step, "code": code if code is not None else c["arguments"], **out})
            msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out["output"]})
    # the answer is the text of all kept turns, not only the last one: Mistral wrote its derivation next to the tool
    # call and only the result after it, so keeping the last turn alone left one-line answers that lost the method
    # points (median 530 characters against 2073 without tools; 40.7 -> 21.0 points, 2026-10-28). DeepSeek rewrote
    # the full solution in its last turn, so this changes little for it.
    res = {**res, "content": "\n\n".join(t.strip() for t in texts if t.strip()),
           "reasoning": "\n\n".join(r.strip() for r in reasonings if r.strip()),
           "usage": {u: sum(r["usage"][u] for r in total) for u in res["usage"]},
           "elapsed_seconds": round(sum(r["elapsed_seconds"] for r in total), 1)}
    return res, {"calls": steps, "model_turns": len(total), "hit_step_limit": len(total) > MAX_TOOL_STEPS,
                 "dropped_forced_turns": dropped, "turn_texts": texts, "output_tokens_used": used,
                 "token_budget": max_tokens}


# --harness rag: retrieved course-material pages go before the exam pages (bench/retrieve.py, docs/h-rag-results.md)
def rag_hits(course: str, cache: Path, item: dict, pdf: Path | None, k: int, exclude_exams: bool) -> list[dict]:
    """Retrieved material pages for one question, cached per question so all models and samples get the same ones."""
    import os
    import retrieve  # numpy and the index are only needed for this harness

    def read() -> dict:  # several processes may share the cache (two meta candidates at once): retry a torn read
        for attempt in range(10):
            try:
                return json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
            except json.JSONDecodeError:
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"unreadable retrieval cache {cache}")

    done = read()
    if item["id"] not in done:
        query = f"{item.get('context', '')}\n{item['question']}".strip()
        if pdf is not None:  # the question's own exam pages say more than the one-line question from the index
            with pymupdf.open(pdf) as doc:
                query += "\n" + "\n".join(doc[n - 1].get_text() for n in item["pages"] if n <= len(doc))
        hits = retrieve.retrieve(course, query, pdf, k=k, exclude_exams=exclude_exams, guard=pdf is not None)
        done = read()  # keep what other processes added meanwhile; retrieval is deterministic, so either copy is fine
        done.setdefault(item["id"], hits)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(done, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, cache)  # atomic: readers see the old or the new file, never half of one
    return done[item["id"]]


def add_rag(messages: list, prompt_log: str, hits: list[dict], dpi: int) -> tuple[list, str]:
    import retrieve
    parts = [{"type": "text", "text": f"Course material found for this question ({len(hits)} pages):"}]
    for h in hits:
        parts += retrieve.material_parts(h, dpi)
    user = messages[1]["content"]
    user = parts + (user if isinstance(user, list) else [{"type": "text", "text": user}])
    log = prompt_log + "; rag: " + ", ".join(f"{Path(h['file']).name} p{h['page']} ({h['score']:.3f})" for h in hits)
    return [{**messages[0], "content": messages[0]["content"] + RAG_NOTE}, {"role": "user", "content": user}], log


# --harness figure: crops and the cached description of every figure page of the question (bench/perceive.py)
FIGURE_NOTE = ("\n\nAfter the exam pages you also get zoomed views of the figures and a written description of them, "
               "made by a separate reading step that did not see the question. Use the description to read the "
               "figures carefully, but it may contain errors: where it clearly contradicts the image, trust the image.")
# Kimi writes the answer keys and Qwen3.8 judges (llm.check_roles): neither may shape an answer as describer
FIGURE_RESERVED = ("Kimi", "Qwen3.8")


def figure_pages(pdf: Path, pages) -> list[int]:
    import perceive
    with pymupdf.open(pdf) as doc:
        return [p for p in pages if p <= len(doc) and perceive.figure_rects(doc[p - 1])]


def add_figure(messages: list, prompt_log: str, pdf: Path, pages: list[int], descs: dict) -> tuple[list, str, list]:
    """Insert crops and descriptions before the final question line. descs: page -> perceive.describe record, or {} for
    crops only. Returns messages, prompt log, and the provenance stored in the answer JSON."""
    import perceive
    parts, info = [{"type": "text", "text": "Zoomed views of the figures on these pages:"}], []
    for p in pages:
        parts += perceive.crop_parts(pdf, p)
    for p in pages:
        if p in descs:
            parts.append({"type": "text", "text": f"Description of the figures on page {p}, from the reading step:\n\n"
                                                  f"{descs[p]['text']}"})
    for p in pages:
        d = descs.get(p, {})
        info.append({"page": p, "describer": d.get("describer"), "description_usage": d.get("usage"),
                     "description_chars": len(d.get("text", ""))})
    user = messages[1]["content"]
    user = [*user[:-1], *parts, user[-1]]
    who = {d["describer"].split("/")[-1] for d in descs.values()}
    log = prompt_log + f"; figure: crops of pages {pages}" + (f", described by {', '.join(sorted(who))}" if who else "")
    return [{**messages[0], "content": messages[0]["content"] + FIGURE_NOTE}, {"role": "user", "content": user}], log, info


# --answer-timeout: one answer, with all its calls (tool turns, rescue, retries), gets at most ANSWER_TIMEOUT seconds.
# After that it is recorded as unsolved (finish_reason "timeout", empty content, graded as no answer). DeepSeek spent
# up to 30+ minutes on one Figure 8 answer on 2026-10-28; a student does not get unlimited time either, and other
# models answer in seconds. The deadline is per worker thread (a worker handles one answer at a time).
ANSWER_TIMEOUT = 1800
TIMEOUT = "timeout"  # the error value call() returns when the deadline has passed
_deadline = threading.local()
_requests = ThreadPoolExecutor(32)  # runs the requests so a late one can be abandoned at the deadline


def call(model, messages, **kw):
    """One request with retries on errors. Under an answer deadline, returns (None, TIMEOUT) once it has passed: the
    request is abandoned (its HTTP connection ends by itself shortly after) and never retried."""
    for attempt in range(3):
        left = None if getattr(_deadline, "t", None) is None else _deadline.t - time.time()
        if left is not None and left <= 0:
            return None, TIMEOUT
        try:
            if left is None:
                return chat(model, messages, **kw), None
            # no retry inside the client: when the deadline passes this request is abandoned, and a client retry
            # would send it again in the background, keeping the process alive up to another deadline after the
            # last answer (seen 2026-11-09). Errors before the deadline are still retried by this loop.
            future = _requests.submit(chat, model, messages, **{**kw, "timeout": left + 60, "max_retries": 0})
            return future.result(timeout=left), None
        except concurrent.futures.TimeoutError:
            return None, TIMEOUT
        except Exception as e:  # network / 5xx: retry, then record the failure instead of crashing the sweep
            err = f"{type(e).__name__}: {str(e)[:300]}"
            pause = 30 * (attempt + 1)  # 429s ask for ~60 s
            if left is not None and pause >= left:
                return None, TIMEOUT
            time.sleep(pause)
    return None, err


def rescue_messages(messages: list, item: dict, first: dict) -> tuple[list, str]:
    working = (first["reasoning"] + "\n" + first["content"]).strip()
    if len(working) > RESCUE_HEAD + RESCUE_TAIL:
        working = working[:RESCUE_HEAD] + "\n[... middle of the working omitted ...]\n" + working[-RESCUE_TAIL:]
    text = RESCUE.format(qid=item["id"], working=working)
    # appended to the same user turn: some chat templates (Mistral) reject two user messages in a row
    user = messages[-1]["content"]
    user = [*user, {"type": "text", "text": text}] if isinstance(user, list) else user + "\n\n---\n\n" + text
    return [*messages[:-1], {"role": "user", "content": user}], text


def run_one(model, item, sample, out_path, messages, prompt_log, temperature, max_tokens, effort, harness,
            extra=None):
    # the first call is cached beside the answer (not *.json, so build_workspace.py ignores it): a failed rescue is
    # retried on the next run without repeating up to 32k tokens of reasoning
    partial = out_path.with_suffix(".partial")
    _deadline.t = time.time() + ANSWER_TIMEOUT if ANSWER_TIMEOUT else None
    try:
        return _run_one(model, item, sample, out_path, partial, messages, prompt_log, temperature, max_tokens, effort,
                        harness, extra)
    finally:
        _deadline.t = None


def write_unsolved(model, item, sample, out_path, messages, prompt_log, harness) -> str:
    """No answer within ANSWER_TIMEOUT: record it so it is graded as no answer (and not asked again on a rerun)."""
    rec = {"item_id": item["id"], "sample": sample, "harness": harness, "system": messages[0]["content"],
           "prompt": prompt_log, "model": model, "content": "", "reasoning": "", "finish_reason": TIMEOUT,
           "usage": {"input_tokens": 0, "output_tokens": 0}, "elapsed_seconds": ANSWER_TIMEOUT,
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "note": f"no answer within {ANSWER_TIMEOUT} s (--answer-timeout): counted as unsolved; token use unknown"}
    out_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    out_path.with_suffix(".partial").unlink(missing_ok=True)
    return f"ok {model.split('/')[-1]} {item['id']} k{sample}  !! no answer within {ANSWER_TIMEOUT} s: unsolved"


def _run_one(model, item, sample, out_path, partial, messages, prompt_log, temperature, max_tokens, effort, harness,
             extra=None):
    unsolved = lambda: write_unsolved(model, item, sample, out_path, messages, prompt_log, harness)
    extra = dict(extra or {})  # rag: the retrieved pages, stored in the answer JSON
    if harness == "tools":
        res, traj = solve_with_tools(model, messages, temperature, max_tokens, effort)
        if res is None:
            return unsolved() if traj == TIMEOUT else f"FAILED {out_path.name}: {traj}"
        extra = {"tools": traj}
    elif partial.exists():
        res = json.loads(partial.read_text(encoding="utf-8"))
    else:
        res, err = call(model, messages, temperature=temperature, max_tokens=max_tokens, reasoning_effort=effort)
        if res is None:
            return unsolved() if err == TIMEOUT else f"FAILED {out_path.name}: {err}"
    if harness == "budget" and res["finish_reason"] == "length":
        partial.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        msgs, text = rescue_messages(messages, item, res)
        second, err = call(model, msgs, temperature=temperature, max_tokens=RESCUE_MAX_TOKENS, reasoning_effort=effort,
                           extra_body=RESCUE_EXTRA_BODY)
        if second is None:
            if err == TIMEOUT:
                return unsolved()
            return f"FAILED rescue {out_path.name}: {err} (first call kept in {partial.name})"
        first = res
        res = {**second,
               "usage": {k: first["usage"][k] + second["usage"][k] for k in second["usage"]},
               "elapsed_seconds": round(first["elapsed_seconds"] + second["elapsed_seconds"], 1)}
        extra = {"rescue": {"prompt": text, "first_call": first,
                            "second_call": {k: second[k] for k in ("usage", "elapsed_seconds", "settings")}}}
    rec = {"item_id": item["id"], "sample": sample, "harness": harness, "system": messages[0]["content"],
           "prompt": prompt_log, **res, **extra}
    out_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    partial.unlink(missing_ok=True)
    flag = "" if (res["finish_reason"] == "stop" and res["content"].strip()) else f"  !! finish={res['finish_reason']} empty={not res['content'].strip()}"
    flag += "  (rescued)" if "rescue" in extra else ""
    flag += f"  ({len(extra['tools']['calls'])} tool calls)" if "tools" in extra else ""
    return f"ok {model.split('/')[-1]} {item['id']} k{sample} {res['usage']['output_tokens']}tok {res['elapsed_seconds']}s{flag}"


def reusable(baseline: Path, messages: list, prompt_log: str, settings: dict) -> dict | None:
    """A baseline answer that finished normally under the same prompt and settings: the budget harness would have
    produced it unchanged, so it is copied instead of paid for again."""
    if not baseline.exists():
        return None
    r = json.loads(baseline.read_text(encoding="utf-8"))
    same = (r["system"] == messages[0]["content"] and r["prompt"] == prompt_log
            and all((r.get("settings") or {}).get(k) == v for k, v in settings.items()))  # unsolved stubs have none
    return r if same and r["finish_reason"] == "stop" and r["content"].strip() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--items", nargs="*", help="only these item ids")
    ap.add_argument("--all-items", action="store_true", help="include figure/sketch items (default: text_only only)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-formula-sheet", action="store_true")
    ap.add_argument("--mode", choices=["text", "pages"], default="text",
                    help="text: extracted question text only; pages: the whole exam as page images + text layer (vision models)")
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--ref-tag", help="pages mode: take the questions from reference_llm/<course>/<exam>__<tag>.json; "
                                      "answers then go to <course>__<exam>__pages__<tag> so references never mix")
    ap.add_argument("--run-tag", help="write/read samples in a separate results dir <...>__r-<tag>, so a fresh set of samples is never mixed with older ones (Gemma-4 changed behaviour between runs, docs/harness-experiments.md 3.4)")
    ap.add_argument("--harness", choices=["none", "budget", "cheatsheet", "tools", "rag", "figure"], default="none",
                    help="budget: rescue answers cut off at --max-tokens; cheatsheet: --cheatsheet pages go into the "
                         "prompt; tools: run_python in a sandbox; rag: retrieved course material (bench/retrieve.py); "
                         "figure: figure crops and descriptions (bench/perceive.py) "
                         "(docs/harness-roadmap.md). Answers go to <results dir>__h-<harness>")
    ap.add_argument("--figure-describer", default="self",
                    help="with --harness figure: self (each solver describes its own figures), none (crops only), or "
                         "a model id that describes the figures for every solver")
    ap.add_argument("--rag-k", type=int, default=4, help="with --harness rag: material pages per question")
    ap.add_argument("--rag-exclude-exams", action="store_true",
                    help="with --harness rag: also leave out old exams of other years (folder suffix __h-rag-noexams)")
    ap.add_argument("--cheatsheet", type=Path, help="with --harness cheatsheet: the cheat sheet PDF (pages mode only)")
    ap.add_argument("--cheatsheet-text-layer", choices=["on", "off"], default="on",
                    help="for a PDF cheat sheet: send its embedded text layer with the page images (on) or the images "
                         "only (off). Exact for LaTeX sheets; on handwritten notes it is the note app's handwriting "
                         "recognition, good for words but garbled formulas (docs/harness-experiments.md, 7.1)")
    ap.add_argument("--answer-timeout", type=int, default=1800,
                    help="seconds one answer may take, all its calls together; after that it is recorded as unsolved "
                         "(finish_reason timeout, graded as no answer). 0 = no limit. Compare runs only with the same value")
    ap.add_argument("--tools-force-first", action="store_true",
                    help="with --harness tools: force a real tool call on the first turn (for Mistral, which otherwise "
                         "writes code into its answer and invents the output)")
    ap.add_argument("--reuse-baseline", action="store_true",
                    help="with --harness: copy baseline answers that finished normally under the same prompt and "
                         "settings instead of asking again (recorded as reused_from)")
    ap.add_argument("--harness-file", type=Path,
                    help="a meta-harness candidate (bench/meta/candidates/<id>.py, see bench/meta_harness.py) instead "
                         "of --harness; pages mode only. Answers go to <results dir>__h-meta-<id>")
    args = ap.parse_args()
    global TOOLS_FIRST_CHOICE, ANSWER_TIMEOUT
    TOOLS_FIRST_CHOICE = "required" if args.tools_force_first else None
    ANSWER_TIMEOUT = args.answer_timeout or None
    if args.harness == "rag" and args.mode != "pages":
        raise SystemExit("--harness rag needs --mode pages: the leakage guard compares materials with the exam PDF")
    if args.harness == "tools":  # fail before any request rather than hand the model sandbox errors as script output
        from sandbox import self_test
        try:
            self_test()
        except RuntimeError as e:
            raise SystemExit(str(e))

    if args.harness == "figure":
        if args.mode != "pages":
            raise SystemExit("--harness figure needs --mode pages: the crops come from the exam PDF")
        if any(r.lower() in args.figure_describer.lower() for r in FIGURE_RESERVED):
            raise SystemExit(f"--figure-describer {args.figure_describer}: reserved as reference or judge model")

    tag = f"__{args.ref_tag}" if args.ref_tag else ""
    hname = "rag-noexams" if args.harness == "rag" and args.rag_exclude_exams else args.harness
    if args.harness == "figure" and args.figure_describer != "self":
        hname = "figure-crops" if args.figure_describer == "none" else f"figure-{slug(args.figure_describer.split('/')[-1])}"
    h = f"__h-{hname}" if args.harness != "none" else ""
    meta = None
    if args.harness_file:
        if args.harness != "none" or args.mode != "pages":
            raise SystemExit("--harness-file replaces --harness and needs --mode pages")
        sys.modules.setdefault("solve", sys.modules[__name__])  # one copy of this module's globals (deadline, timeout)
        import meta_harness
        meta = meta_harness.load(args.harness_file)
        h = f"__h-meta-{args.harness_file.stem}"
    run =f"__r-{args.run_tag}" if args.run_tag else ""
    settings = {"max_tokens": args.max_tokens, "temperature": args.temperature,
                "reasoning_effort": args.reasoning_effort}
    items_dir = BENCH_DIR / "items" / args.course / args.exam
    if args.mode == "pages":  # questions come from the LLM reference (stage 1), so any exam works without extraction
        ref = json.loads((BENCH_DIR / "reference_llm" / args.course / f"{args.exam}{tag}.json").read_text(encoding="utf-8"))
        pdf = Path(ref["source_pdf"]) if Path(ref["source_pdf"]).is_absolute() else BENCH_DIR.parent / ref["source_pdf"]
        items = [{**it, "pdf": pdf, "formula_pages": ref.get("formula_pages", [])} for it in ref["items"]]
    else:
        items = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(items_dir.glob("item_*.json"))]
    if args.items:
        items = [i for i in items if i["id"] in args.items]
    elif not args.all_items and args.mode == "text":
        items = [i for i in items if i.get("text_only")]
    sheet_path = items_dir / "formula_sheet.md"
    sheet = sheet_path.read_text(encoding="utf-8") if sheet_path.exists() and not args.no_formula_sheet else None
    if args.harness == "cheatsheet":
        if args.mode != "pages" or not args.cheatsheet or not args.cheatsheet.exists():
            raise SystemExit("--harness cheatsheet needs --mode pages and an existing --cheatsheet PDF or .md file")
        if args.cheatsheet.suffix.lower() == ".pdf":  # page images plus (optionally) text layer, like the exam pages
            cheat_parts = render_pages(args.cheatsheet, args.dpi)
            if args.cheatsheet_text_layer == "off":  # render_pages labels each page's text "[Page N embedded text layer]"
                cheat_parts = [p for p in cheat_parts
                               if not (p["type"] == "text" and "embedded text layer]" in p["text"].split("\n", 1)[0])]
            cheat_pages = sum(1 for p in cheat_parts if p["type"] == "image_url")
        else:  # a transcription (bench/transcribe_materials.py): the text only, for handwritten notes
            text = args.cheatsheet.read_text(encoding="utf-8")
            cheat_parts = [{"type": "text", "text": text}]
            cheat_pages = max(1, text.count("\n## Page "))

    fig_pages, descs = {}, {}  # item id -> its pages with figures; (describer, page) -> perceive.describe record
    if args.harness == "figure":
        import perceive
        fig_pages = {it["id"]: figure_pages(it["pdf"], it["pages"]) for it in items}
        need = sorted({p for ps in fig_pages.values() for p in ps})
        describers = {"none": [], "self": args.models}.get(args.figure_describer, [args.figure_describer])
        todo = [(d, p) for d in describers for p in need]
        pdf = items[0]["pdf"]
        print(f"figure pages {need}; {len(todo)} page descriptions (cached ones are not asked again)")
        with ThreadPoolExecutor(args.workers) as ex:
            recs = ex.map(lambda dp: perceive.describe(dp[0], pdf, dp[1], render_pages(pdf, args.dpi, {dp[1]}), call), todo)
            for (d, p), rec in zip(todo, recs):
                descs[(d, p)] = rec
                print(f"  described p{p} by {d.split('/')[-1]}: {len(rec['text'])} chars"
                      + ("" if rec["text"] else f"  !! no description ({rec.get('error') or rec.get('finish_reason')})"),
                      flush=True)

    jobs, reused = [], 0
    for model in args.models:
        base_dir = BENCH_DIR / "results" / slug(model) / f"{args.course}__{args.exam}{'__pages' + tag if args.mode == 'pages' else ''}{run}"
        out_dir = base_dir.with_name(base_dir.name + h)
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in items:
            if meta:  # the candidate builds its own prompt inside the worker
                for k in range(1, args.samples + 1):
                    path = out_dir / f"{re.sub(r'[^0-9A-Za-z]+', '_', item['id'])}__k{k}.json"
                    if not path.exists():
                        jobs.append(lambda model=model, item=item, k=k, path=path: meta_harness.run_meta(
                            meta, args.harness_file.stem, model, item, k, path, args.course, args.exam, args.ref_tag,
                            args.dpi, args.temperature, args.max_tokens, args.reasoning_effort))
                continue
            if args.mode == "pages":
                messages, prompt_log = build_pages_messages(item, item["pdf"], args.dpi)
                if args.harness == "cheatsheet":  # the cheat sheet goes first, then the exam pages as usual
                    intro = CHEATSHEET_INTRO.format(pages=f"1-{cheat_pages}")
                    messages[1]["content"] = [{"type": "text", "text": intro}, *cheat_parts, *messages[1]["content"]]
                    prompt_log = (f"[cheat sheet {args.cheatsheet.name}, {cheat_pages} pages, "
                                  f"{'at ' + str(args.dpi) + ' dpi, text layer ' + args.cheatsheet_text_layer if args.cheatsheet.suffix.lower() == '.pdf' else 'transcription'}] {prompt_log}")
                if args.harness == "tools":
                    messages[0] = {"role": "system", "content": messages[0]["content"] + TOOLS_NOTE}
            else:
                prompt_log = build_prompt(item, sheet)
                messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt_log}]
            extra = None
            if args.harness == "rag":
                cache = (BENCH_DIR / "materials_index" / args.course / "retrievals"
                         / f"{args.exam}{tag}__k{args.rag_k}{'__noexams' if args.rag_exclude_exams else ''}.json")
                hits = rag_hits(args.course, cache, item, item.get("pdf"), args.rag_k, args.rag_exclude_exams)
                messages, prompt_log = add_rag(messages, prompt_log, hits, args.dpi)
                extra = {"rag": [{f: hit[f] for f in ("file", "page", "source", "score")} for hit in hits]}
            if fig_pages.get(item["id"]):
                ps = fig_pages[item["id"]]
                who = model if args.figure_describer == "self" else args.figure_describer
                d = {} if args.figure_describer == "none" else {p: descs[(who, p)] for p in ps}
                if any(not r["text"] for r in d.values()):  # never answer without the description: rerun fills it in
                    print(f"skipped {model.split('/')[-1]} {item['id']}: no figure description yet")
                    continue
                messages, prompt_log, info = add_figure(messages, prompt_log, item["pdf"], ps, d)
                extra = {**(extra or {}), "figure": info}
            for k in range(1, args.samples + 1):
                path = out_dir / f"{re.sub(r'[^0-9A-Za-z]+', '_', item['id'])}__k{k}.json"
                if path.exists():
                    continue
                if h and args.reuse_baseline and (r := reusable(base_dir / path.name, messages, prompt_log, settings)):
                    r = {**r, "harness": args.harness, "reused_from": str((base_dir / path.name).relative_to(BENCH_DIR))}
                    path.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
                    reused += 1
                    continue
                jobs.append((model, item, k, path, messages, prompt_log, args.temperature, args.max_tokens,
                             args.reasoning_effort, args.harness, extra))
    print(f"{len(items)} items {[i['id'] for i in items]}; {reused} baseline answers reused; {len(jobs)} requests to run")
    with ThreadPoolExecutor(args.workers) as ex:
        for line in ex.map(lambda j: j() if callable(j) else run_one(*j), jobs):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
