"""Meta-harness: harnesses written as single Python files and searched over (arXiv 2603.28052, docs/meta-harness.md).

A candidate is bench/meta/candidates/<id>.py with one function

    def solve(ctx) -> dict | None

that answers one question for one model and sample. It builds messages from the building blocks on `ctx` (the
baseline exam-pages prompt, retrieved course material, figure crops, a rescue call, ...) and returns the result of its
final `ctx.call`, possibly edited. It may call the model several times (draft, check, vote); every call is logged in
the answer JSON under `meta.calls` with its full output, so the proposer can read what happened. Returning None means
no answer (the request failed or timed out).

`solve.py --harness-file bench/meta/candidates/<id>.py` runs a candidate like any other harness; answers go to
`<results dir>__h-meta-<id>`. bench/meta_eval.py runs, judges and scores one candidate on a split.

The candidate sees the question as the student does: id, points, question text, context, pages and answer type.
The reference solution, final answer and rubric of the answer key are removed before `solve` is called.
"""
import importlib.util
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import solve as S
from llm import BENCH_DIR

VISIBLE = ("id", "points", "question", "context", "pages", "answer_type")  # what a student sees
_rag_lock = threading.Lock()  # retrieval cache file: one writer at a time inside this process


def load(path: Path):
    spec = importlib.util.spec_from_file_location(f"meta_candidate_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not callable(getattr(mod, "solve", None)):
        raise SystemExit(f"{path}: a candidate must define solve(ctx)")
    return mod


class Ctx:
    """Everything a candidate may use. The question is in `item` (student-visible fields only)."""

    SYSTEM_PAGES, RAG_NOTE, FIGURE_NOTE = S.SYSTEM_PAGES, S.RAG_NOTE, S.FIGURE_NOTE

    def __init__(self, model, item, sample, course, exam, ref_tag, dpi, temperature, max_tokens, effort):
        self.model, self.sample, self.course, self.exam, self.ref_tag = model, sample, course, exam, ref_tag
        self.dpi, self.temperature, self.max_tokens, self.effort = dpi, temperature, max_tokens, effort
        self.pdf = item["pdf"]
        self.item = {k: item[k] for k in VISIBLE if k in item}
        self._full = item  # for the exam-pages prompt (needs formula_pages); never handed to the candidate
        self.calls, self.notes, self.timed_out, self.last_error = [], {}, False, None

    # --- prompt building blocks -------------------------------------------------------------------------------------
    def base_messages(self) -> tuple[list, str]:
        """The baseline prompt: system prompt, the question's exam pages (image + text layer), the question line."""
        return S.build_pages_messages(self._full, self.pdf, self.dpi)

    def rag_hits(self, k: int = 4) -> list[dict]:
        """Course-material pages for this question, strict leakage guard (no exams or exam solutions of any year)."""
        tag = f"__{self.ref_tag}" if self.ref_tag else ""
        cache = BENCH_DIR / "materials_index" / self.course / "retrievals" / f"{self.exam}{tag}__k{k}__noexams.json"
        with _rag_lock:
            hits = S.rag_hits(self.course, cache, self._full, self.pdf, k, True)
        self.notes["rag"] = [{f: h[f] for f in ("file", "page", "source", "score")} for h in hits]
        return hits

    def add_rag(self, messages, log, hits) -> tuple[list, str]:
        """Material pages before the exam pages, RAG_NOTE appended to the system prompt."""
        return S.add_rag(messages, log, hits, self.dpi)

    def figure_pages(self) -> list[int]:
        """The question's pages that have a figure (bench/perceive.py detection)."""
        return S.figure_pages(self.pdf, self._full["pages"])

    def add_crops(self, messages, log, pages=None, note: str | None = None) -> tuple[list, str]:
        """Zoomed crops of the figures on `pages` (default: all figure pages of the question) before the question line.
        Crops only: no written description. `note` is appended to the system prompt; the default is FIGURE_NOTE, the
        text of the hand-built harness (it mentions a description although crops-only runs have none).
        Leaves the messages unchanged if there is no figure."""
        pages = self.figure_pages() if pages is None else pages
        if not pages:
            return messages, log
        system = messages[0]["content"]
        messages, log, info = S.add_figure(messages, log, self.pdf, pages, {})
        self.notes["figure"] = info
        return self.set_system(messages, system + (S.FIGURE_NOTE if note is None else note)), log

    @staticmethod
    def append_user(messages, text: str) -> list:
        """Add text at the end of the (last) user turn. Some chat templates reject two user turns in a row."""
        user = messages[-1]["content"]
        user = [*user, {"type": "text", "text": text}] if isinstance(user, list) else user + "\n\n" + text
        return [*messages[:-1], {"role": "user", "content": user}]

    @staticmethod
    def set_system(messages, text: str) -> list:
        return [{"role": "system", "content": text}, *messages[1:]]

    def rescue_messages(self, messages, first: dict) -> list:
        """The H-budget rescue prompt for a call cut off at max_tokens (solve.py, RESCUE)."""
        return S.rescue_messages(messages, self._full, first)[0]

    # --- model calls ------------------------------------------------------------------------------------------------
    def call(self, messages, purpose: str = "answer", **kw) -> dict | None:
        """One request to the tested model (defaults: the run's temperature, max_tokens, effort). Returns the result
        (content, reasoning, finish_reason, usage, ...) or None on error or after the answer deadline."""
        kw = {"temperature": self.temperature, "max_tokens": self.max_tokens, "reasoning_effort": self.effort, **kw}
        # what was sent, without the images: the proposer reads this to see the prompt a candidate really built
        sent = [{"role": m["role"], "images": sum(1 for p in m["content"] if p.get("type") == "image_url"),
                 "text": "\n".join(p["text"] for p in m["content"] if p.get("type") == "text")}
                if isinstance(m["content"], list) else {"role": m["role"], "images": 0, "text": m["content"]}
                for m in messages]
        res, err = S.call(self.model, messages, **kw)
        if res is None:
            self.timed_out |= err == S.TIMEOUT
            self.last_error = err
            self.calls.append({"purpose": purpose, "sent": sent, "error": err})
            return None
        self.calls.append({"purpose": purpose, "sent": sent, "content": res["content"], "reasoning": res.get("reasoning", ""),
                           "finish_reason": res["finish_reason"], "usage": res["usage"],
                           "elapsed_seconds": res["elapsed_seconds"]})
        return res


def run_meta(mod, cand_id, model, item, sample, out_path, course, exam, ref_tag, dpi, temperature, max_tokens,
             effort) -> str:
    ctx = Ctx(model, item, sample, course, exam, ref_tag, dpi, temperature, max_tokens, effort)
    S._deadline.t = time.time() + S.ANSWER_TIMEOUT if S.ANSWER_TIMEOUT else None
    try:
        res = mod.solve(ctx)
    except Exception as e:  # a broken candidate: no file, so the evaluator sees the failure and nothing is graded
        return f"FAILED {out_path.name}: candidate raised {type(e).__name__}: {str(e)[:300]}"
    finally:
        S._deadline.t = None
    harness = f"meta-{cand_id}"
    done = [c for c in ctx.calls if "usage" in c]
    if res is None:
        if not ctx.timed_out and not done:
            return f"FAILED {out_path.name}: {ctx.last_error}"
        res = {"content": "", "reasoning": "", "finish_reason": S.TIMEOUT if ctx.timed_out else "error",
               "settings": {}}
    usage = {k: sum(c["usage"].get(k, 0) for c in done) for k in ("input_tokens", "output_tokens")}
    rec = {"item_id": item["id"], "sample": sample, "harness": harness, "model": model,
           **{k: v for k, v in res.items() if k not in ("usage", "elapsed_seconds")},
           "usage": usage, "elapsed_seconds": round(sum(c["elapsed_seconds"] for c in done), 1),
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "system": next((c["sent"][0]["text"] for c in reversed(ctx.calls) if c["sent"][0]["role"] == "system"), ""),
           "prompt": f"[meta-harness {cand_id}] full prompts of every call under meta.calls[].sent",
           "meta": {"candidate": cand_id, "calls": ctx.calls, **ctx.notes}}
    out_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    ok = res["finish_reason"] == "stop" and (res.get("content") or "").strip()
    return (f"ok {model.split('/')[-1]} {item['id']} k{sample} {usage['output_tokens']}tok {len(ctx.calls)} calls"
            + ("" if ok else f"  !! finish={res['finish_reason']}"))
