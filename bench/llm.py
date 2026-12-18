"""Thin OpenAI-compatible client for the CSCS gateway, shared by the bench scripts."""
import base64
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pymupdf
from dotenv import dotenv_values
from openai import OpenAI

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
DATA_DIR = REPO_DIR / "data"


def client() -> OpenAI:
    env = dotenv_values(os.environ.get("BENCH_ENV", BENCH_DIR / ".env"))
    # callers retry themselves; without this a stuck call can block for 3 x 15 min before anything is reported
    return OpenAI(base_url=env["OPENAI_BASE_URL"], api_key=env["OPENAI_API_KEY"], timeout=600, max_retries=1)


def slug(model: str) -> str:
    """Model id -> results directory name (e.g. RCP-AIaaS/openai/gpt-oss-120b -> RCP-AIaaS_openai_gpt-oss-120b)."""
    return re.sub(r"[^0-9A-Za-z.-]+", "_", model)


def check_roles(reference: str, judge: str, tested: list[str]) -> None:
    """The reference writer, the judge and every tested model must be different models. Accepts ids or result dir names."""
    ref, jud = slug(reference), slug(judge)
    clash = [f"judge {judge} is also the reference model"] if jud == ref else []
    clash += [f"tested model {t} is also the {role}" for t in tested
              for role, s in (("reference model", ref), ("judge", jud)) if slug(t) == s]
    if clash:
        raise SystemExit("role clash: " + "; ".join(clash))


def render_pages(pdf: Path, dpi: int = 150, pages: set[int] | None = None) -> list[dict]:
    """One text part (embedded text layer, if any) plus one image part per page; `pages` (1-based) restricts the pages."""
    parts = []
    with pymupdf.open(pdf) as doc:
        for i, page in enumerate(doc, 1):
            if pages is not None and i not in pages:
                continue
            text = page.get_text().strip()
            if text:
                parts.append({"type": "text", "text": f"[Page {i} embedded text layer]\n{text}"})
            png = page.get_pixmap(dpi=dpi).tobytes("png")
            url = "data:image/png;base64," + base64.b64encode(png).decode()
            parts.append({"type": "text", "text": f"[Page {i} image]"})
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def chat(model: str, messages: list[dict], *, max_tokens: int = 30000, temperature: float | None = None,
         response_format: dict | None = None, reasoning_effort: str | None = None,
         timeout: float | None = None, extra_body: dict | None = None, tools: list | None = None,
         tool_choice: str | None = None, max_retries: int | None = None) -> dict:
    """One chat completion. Returns content plus the settings/usage needed for provenance.

    timeout (seconds) bounds this request; the gateway sometimes hangs instead of answering, so callers that know how
    long a normal answer takes should pass a few times that and retry. With `tools` (OpenAI function specs) the
    model's calls come back as `tool_calls` (id, name, arguments); the caller runs them (solve.py --harness tools).
    max_retries overrides the client's own retry (1): solve.py passes 0 under an answer deadline, so a request it
    abandoned at the deadline ends at its HTTP timeout instead of being sent again in the background."""
    kwargs = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if tools:
        kwargs["tools"] = tools
    if tool_choice:
        kwargs["tool_choice"] = tool_choice
    if temperature is not None:
        kwargs["temperature"] = temperature
    if response_format:
        kwargs["response_format"] = response_format
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    if extra_body:  # passed through to the serving engine, e.g. {"chat_template_kwargs": {"enable_thinking": False}}
        kwargs["extra_body"] = extra_body
    t0 = time.time()
    cl = client() if max_retries is None else client().with_options(max_retries=max_retries)
    resp = cl.chat.completions.create(**kwargs, **({"timeout": timeout} if timeout else {}))
    choice = resp.choices[0]
    # reasoning models on the gateway return their thinking separately; kept so a run cut off at max_tokens can be
    # rescued from it (solve.py --harness budget)
    extra = choice.message.model_extra or {}
    reasoning = extra.get("reasoning_content") or (extra.get("provider_specific_fields") or {}).get("reasoning") or ""
    return {
        "model": model,
        "reported_model": resp.model,
        # serving engine and build behind the model id (e.g. vllm-0.24.0-tp2-167becea): the only signal on the gateway
        # that a deployment changed (Gemma-4 behaved differently on 2026-10-27 than on 10-19, docs/harness-experiments.md)
        "system_fingerprint": resp.system_fingerprint,
        "content": choice.message.content or "",
        "reasoning": reasoning,
        "finish_reason": choice.finish_reason,
        "tool_calls": [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
                       for c in (choice.message.tool_calls or [])],
        # tool specs are recorded by name only: the full schema would repeat in every answer file
        "settings": {**{k: v for k, v in kwargs.items() if k not in ("model", "messages", "tools")},
                     **({"tools": [t["function"]["name"] for t in tools]} if tools else {})},
        "usage": {"input_tokens": resp.usage.prompt_tokens, "output_tokens": resp.usage.completion_tokens},
        "elapsed_seconds": round(time.time() - t0, 1),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def strict_json(text: str) -> dict:
    """Parse model output as JSON. Only strips a surrounding markdown fence; no other repair."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(t)
