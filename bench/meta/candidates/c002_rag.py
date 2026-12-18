"""Seed: H-rag, strict guard, k=4 (solve.py --harness rag --rag-exclude-exams). Mistral on TTP 2023FS: 77.4 -> 89.6%."""


def solve(ctx):
    messages, log = ctx.base_messages()
    messages, log = ctx.add_rag(messages, log, ctx.rag_hits(4))
    return ctx.call(messages)
