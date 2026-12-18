"""Seed: both hand-built harnesses that helped Mistral: course material (k=4) before the exam pages, figure crops after
them (with the crops-only system note)."""


def solve(ctx):
    messages, log = ctx.base_messages()
    messages, log = ctx.add_rag(messages, log, ctx.rag_hits(4))
    messages, log = ctx.add_crops(messages, log)
    return ctx.call(messages)
