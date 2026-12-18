"""Seed: the b7 baseline (exam pages + question line, one call). Same prompt as solve.py without --harness."""


def solve(ctx):
    messages, _ = ctx.base_messages()
    return ctx.call(messages)
