"""Seed: H-figure crops only (solve.py --harness figure --figure-describer none), same prompt including its system note.
Mistral on Mechanik: +15.6 of 196 points over the baseline."""


def solve(ctx):
    messages, log = ctx.base_messages()
    messages, log = ctx.add_crops(messages, log)
    return ctx.call(messages)
