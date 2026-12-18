"""Round 1. Parent: c004 (crops only when the question refers to a figure, course material for every question).

Change: for questions that ask to derive or show something, one extra system instruction to write the derivation out
in full: the governing equation or balance, the assumptions and boundary conditions, each step, and the result.

Why (judge explanations, c000/c001/c003): Mistral loses derivation points by arguing from scaling or skipping the step
the marking criteria name ("does NOT set dc/dt=0 or write the steady ODE", "never integrates", "does NOT set the
thermodynamic force equal to the Stokes drag"), not by reaching a wrong result. General exam technique, nothing about
a particular question.
"""
import re

REFERS = re.compile(r"\b(fig(ure)?s?\.?|diagram|drawing|shown|sketch(ed)?|plot(ted)?|graph|points? [A-H]\b)", re.I)
DERIVE = re.compile(r"\b(derive|derivation|show that|show how|prove|deduce)\b", re.I)
DERIVE_NOTE = ("\n\nThis question asks for a derivation. Write it out in full, as a grader with a marking scheme expects: "
               "start from the governing law, balance or equation and state it explicitly; state the assumptions and the "
               "boundary or initial conditions you use; carry out every mathematical step (set up the equation, "
               "integrate or solve it, apply the conditions) instead of arguing from scaling or intuition; and end with "
               "the result in the form the question asks for.")


def solve(ctx):
    messages, log = ctx.base_messages()
    messages, log = ctx.add_rag(messages, log, ctx.rag_hits(4))
    text = ctx.item["question"] + " " + ctx.item.get("context", "")
    if REFERS.search(text):
        messages, log = ctx.add_crops(messages, log)
    if DERIVE.search(text):
        messages = ctx.set_system(messages, messages[0]["content"] + DERIVE_NOTE)
    return ctx.call(messages)
