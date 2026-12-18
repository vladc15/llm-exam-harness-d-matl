"""Apertus round 1. Parents: c002_rag (course material, strict guard, k=4) and a101_commit.

Change: if the answer says the question cannot be solved because information is missing (a figure, a direction, a
value), ask once more: the model may not see the figures, so it should take the most plausible reading of the setup,
state it as an assumption and compute a full answer under it. At most 2 calls; the second only after a refusal.

Failure it targets (Apertus b7, Mechanik FS2022, search split): 15 of 59 answers end with "not answerable without ..."
or "cannot be determined" and score 0, while partial credit is available for the method and a consistent result.
Apertus reads only the text layer of the pages, so a figure it cannot see is the usual cause.
"""
import re

REFUSAL = re.compile(r"not (be )?answerable|cannot be (answered|determined|computed|calculated|solved)|"
                     r"impossible to (compute|determine|answer|calculate)|(is|are) not (explicitly )?(given|provided|"
                     r"specified|visible)|(figure|image|diagram|sketch) (is )?(not|missing)", re.I)
COMMIT = ("Your answer above says that information is missing. Part of the question may be in a figure you cannot "
          "see; the text of the page is all you have. Do not answer that the question cannot be solved. Take the most "
          "plausible reading of the setup (the geometry, directions or values a typical exam figure for this question "
          "would show), state it in one line as an assumption, and give a complete worked answer and final result "
          "under it.")


def solve(ctx):
    messages, log = ctx.base_messages()
    messages, log = ctx.add_rag(messages, log, ctx.rag_hits(4))
    first = ctx.call(messages)
    if first is None or not REFUSAL.search(first.get("content") or ""):
        return first
    retry = ctx.append_user(messages, "Previous attempt:\n" + first["content"][-6000:] + "\n\n" + COMMIT)
    second = ctx.call(retry, purpose="commit")
    return second if second and (second.get("content") or "").strip() else first
