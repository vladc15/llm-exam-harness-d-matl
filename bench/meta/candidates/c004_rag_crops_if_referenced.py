"""Round 1. Parent: c003_crops_rag (+3.5 over c000: Mechanik +4.7, TTP +2.2).

Change: crops only when the question text refers to a figure (figure, diagram, sketch, plot, shown, labelled points);
course material (k=4) for every question as in c003.

Why (traces of c001/c003): crops gain on questions that depend on the drawing (Mechanik FS 5.b/5.c pressure vessel,
4.f, 3.b) but cost points on TTP derivation questions whose page merely has a figure (1.i, 3.ii: the judge finds the
derivations vaguer with crops attached). The question text says whether the figure matters.
"""
import re

REFERS = re.compile(r"\b(fig(ure)?s?\.?|diagram|drawing|shown|sketch(ed)?|plot(ted)?|graph|points? [A-H]\b)", re.I)


def solve(ctx):
    messages, log = ctx.base_messages()
    messages, log = ctx.add_rag(messages, log, ctx.rag_hits(4))
    if REFERS.search(ctx.item["question"] + " " + ctx.item.get("context", "")):
        messages, log = ctx.add_crops(messages, log)
    return ctx.call(messages)
