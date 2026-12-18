"""H-verify (docs/harness-experiments.md, section 4): a checker model picks the best of a solver's N answers.

    python bench/verify.py --course Mechanik --exam Mechanik_FS2022_EN --ref-tag kimi [--run-tag 2026-10-28] \
        --models RCP-AIaaS/mistralai/Mistral-Small-3.2-24B-Instruct-2506 --pool 5 [--checker MODEL] [--revise]

Selection (V1, and V3 with --checker): the checker, by default the solver itself, gets the question's exam pages and
the N complete written answers in a shuffled order. It never sees the reference or the solver's reasoning trace, and it
names the best answer (with --orders K: asked K times with the answers rotated, the most-picked sample wins).
That sample is written unchanged as k1 to <baseline dir>__h-verify-p<N>[-o<K>][-<checker>]/, so the
score can never exceed best-of-N and can be rebuilt from the samples' existing grades (compare_vote.py). Cut-off or
empty answers are not offered; if only one answer is left it is taken without a call.

Revision (V2, --revise, only with the solver as checker): after the selection the solver critiques its chosen answer
(errors and gaps, no corrected solution) and then rewrites it once. The rewrite is a new answer, written to
<baseline dir>__h-verify-revise-p<N>/, and has to be graded (build_workspace.py --harness verify-revise-p<N>).

The samples come from the baseline results dir, as in vote.py; run solve.py --samples <N> first. Every checker
response is cached in <out dir>/check/ (and critiques in <out dir>/critique/), so an interrupted run resumes.
"""
import argparse
import collections
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import BENCH_DIR, chat, slug, strict_json
from solve import build_pages_messages, exam_pages

JUDGES = ["SwissAI-Research/Qwen/Qwen3.8-27B", "RCP-AIaaS/openai/gpt-oss-120b"]  # never checkers: they grade the result

CHECK_SYSTEM = ("You are checking answers to a university exam question in materials science at ETH Zurich. Several "
                "candidate answers to the same question are given, each complete with its working. Decide which one an "
                "examiner would give the most marks: check the method, the reading of the figures and the given data, "
                "the calculations, units and signs, and whether the answer addresses what the question asks. The "
                "candidates may disagree; work out which is right where they do. You must choose one of the given "
                "answers.")
CHECK_TASK = ("Question {qid} ({points:g} points): {question}\n\n{answers}\n\nWhich answer is best? Reply with JSON only: "
              '{{"best": <answer number>, "reason": "<one or two sentences>"}}')
CRITIQUE = ("Check the answer you gave above as an examiner would. List the specific errors or gaps: misread data or "
            "figures, a wrong method, calculation, unit or sign errors, parts of the question left unanswered. Do not "
            "write a corrected solution. If the answer is fully correct, say so.")
REWRITE = ("An examiner's check of your answer:\n<<<\n{critique}\n>>>\n\nWrite your answer to question {qid} again, "
           "complete. Correct the points of the check that are right, keep what was already correct, and state your "
           "final answer clearly at the end.")


def fid(qid: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", qid)


def call(model, messages, **kw):
    for attempt in range(3):
        try:
            return chat(model, messages, **kw)
        except Exception as e:  # network / 5xx / 429: retry, then give up loudly
            err = f"{type(e).__name__}: {str(e)[:200]}"
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(err)


def ask(checker, item, pdf, dpi, recs, order: list) -> dict:
    """One checker call: the answers in this order; returns the pick as a sample number."""
    answers = "\n\n".join(f"=== Answer {i} ===\n{recs[k]['content'].strip()}" for i, k in enumerate(order, 1))
    pages = tuple(sorted(set(item["pages"]) | set(item["formula_pages"])))
    content = [{"type": "text", "text": f"The exam pages for this question (pages {', '.join(map(str, pages))}):"},
               *exam_pages(str(pdf), dpi, pages),
               {"type": "text", "text": CHECK_TASK.format(qid=item["id"], points=item["points"],
                                                          question=item["question"], answers=answers)}]
    msgs = [{"role": "system", "content": CHECK_SYSTEM}, {"role": "user", "content": content}]
    for attempt in range(3):
        res = call(checker, msgs, max_tokens=16000, temperature=0, timeout=900)
        # "best" may come as 2, "2" or "Answer 2", and the JSON may be wrapped in prose or invalid (LaTeX escapes)
        m = re.search(r'"best"\s*:\s*"?\s*(?:answer\s*)?(\d+)', res["content"], re.I)
        best = int(m.group(1)) if m else 0
        if 1 <= best <= len(order):
            break
        if res["finish_reason"] == "length":
            # a thinking checker that ran out of tokens (DeepSeek looping on Figure 8, 2026-10-28) would loop again at
            # temperature 0: record no decision, which the caller turns into the neutral sample 1
            return {"order": order, "answer_number": None, "chosen_sample": None, "reason": "",
                    "note": "checker cut off at max_tokens, no decision", "usage": res["usage"],
                    "elapsed_seconds": res["elapsed_seconds"], "system_fingerprint": res.get("system_fingerprint"),
                    "raw": res["content"][-2000:]}
    else:
        # three replies without a valid pick (Apertus-70B on Chemie II 4.a, 2026-11-09, wrote its own JSON fields):
        # no decision, like a cut-off checker, instead of stopping the whole run
        return {"order": order, "answer_number": None, "chosen_sample": None, "reason": "",
                "note": "no valid choice in 3 replies, no decision", "usage": res["usage"],
                "elapsed_seconds": res["elapsed_seconds"], "system_fingerprint": res.get("system_fingerprint"),
                "raw": res["content"][-2000:]}
    try:
        reason = str(strict_json(res["content"]).get("reason", ""))
    except Exception:  # LaTeX such as \( inside the JSON string makes it invalid JSON
        m = re.search(r'"reason"\s*:\s*"(.*)"\s*}?\s*$', res["content"].strip(), re.S)
        reason = m.group(1) if m else ""
    return {"order": order, "answer_number": best, "chosen_sample": order[best - 1], "reason": reason,
            "usage": res["usage"], "elapsed_seconds": res["elapsed_seconds"],
            "system_fingerprint": res.get("system_fingerprint"), "raw": res["content"]}


def check(checker, item, pdf, dpi, recs, seed, orders: int, cache: Path) -> dict:
    """Pick the best of the valid answers, asking `orders` times with the answers rotated.

    Weak checkers mostly pick the answer shown first (Mistral-Small-3.2: 13 of 21 picks were "Answer 1", 2026-10-28).
    Round j shows the shuffled answers rotated by j places, so with orders == N every answer appears once in every
    position and a pure position preference cancels out. The sample picked most often wins; ties go to the lower sample
    number, which is neutral (the baseline's sample 1). Rounds are cached and reused when `orders` grows."""
    old = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    rounds = old.get("rounds", [old] if "answer_number" in old else [])  # the first format stored one round flat
    valid = [k for k, r in sorted(recs.items()) if r["finish_reason"] == "stop" and r["content"].strip()]
    if len(valid) <= 1:
        out = {"chosen_sample": valid[0] if valid else min(recs), "order": valid, "rounds": [], "picks": {},
               "reason": "", "usage": {},
               "note": "only one valid answer, no call" if valid else "no valid answer, first sample kept"}
        cache.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        return out
    base = valid[:]
    random.Random(f"{seed}-{item['id']}").shuffle(base)
    for j in range(len(rounds), orders):
        r = j % len(base)
        rounds.append(ask(checker, item, pdf, dpi, recs, base[r:] + base[:r]))
        cache.write_text(json.dumps({"rounds": rounds}, indent=2, ensure_ascii=False), encoding="utf-8")
    used = rounds[:orders]
    picks = collections.Counter(x["chosen_sample"] for x in used if x["chosen_sample"] is not None)
    if picks:
        top = max(picks.values())
        chosen = min(k for k, n in picks.items() if n == top)
    else:  # every round cut off: no decision, keep the neutral first valid sample
        chosen = valid[0]
    out = {"chosen_sample": chosen, "order": base, "rounds": rounds, "picks": dict(sorted(picks.items())),
           "positions": [x["answer_number"] for x in used if x["answer_number"] is not None],
           "reason": next((x["reason"] for x in used if x["chosen_sample"] == chosen), ""),
           "note": "" if picks else "checker cut off in every round, no decision",
           "usage": {u: sum(x["usage"][u] for x in used) for u in used[0]["usage"]}}
    cache.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def revise(model, item, pdf, dpi, rec, cache: Path) -> dict:
    """The solver critiques its chosen answer, then rewrites it once (both calls cached together)."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    msgs, prompt_log = build_pages_messages(item, pdf, dpi)  # exactly the prompt the sample was written for
    answered = [*msgs, {"role": "assistant", "content": rec["content"]}]
    crit = call(model, [*answered, {"role": "user", "content": CRITIQUE}], max_tokens=8000, temperature=0.7, timeout=900)
    new = call(model, [*answered, {"role": "user", "content": REWRITE.format(critique=crit["content"].strip(), qid=item["id"])}],
               max_tokens=32000, temperature=0.7, timeout=900)
    out = {"critique": crit["content"], "critique_usage": crit["usage"], "rewrite": new, "prompt": prompt_log,
           "system": msgs[0]["content"]}
    cache.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--ref-tag")
    ap.add_argument("--run-tag", help="the samples' run tag (solve.py --run-tag)")
    ap.add_argument("--models", nargs="+", required=True, help="solver models whose samples are checked")
    ap.add_argument("--pool", type=int, required=True, help="N: samples 1..N are offered")
    ap.add_argument("--checker", help="checker model (default: each solver checks its own answers)")
    ap.add_argument("--revise", action="store_true", help="V2: critique and rewrite the chosen answer (self only)")
    ap.add_argument("--dpi", type=int, default=100, help="page images, as solve.py")
    ap.add_argument("--items", nargs="*", help="only these question ids")
    ap.add_argument("--seed", type=int, default=0, help="order in which answers are shown")
    ap.add_argument("--orders", type=int, default=1,
                    help="ask this many times with the answers rotated and take the most-picked sample; N cancels "
                         "a checker's position bias (see check())")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    tag = f"__{args.ref_tag}" if args.ref_tag else ""
    run = f"__r-{args.run_tag}" if args.run_tag else ""
    ref = json.loads((BENCH_DIR / "reference_llm" / args.course / f"{args.exam}{tag}.json").read_text(encoding="utf-8"))
    pdf = Path(ref["source_pdf"]) if Path(ref["source_pdf"]).is_absolute() else BENCH_DIR.parent / ref["source_pdf"]
    # only id, points, question and pages are used: the reference solution never reaches the checker
    items = [{**it, "formula_pages": ref.get("formula_pages", [])} for it in ref["items"]
             if not args.items or it["id"] in args.items]
    forbidden = {slug(m) for m in [*JUDGES, ref["reference_model"]]}
    for model in args.models:
        checker = args.checker or model
        if slug(checker) in forbidden:
            raise SystemExit(f"{checker} is a judge or the reference model and must not check answers")
        if args.revise and slug(checker) != slug(model):
            raise SystemExit("--revise only with the solver as its own checker: a stronger checker's critique would "
                             "carry its own solution into the answer")
        base = BENCH_DIR / "results" / slug(model) / f"{args.course}__{args.exam}__pages{tag}{run}"
        cname = "" if checker == model else f"-{checker.split('/')[-1]}"
        name = f"verify-p{args.pool}{'-o' + str(args.orders) if args.orders > 1 else ''}{cname}"
        out = base.with_name(base.name + f"__h-{name}")
        # checker rounds are cached per pool and checker, shared by every --orders setting
        cache = base.with_name(base.name + f"__h-verify-p{args.pool}{cname}") / "check"
        out.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        recs = {}
        for it in items:
            for k in range(1, args.pool + 1):
                f = base / f"{fid(it['id'])}__k{k}.json"
                if not f.exists():
                    raise SystemExit(f"{f.relative_to(BENCH_DIR)} missing; run solve.py --samples {args.pool} first")
                recs[(it["id"], k)] = json.loads(f.read_text(encoding="utf-8"))
        pool = lambda it: {k: recs[(it["id"], k)] for k in range(1, args.pool + 1)}
        with ThreadPoolExecutor(args.workers) as ex:
            picks = dict(zip([it["id"] for it in items], ex.map(
                lambda it: check(checker, it, pdf, args.dpi, pool(it), args.seed, args.orders, cache / f"{fid(it['id'])}.json"),
                items)))
        for it in items:
            p = picks[it["id"]]
            chosen = recs[(it["id"], p["chosen_sample"])]
            prs = list(pool(it).values())
            cost = {u: sum(r["usage"][u] for r in prs) for u in chosen["usage"]}
            block = {"mode": "select", "checker": checker, "pool": list(range(1, args.pool + 1)),
                     "chosen_sample": p["chosen_sample"], "voted": True, "support": None, "order": p["order"],
                     "orders": args.orders, "picks": p.get("picks", {}), "positions": p.get("positions", []),
                     "reason": p["reason"], "checker_usage": p.get("usage", {}), "note": p.get("note", ""),
                     "chosen_from": str((base / f"{fid(it['id'])}__k{p['chosen_sample']}.json").relative_to(BENCH_DIR))}
            (out / f"{fid(it['id'])}__k1.json").write_text(json.dumps(
                {**chosen, "sample": 1, "harness": name, "usage": cost, "verify": block}, indent=2, ensure_ascii=False),
                encoding="utf-8")
            print(f"{model.split('/')[-1]} {it['id']}: picked k{p['chosen_sample']} of {p['order'] or '-'}"
                  f"{' picks ' + str(p['picks']) if args.orders > 1 and p.get('picks') else ''}"
                  f"{' (' + p['note'] + ')' if p.get('note') else ''}", flush=True)
        if args.revise:
            rname = f"verify-revise-p{args.pool}{'-o' + str(args.orders) if args.orders > 1 else ''}"
            rout = base.with_name(base.name + f"__h-{rname}")
            (rout / "critique").mkdir(parents=True, exist_ok=True)
            with ThreadPoolExecutor(args.workers) as ex:
                revs = dict(zip([it["id"] for it in items], ex.map(
                    lambda it: revise(model, it, pdf, args.dpi, recs[(it["id"], picks[it["id"]]["chosen_sample"])],
                                      rout / "critique" / f"{fid(it['id'])}.json"), items)))
            for it in items:
                r, p = revs[it["id"]], picks[it["id"]]
                new = r["rewrite"]
                prs = list(pool(it).values())
                cost = {u: sum(x["usage"][u] for x in prs) + r["critique_usage"][u] + new["usage"][u] for u in new["usage"]}
                block = {"mode": "revise", "checker": checker, "chosen_sample": p["chosen_sample"], "voted": True,
                         "support": None, "critique": r["critique"], "critique_usage": r["critique_usage"],
                         "select_reason": p["reason"]}
                (rout / f"{fid(it['id'])}__k1.json").write_text(json.dumps(
                    {"item_id": it["id"], "sample": 1, "harness": rname, "system": r["system"], "prompt": r["prompt"],
                     **new, "usage": cost, "verify": block}, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"{model.split('/')[-1]} {it['id']}: revised k{p['chosen_sample']}, "
                      f"finish={new['finish_reason']} {new['usage']['output_tokens']}tok", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
