"""H-vote (docs/harness-roadmap.md): majority vote over several baseline samples of the same question.

    python bench/vote.py --course Mechanik --exam Mechanik_FS2022_EN --ref-tag kimi \
        --models RCP-AIaaS/Qwen/Qwen3.6-35B-A3B --pool 5 [--draws 1] [--extractor CSCS-Inference/zai-org/GLM-5.3]

The samples come from the baseline results dir (<course>__<exam>__pages[__<tag>][__r-<run tag>]); run solve.py --samples <pool x draws>
first. For each sample an extractor model, which sees only the question and the answer (never the reference), lists the
final answers to that question: numbers in SI units, coefficients of a symbol (T = 0.866 F_m) or short choices ("von mises"). Two
samples agree when every final matches (numbers within --rel-tol). The sample that agrees with the most others is kept
whole, so the judge grades a real answer, and is written as k<draw> to <baseline dir>__h-vote/; ties go to the lower
sample number. Draw r votes over samples (r-1)*pool+1 .. r*pool, so draws never share samples.

Questions whose answers cannot be compared (explanations, sketches, multi-symbol formulas) and pools where no two
samples agree keep the draw's first sample, so they score like the baseline. Cut-off or empty answers do not vote.
usage/elapsed_seconds in the output sum the whole pool (the cost of voting); the extractor's cost is under vote.
Extractions are cached per sample in <baseline dir>__h-vote/extract/ and shared by all pool sizes (--harness-name).
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm import BENCH_DIR, chat, slug, strict_json

EXTRACT_SYSTEM = "You extract the final answers from a student's exam answer. You do not judge or correct them."
EXTRACT = """Question {qid}: {question}

The student's answer. It may also cover other questions of the exam: use only what answers question {qid}.
<<<
{answer}
>>>

Return JSON only, in this form:
{{"comparable": true, "finals": [{{"label": "T", "value": 0.866, "times": "F_m", "choice": ""}}]}}

Rules:
- One entry per quantity or decision the question asks for, in the order the question asks for them.
- value: the number the student gives as the final result, converted to SI base units (Pa, m, N, s, K, kg, J). For a
  result in terms of one symbol, such as T = (sqrt(3)/2) F_m, value is the numeric coefficient (0.866) and times is the
  symbol ("F_m"). Otherwise times is "".
- choice: for a selection or a yes/no (e.g. "von Mises", "design (i)", "no"), a short lowercase phrase, with value null.
- A vector or matrix result is never summarised as one number: list every component, row by row, one entry each.
  For example, sigma' = [[90, 0], [0, -90]] MPa gives four entries labelled "sigma'[1,1]", "sigma'[1,2]",
  "sigma'[2,1]", "sigma'[2,2]" with values 9.0e7, 0, 0, -9.0e7.
- comparable is false when the question mainly asks for an explanation, a sketch, or a formula in several symbols, so
  that final answers cannot be compared as numbers or choices. finals may then be empty.
- If the answer states no final result, return {{"comparable": true, "finals": []}}."""
# Whole answer up to this many characters (else its end). Not just the end: Gemma-4 answers every part of a question
# group in one response (2.a-2.e), so the end of its 2.b answer holds only 2.e.
ANSWER_MAX = 24000
EXTRACT_VERSION = 3  # bump when EXTRACT changes, so cached extractions are redone


def extract(extractor: str, effort: str | None, item: dict, rec: dict, cache: Path) -> dict:
    if cache.exists():
        old = json.loads(cache.read_text(encoding="utf-8"))
        if "skipped" in old or (old.get("extractor"), old.get("extractor_effort"), old.get("version")) == (
                extractor, effort, EXTRACT_VERSION):
            return old
    if not (rec["finish_reason"] == "stop" and rec["content"].strip()):
        out = {"comparable": True, "finals": [], "skipped": f"finish_reason={rec['finish_reason']}, no vote"}
    else:
        prompt = EXTRACT.format(qid=item["id"], question=item["question"], answer=rec["content"][-ANSWER_MAX:])
        msgs = [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": prompt}]
        for attempt in range(3):
            try:
                res = chat(extractor, msgs, max_tokens=4000, temperature=0, timeout=300, reasoning_effort=effort)
                out = {**strict_json(res["content"]), "usage": res["usage"], "extractor": extractor,
                       "extractor_effort": effort, "version": EXTRACT_VERSION}
                break
            except Exception as e:  # gateway errors and unparsable JSON alike: retry, then give up loudly
                err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(30 * (attempt + 1))  # 429s ask for ~60 s
        else:
            raise RuntimeError(f"extraction failed for {cache.name}: {err}")
    cache.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def norm(s) -> str:
    return re.sub(r"[\s$\\{}_]", "", str(s or "")).lower()


def agree(a: list, b: list, rel: float) -> bool:
    if not a or len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x.get("value") is not None and y.get("value") is not None:
            vx, vy = float(x["value"]), float(y["value"])
            if norm(x.get("times")) != norm(y.get("times")) or abs(vx - vy) > rel * max(abs(vx), abs(vy), 1e-12):
                return False
        elif x.get("value") is None and y.get("value") is None:
            if not norm(x.get("choice")) or norm(x.get("choice")) != norm(y.get("choice")):
                return False
        else:
            return False
    return True


def vote(extracts: dict, rel: float) -> tuple[int, int, bool]:
    """(chosen sample, number of samples agreeing with it including itself, whether a vote happened)."""
    ks = sorted(extracts)
    if not any(e.get("comparable") for e in extracts.values()):
        return ks[0], 1, False
    support = {k: sum(agree(extracts[k]["finals"], extracts[j]["finals"], rel) for j in ks) for k in ks}
    best = max(ks, key=lambda k: (support[k], -k))
    return (best, support[best], True) if support[best] >= 2 else (ks[0], support[best], False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", required=True)
    ap.add_argument("--exam", required=True)
    ap.add_argument("--ref-tag")
    ap.add_argument("--run-tag", help="write/read samples in a separate results dir <...>__r-<tag>, so a fresh set of samples is never mixed with older ones (Gemma-4 changed behaviour between runs, docs/harness-experiments.md 3.4)")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--pool", type=int, default=5, help="samples per vote")
    ap.add_argument("--draws", type=int, default=1, help="independent votes per question, each on its own samples")
    ap.add_argument("--harness-name", default="vote",
                    help="output dir suffix __h-<name>, e.g. vote-p5 so a second pool size does not overwrite the "
                         "first; extractions are shared in __h-vote/extract")
    ap.add_argument("--extractor", default="CSCS-Inference/zai-org/GLM-5.3")
    # GLM-5.3 at default effort thinks until max_tokens on some answers (empty content); low answers in seconds.
    # It ignores enable_thinking=false and thinking.type=disabled.
    ap.add_argument("--extractor-effort", default="low")
    ap.add_argument("--rel-tol", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--items", nargs="*", help="only these question ids")
    args = ap.parse_args()
    if slug(args.extractor) in {slug(m) for m in args.models}:
        raise SystemExit("the extractor must not be one of the voting models")

    tag = f"__{args.ref_tag}" if args.ref_tag else ""
    run = f"__r-{args.run_tag}" if args.run_tag else ""
    ref = json.loads((BENCH_DIR / "reference_llm" / args.course / f"{args.exam}{tag}.json").read_text(encoding="utf-8"))
    # only id and question are used: the reference solution never reaches the extractor
    items = [it for it in ref["items"] if not args.items or it["id"] in args.items]
    n = args.pool * args.draws
    for model in args.models:
        base = BENCH_DIR / "results" / slug(model) / f"{args.course}__{args.exam}__pages{tag}{run}"
        out = base.with_name(base.name + f"__h-{args.harness_name}")
        cache = base.with_name(base.name + "__h-vote") / "extract"  # one extraction per sample, whatever the pool
        out.mkdir(parents=True, exist_ok=True)
        cache.mkdir(parents=True, exist_ok=True)
        fid = {it["id"]: re.sub(r"[^0-9A-Za-z]+", "_", it["id"]) for it in items}
        missing = [f"{fid[it['id']]}__k{k}" for it in items for k in range(1, n + 1)
                   if not (base / f"{fid[it['id']]}__k{k}.json").exists()]
        if missing:
            raise SystemExit(f"{base.relative_to(BENCH_DIR)} lacks {len(missing)} samples (e.g. {missing[:3]}); run "
                             f"solve.py --samples {n} with the same settings first")
        recs = {(it["id"], k): json.loads((base / f"{fid[it['id']]}__k{k}.json").read_text(encoding="utf-8"))
                for it in items for k in range(1, n + 1)}
        by_id = {it["id"]: it for it in items}
        with ThreadPoolExecutor(args.workers) as ex:
            ext = dict(zip(recs, ex.map(lambda key: extract(args.extractor, args.extractor_effort, by_id[key[0]], recs[key],
                                                            cache / f"{fid[key[0]]}__k{key[1]}.json"), recs)))
        for it in items:
            for r in range(1, args.draws + 1):
                pool = range((r - 1) * args.pool + 1, r * args.pool + 1)
                chosen, support, voted = vote({k: ext[(it["id"], k)] for k in pool}, args.rel_tol)
                rec = recs[(it["id"], chosen)]
                pool_recs = [recs[(it["id"], k)] for k in pool]
                result = {**rec, "sample": r, "harness": args.harness_name,
                          "usage": {u: sum(p["usage"][u] for p in pool_recs) for u in rec["usage"]},
                          "elapsed_seconds": round(sum(p["elapsed_seconds"] for p in pool_recs), 1),
                          "vote": {"pool": list(pool), "chosen_sample": chosen, "support": support, "voted": voted,
                                   "extractor": args.extractor, "extractor_effort": args.extractor_effort,
                                   "rel_tol": args.rel_tol,
                                   "extract_usage": {u: sum(ext[(it["id"], k)].get("usage", {}).get(u, 0) for k in pool)
                                                     for u in ("input_tokens", "output_tokens")},
                                   "finals": {k: ext[(it["id"], k)].get("finals") for k in pool},
                                   "chosen_from": str((base / f"{fid[it['id']]}__k{chosen}.json").relative_to(BENCH_DIR))}}
                (out / f"{fid[it['id']]}__k{r}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                                  encoding="utf-8")
                print(f"{model.split('/')[-1]} {it['id']} draw {r}: "
                      + (f"k{chosen} ({support}/{args.pool} agree)" if voted else f"no vote, k{chosen} kept"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
