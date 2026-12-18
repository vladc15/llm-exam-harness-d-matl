"""Compare an H-vote run (bench/vote.py) or an H-verify selection (bench/verify.py) with the single samples it chose
from, per model and judge.

    python bench/compare_vote.py --vote-ws Mechanik_Mechanik_FS2022_EN__kimi__h-vote__perq --harness vote --pool 3 \
        --base-ws Mechanik_Mechanik_FS2022_EN__kimi__k1-3__perq [--base-ws ...__k4-5__perq] \
        --results-dir Mechanik__Mechanik_FS2022_EN__pages__kimi [--skip 1.b]

The single samples must be graded in --base-ws workspaces (build_workspace.py --samples/--from-sample) by the same
judges. Every voted answer is one of those samples, so besides the vote workspace's own grades the vote score is also
"rebuilt" from the baseline grades of the chosen samples: that comparison has no judge noise between vote and baseline.
Best-of-pool (the best graded sample per question) is the upper bound for any way of choosing among the samples.

Without --vote-ws (an H-verify selection that was not graded on its own), give --models (results dir names): the
questions come from the first --base-ws, and only the rebuilt score is reported.

--subset-pools 3 (H-vote only) also votes over every 3-sample subset of the pool (10 subsets of 5) from the cached extractions and
scores each from the single-sample grades, so smaller pools are compared on the same samples without new calls.
"""
import argparse
import itertools
import json
import re
import statistics
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
WS = BENCH / "workspaces" / "pages"


def grades(ws: Path, ev: str) -> dict:
    out = {}
    for ex, v in json.loads((ws / "mapping.json").read_text(encoding="utf-8")).items():
        d = json.loads((ws / ev / f"{ex}.json").read_text(encoding="utf-8"))
        out[(v["model_dir"], v["sample"])] = {g["rubric_item"]: g["awarded_points"] for g in d["grades"]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vote-ws", help="the graded workspace of the voted or selected answers (optional, see above)")
    ap.add_argument("--models", nargs="*", help="results dir names; needed without --vote-ws")
    ap.add_argument("--base-ws", action="append", required=True)
    ap.add_argument("--harness", default="vote", help="the run's dir suffix: vote.py --harness-name, or verify-p<N>[-<checker>]")
    ap.add_argument("--results-dir", required=True, help="baseline results dir name, e.g. Mechanik__Mechanik_FS2022_EN__pages__kimi")
    ap.add_argument("--pool", type=int, required=True)
    ap.add_argument("--skip", nargs="*", default=["1.b"], help="questions left out of the score")
    ap.add_argument("--judges", nargs="*", default=["evals", "evals_gptoss"])
    ap.add_argument("--subset-pools", nargs="*", type=int, default=[],
                    help="also vote over every subset of this size of the pool (scored from single-sample grades)")
    ap.add_argument("--rel-tol", type=float, default=0.02, help="agreement tolerance for --subset-pools (as vote.py)")
    args = ap.parse_args()

    vws = WS / args.vote_ws if args.vote_ws else None
    if not vws and not args.models:
        raise SystemExit("give --vote-ws or --models")
    maxp = {it["rubric_item"]: it["max_points"]
            for it in json.loads(((vws or WS / args.base_ws[0]) / "rubric_manifest.json").read_text(encoding="utf-8"))["items"]}
    qs = [q for q in maxp if q not in args.skip]
    top = sum(maxp[q] for q in qs)
    pct = lambda x: f"{x:g} ({x / top:.0%})"
    models = args.models or sorted({v["model_dir"] for v in json.loads((vws / "mapping.json").read_text(encoding="utf-8")).values()})
    for ev in args.judges:
        base = {}
        for b in args.base_ws:
            base.update(grades(WS / b, ev))
        vote = grades(vws, ev) if vws else None
        print(f"\n## judge results {ev}: points of {top:g}, without {', '.join(args.skip) or 'nothing'}")
        for m in models:
            vdir = BENCH / "results" / m / f"{args.results_dir}__h-{args.harness}"
            chosen = {}
            for f in vdir.glob("*__k1.json"):
                r = json.loads(f.read_text(encoding="utf-8"))
                chosen[r["item_id"]] = r.get("vote") or r["verify"]
            ks = range(1, args.pool + 1)
            singles = [sum(base[(m, k)][q] for q in qs) for k in ks]
            # free baseline: the first sample that is not empty or cut off. For Qwen3.6 it beat the vote and matched
            # self-selection, whose whole gain was skipping cut-off answers (docs/harness-experiments.md, 4.3)
            sdir = BENCH / "results" / m / args.results_dir
            def usable(q, k):
                r = json.loads((sdir / f"{re.sub(r'[^0-9A-Za-z]+', '_', q)}__k{k}.json").read_text(encoding="utf-8"))
                return r["finish_reason"] == "stop" and bool(r["content"].strip())
            first_usable = sum(base[(m, next((k for k in ks if usable(q, k)), 1))][q] for q in qs)
            rebuilt = sum(base[(m, chosen[q]["chosen_sample"])][q] for q in qs)
            best = sum(max(base[(m, k)][q] for k in ks) for q in qs)
            voted = [q for q in maxp if chosen[q]["voted"]]
            changed = [q for q in voted if chosen[q]["chosen_sample"] != 1]
            print(f"{m}: singles {' / '.join(f'{s:g}' for s in singles)}, mean {pct(round(statistics.mean(singles), 1))}"
                  f" | first usable sample {pct(first_usable)} | {args.harness} rebuilt {pct(rebuilt)}"
                  + (f" | own grades {pct(sum(vote[(m, 1)][q] for q in qs))}" if vote else "")
                  + f" | best-of-{args.pool} {pct(best)}")
            print(f"  chose on {len(voted)} of {len(maxp)}; picked a sample other than k1 on {changed or 'none'}")
            for q in changed:
                agree = f"{chosen[q]['support']}/{args.pool} agree" if chosen[q].get("support") else "checker's pick"
                print(f"    {q}: k{chosen[q]['chosen_sample']} ({agree}); grades "
                      f"{' / '.join(f'{base[(m, k)][q]:g}' for k in ks)} of {maxp[q]:g}"
                      f"{' (left out of the score)' if q in args.skip else ''}")
            if args.subset_pools:
                from vote import vote as vote_on  # imported here: vote.py pulls in the gateway client
                cache = BENCH / "results" / m / f"{args.results_dir}__h-vote" / "extract"
                ext = {(q, k): json.loads((cache / f"{re.sub(r'[^0-9A-Za-z]+', '_', q)}__k{k}.json").read_text(encoding="utf-8"))
                       for q in maxp for k in ks}
                for size in args.subset_pools:
                    scores = []
                    for sub in itertools.combinations(ks, size):
                        picks = {q: vote_on({k: ext[(q, k)] for k in sub}, args.rel_tol)[0] for q in qs}
                        scores.append(sum(base[(m, picks[q])][q] for q in qs))
                    sub_singles = [statistics.mean(singles[k - 1] for k in sub) for sub in itertools.combinations(ks, size)]
                    print(f"  vote over every {size}-sample subset ({len(scores)} subsets): mean {pct(round(statistics.mean(scores), 1))},"
                          f" range {min(scores):g}-{max(scores):g}; mean single sample in those subsets "
                          f"{pct(round(statistics.mean(sub_singles), 1))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
