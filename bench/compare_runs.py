"""Compare a harness run with a same-day baseline run of the same model, both graded per question.

    python bench/compare_runs.py --base-ws <singles workspace> --ws <harness workspace> \
        [--samples 1 2 3] [--skip 1.b] [--figure 1.b 2.a 3.a 3.b 3.c 3.d 4.e 5.b] [--results-dir <harness results dir>]

For each judge: points per sample and their mean for both runs, the difference, and the questions whose mean moved by a
point or more; the same split into figure questions (--figure, read from figures) and the rest. With --results-dir
(an H-tools run: results/<model>/<...>__h-tools/), also how the tool was used: answers with calls, calls per answer,
scripts that failed, timed out or were refused by the allowlist (and which imports), and tokens and time per answer.
--max-seconds 1800 (with --results-dir and --base-results-dir) applies solve.py's --answer-timeout afterwards: an
answer of either run that took longer counts as unsolved, 0 points, so runs made with and without the cap compare
under the same rule.
Used for H-cheatsheet and H-tools (docs/harness-experiments.md, section 7).
"""
import argparse
import collections
import json
import re
import statistics
from pathlib import Path

BENCH = Path(__file__).resolve().parent
WS = BENCH / "workspaces" / "pages"


def grades(ws: Path, ev: str, samples: list[int]) -> dict:
    out = {}
    for ex, v in json.loads((ws / "mapping.json").read_text(encoding="utf-8")).items():
        if v["sample"] in samples:
            d = json.loads((ws / ev / f"{ex}.json").read_text(encoding="utf-8"))
            out[v["sample"]] = {g["rubric_item"]: g["awarded_points"] for g in d["grades"]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ws", required=True)
    ap.add_argument("--ws", required=True)
    ap.add_argument("--samples", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--skip", nargs="*", default=["1.b"])
    ap.add_argument("--figure", nargs="*", default=["3.b", "3.c", "3.d"],
                    help="questions answered mainly by reading a figure (Figure 8 by default)")
    ap.add_argument("--judges", nargs="*", default=["evals", "evals_gptoss"])
    ap.add_argument("--results-dir", type=Path, help="the harness's results dir, for tool and cost statistics")
    ap.add_argument("--base-results-dir", type=Path, help="the baseline's results dir (for --max-seconds)")
    ap.add_argument("--max-seconds", type=float, help="answers that took longer count as unsolved (0 points)")
    args = ap.parse_args()

    bws, hws = WS / args.base_ws, WS / args.ws
    maxp = {it["rubric_item"]: it["max_points"]
            for it in json.loads((bws / "rubric_manifest.json").read_text(encoding="utf-8"))["items"]}
    qs = [q for q in maxp if q not in args.skip]
    slow = {"base": set(), "harness": set()}  # (question, sample) over --max-seconds
    if args.max_seconds:
        for key, d in (("base", args.base_results_dir), ("harness", args.results_dir)):
            for f in d.glob("*.json"):
                r = json.loads(f.read_text(encoding="utf-8"))
                if r["elapsed_seconds"] > args.max_seconds or r["finish_reason"] == "timeout":
                    slow[key].add((r["item_id"], r["sample"]))
        print(f"answers over {args.max_seconds:g} s, counted as unsolved: baseline {sorted(slow['base'])}, "
              f"harness {sorted(slow['harness'])}")
    groups = {"all": qs, "figure": [q for q in qs if q in args.figure], "other": [q for q in qs if q not in args.figure]}
    for ev in args.judges:
        b, h = grades(bws, ev, args.samples), grades(hws, ev, args.samples)
        for key, g in (("base", b), ("harness", h)):
            for q, k in slow[key]:
                if k in g:
                    g[k][q] = 0
        print(f"\n## {ev}: points without {', '.join(args.skip) or 'nothing'}, samples {args.samples}")
        for name, g in groups.items():
            top = sum(maxp[q] for q in g)
            bt = [sum(b[k][q] for q in g) for k in args.samples]
            ht = [sum(h[k][q] for q in g) for k in args.samples]
            print(f"  {name:<7} (of {top:g}): baseline {' / '.join(f'{x:g}' for x in bt)}, mean {statistics.mean(bt):.1f}"
                  f" | harness {' / '.join(f'{x:g}' for x in ht)}, mean {statistics.mean(ht):.1f}"
                  f" | difference {statistics.mean(ht) - statistics.mean(bt):+.1f}")
        moved = {q: statistics.mean(h[k][q] for k in args.samples) - statistics.mean(b[k][q] for k in args.samples)
                 for q in qs}
        print("  questions whose mean moved by 1 point or more:",
              {q: round(d, 1) for q, d in sorted(moved.items(), key=lambda x: x[1]) if abs(d) >= 1} or "none")

    if args.results_dir:
        recs = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(args.results_dir.glob("*.json"))
                if int(re.search(r"__k(\d+)", f.name).group(1)) in args.samples]
        calls = [c for r in recs for c in r.get("tools", {}).get("calls", [])]
        with_calls = [r for r in recs if r.get("tools", {}).get("calls")]
        per_q = collections.Counter(r["item_id"] for r in with_calls)
        refused = collections.Counter(c["refused"] for c in calls if c.get("refused"))
        print(f"\n## run statistics ({len(recs)} answers)")
        print(f"  answers with tool calls: {len(with_calls)} | calls: {len(calls)}, per answer with calls "
              f"{len(calls) / max(len(with_calls), 1):.1f} | hit the call limit: "
              f"{sum(1 for r in recs if r.get('tools', {}).get('hit_step_limit'))}")
        print(f"  calls that errored (rc != 0): {sum(1 for c in calls if c.get('returncode') not in (0, None))}, "
              f"timed out or killed: {sum(1 for c in calls if c.get('returncode') is None and not c.get('refused'))}, "
              f"refused by the allowlist: {sum(refused.values())}")
        if refused:
            print("  refusals:", dict(refused.most_common(8)))
        print("  questions with tool calls (answers):", dict(sorted(per_q.items())))
        print(f"  per answer: output tokens mean {statistics.mean(r['usage']['output_tokens'] for r in recs):.0f}, "
              f"max {max(r['usage']['output_tokens'] for r in recs)}; time mean "
              f"{statistics.mean(r['elapsed_seconds'] for r in recs):.0f} s | cut off: "
              f"{sum(1 for r in recs if r['finish_reason'] != 'stop')} | builds: "
              f"{sorted({r.get('system_fingerprint') for r in recs})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
