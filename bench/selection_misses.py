"""Why do H-vote and H-verify miss the best sample? (docs/harness-experiments.md, section 8.8)

For every Chemie II question: the 3 baseline samples' grades (Qwen3.8 judge), the sample H-vote and H-verify chose,
and, where the choice was worse than the best sample, why (no vote possible, majority wrong, checker chose worse).

    python -I bench/selection_misses.py
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402


def main():
    for name, md in mf.MODELS.items():
        base = mf.ws_grades(md, "")
        if base is None:
            continue
        g, mx = base[0]["qwen"], base[1]
        verify = mf.SELECT["H-verify V1" if name == "Qwen3.6" else "H-verify V3"]
        for arm, suf in (("vote", mf.SELECT["H-vote"]), ("verify", verify)):
            recs = {r["item_id"]: r for r in mf.answers(md, suf)}
            if len(recs) != len(mx):
                continue
            cats, lost, rows = Counter(), 0.0, []
            for q in mx:
                s = {k: g[k][q] for k in sorted(g)}
                best = max(s.values())
                meta = recs[q].get("vote") or recs[q].get("verify")
                pick = meta["chosen_sample"]
                if len(set(s.values())) == 1:
                    cats["all samples equal"] += 1
                    continue
                if s[pick] == best:
                    cats["best picked"] += 1
                    continue
                n_best = sum(v == best for v in s.values())
                lost += best - s[pick]
                if arm == "vote":
                    why = "majority wrong" if meta.get("voted") else "no vote possible (kept k1)"
                else:
                    why = f"checker chose worse, picks over orders {meta.get('picks')}"
                cats["missed: " + why.split(" (")[0].split(",")[0]] += 1
                rows.append(f"    {q:<4} grades {s} pick k{pick}, best in {n_best} of 3, lost {best - s[pick]:g}: {why}")
            print(f"{name:<8} {arm:<6} " + "; ".join(f"{k}: {v}" for k, v in cats.items())
                  + f" | points lost vs best of 3: {lost:g}")
            print("\n".join(rows))


if __name__ == "__main__":
    main()
