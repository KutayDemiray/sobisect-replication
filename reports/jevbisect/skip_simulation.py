"""What untestable commits cost each rule (review 2, item 62). Offline; no model calls.

A share of the candidates cannot be tested. The search follows Section 2.4 of the paper: an
attempt on such a commit gives no verdict, the interval stays, and the best remaining pivot is
tried next. The search ends when no testable pivot is left between the bounds.

Two patterns, on the candidate order: independent failures, and streaks (a two-state chain
with a mean streak of 5 candidates and the same overall share). Every rule meets the same
broken commits. The remaining suspects then depend only on the pattern, not on the rule, so
the rules differ only in attempts. Failure shares are assumptions, not measured build failures.

    python -m reports.jevbisect.skip_simulation
"""

import json
from math import fsum
from multiprocessing import Pool
import random
import statistics as st

from jevbisect.bisection import select_pivot
from jevbisect.kbench_pilot import paired
from reports.jevbisect.final_scores import ROOT, load_d4j, load_kbench
from reports.jevbisect.review_rules import weight

OUT = ROOT / "reports/review_analyses/skips.json"
RULES = ("standard", "fonte", "control", "jev", "jev_cubic", "jev_ln", "jev_bm25", "jev_x_fonte")
SHARES, REPEATS, STREAK = (.05, .1, .2, .3), 100, 5
SETTINGS = [("none", 0.0)] + [(p, s) for p in ("independent", "streaks") for s in SHARES]


def broken_commits(n, pattern, share, rng):
    if pattern != "streaks":
        return [rng.random() < share for _ in range(n)]
    out, state = [], rng.random() < share
    for _ in range(n):
        out.append(state)
        state = rng.random() >= 1 / STREAK if state else rng.random() < share / (1 - share) / STREAK
    return out


def pivot_without(w, b, g, tried):
    """Best split of [b, g) whose pivot was not tried, or None.

    The imbalance grows with the distance from the weighted middle on each side, so only the
    nearest untried pivot on each side can be best. Ties take the smaller index.
    """
    active = w[b:g]
    if fsum(active) == 0:
        active = [1.0] * (g - b)
    half, left, middle = fsum(active) / 2, 0.0, g - b - 1
    for i, x in enumerate(active):
        left += x
        if left >= half:
            middle = i
            break
    low = next((p for p in range(middle, 0, -1) if b + p not in tried), None)
    high = next((p for p in range(middle + 1, g - b) if b + p not in tried), None)
    if low is None or high is None:
        return None if low is high else b + (high if low is None else low)
    return b + (low if fsum(active[:low]) >= fsum(active[high:]) else high)


def search(w, k, broken):
    b, g, tried, verdicts = 0, len(w), set(), 0
    while g - b > 1:
        p = select_pivot(w, b, g)
        if p in tried:
            p = pivot_without(w, b, g, tried)
            if p is None:
                break
        if broken[p]:
            tried.add(p)
            continue
        verdicts += 1
        b, g = (p, g) if p <= k else (b, p)
    return verdicts, len(tried), (b, g)


def one(bug):
    n, k = len(bug["commits"]), bug["k"]
    weights = {r: weight(r, bug) for r in RULES}
    out = {"bug": bug["bug"]}
    for pattern, share in SETTINGS:
        rng = random.Random(f"{bug['bug']}/{pattern}/{share}")
        total = {r: [0, 0] for r in RULES}
        single, suspects, runs = 0, 0, REPEATS if share else 1
        for _ in range(runs):
            broken = broken_commits(n, pattern, share, rng)
            ends = set()
            for r, w in weights.items():
                verdicts, skips, end = search(w, k, broken)
                total[r][0] += verdicts + skips
                total[r][1] += skips
                ends.add(end)
            assert len(ends) == 1, "the suspects must not depend on the rule"
            b, g = ends.pop()
            assert b <= k < g
            single, suspects = single + (g - b == 1), suspects + g - b
        out[f"{pattern} {share}"] = {
            "attempts": {r: v[0] / runs for r, v in total.items()},
            "skips": {r: v[1] / runs for r, v in total.items()},
            "single": single / runs, "suspects": suspects / runs}
    return out


def summarize(rows):
    out = {}
    for pattern, share in SETTINGS:
        name = f"{pattern} {share}"
        cells = [r[name] for r in rows]
        flat = [{f"tests_{r}": c["attempts"][r] for r in RULES} for c in cells]
        mean = lambda key: {r: st.fmean(c[key][r] for c in cells) for r in RULES}
        out[name] = {
            "bugs": len(rows), "attempts": mean("attempts"), "skips": mean("skips"),
            "single": st.fmean(c["single"] for c in cells),
            "suspects": st.fmean(c["suspects"] for c in cells),
            "paired": {f"{a} vs {b}": {k: v for k, v in paired(flat, a, b).items()
                                       if k in ("mean_saved", "ci95")}
                       for a in ("jev_cubic", "jev_ln", "jev_bm25", "jev_x_fonte")
                       for b in ("standard", "fonte", "control")}}
    return out


def main():
    data = {"d4j": load_d4j()[0], "kernel": [b for b in load_kbench()[0]
                                             if b["k"] is not None and b["monotone"]]}
    out = {}
    for key, file in (("d4j", "d4j"), ("kernel", "kernel")):
        with Pool(8) as pool:
            rows = pool.map(one, data[key], chunksize=4)
        saved = {r["bug"]: r for r in map(json.loads, (
            ROOT / f"reports/review_analyses/{file}_per_bug.jsonl").open())}
        for r in rows:  # Without broken commits this must be the search of the paper.
            assert all(r["none 0.0"]["attempts"][n] == saved[r["bug"]][f"tests_{n}"] for n in RULES)
        out[key] = summarize(rows)
        for name, s in out[key].items():
            f = lambda q: "{mean_saved:+.2f} {ci95}".format(**s["paired"][q])
            print(f"{key:6s} {name:16s} single {s['single']:.2f} suspects {s['suspects']:.1f} | "
                  + " ".join(f"{n} {v:.2f}" for n, v in s["attempts"].items())
                  + f" | BM25 vs votes {f('jev_bm25 vs fonte')} control {f('jev_bm25 vs control')}"
                  f" std {f('jev_bm25 vs standard')} | x vs votes {f('jev_x_fonte vs fonte')}"
                  f" | skips std {s['skips']['standard']:.2f} bm25 {s['skips']['jev_bm25']:.2f}", flush=True)
    OUT.write_text(json.dumps({"repeats": REPEATS, "streak": STREAK, **out}, indent=1) + "\n")


if __name__ == "__main__":
    main()
