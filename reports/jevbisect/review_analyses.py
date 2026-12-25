"""Offline analyses for the second review (reports/sobisect_review_2). No model calls.

Needs the outputs of issue_sources.py and graph_search.py. Writes
reports/review_analyses/summary.json, which reports/paper/review_tables.py turns into tables.

Fixed choices: the matched control `(1+BM25) v / r` was selected on the original 130
Defects4J bugs in signal_controls.py, before these analyses. The primary measure is the mean
number of tests saved per bug, with a percentile bootstrap interval.

    python -m reports.jevbisect.review_analyses
"""

from collections import Counter, defaultdict
from datetime import datetime
import itertools
import json
import math
import statistics as st
import subprocess

import numpy as np

from jevbisect.bisection import search
from jevbisect.kbench_pilot import paired
from reports.jevbisect.final_scores import CLEF_D4J, CLEF_KB, D4J, KBENCH, ROOT, load_d4j, load_kbench
from reports.jevbisect.review_rules import KERNEL_RULES, RULES, weight

OUT = ROOT / "reports/review_analyses"
REPO = ROOT / "project_repos/linux.git"
BUGS_FILE = ROOT / "project_repos/kbench/bugs.jsonl"
JEV = ("jev", "jev_cubic", "jev_ln", "jev_rms", "jev_bm25", "jev_x_fonte")
CLEF = tuple(n.replace("jev", "clef") for n in JEV)
BOOT = 10000
# The kernel run of Clef Flash used a server GPU that is 2.5 times faster than the RTX 3090 of the
# Defects4J run (factor given by the author). Its break-even times are scaled to the RTX 3090.
KERNEL_GPU_SPEEDUP = 2.5


def replay(bug, w):
    """Linear search. Also valid when the BIC is not a candidate: verdicts are ancestry."""
    bad = dict(zip(bug["commits"], bug["bad"]))
    r = search(bug["commits"], w, lambda sha: bad[sha])
    b, g, zero = 0, len(w), 0
    for t in r["trace"]:
        zero += sum(w[b:g]) == 0
        b, g = (t["index"], g) if t["outcome"] == "bad" else (b, t["index"])
    n_bad = sum(t["outcome"] == "bad" for t in r["trace"])
    k = bug["k"]
    return {"tests": r["test_count"], "bad": n_bad, "good": r["test_count"] - n_bad,
            "found": k is not None and b == k, "zero": zero, "returned": b,
            "returned_tested": any(t["index"] == b for t in r["trace"]),
            "rank": None if k is None else sum(x >= w[k] for x in w)}


def table(bugs, rules):
    rows = []
    for bug in bugs:
        row = {"bug": bug["bug"], "groups": bug["groups"], "N": len(bug["commits"]),
               "in_set": bug["k"] is not None, "monotone": bug["k"] is not None and bug["monotone"]}
        for name in rules:
            for key, value in replay(bug, weight(name, bug)).items():
                row[f"{key}_{name}"] = value
        rows.append(row)
    return rows


def total(rows, name):
    return sum(r[f"tests_{name}"] for r in rows)


def mrr(rows, name):
    return st.fmean(1 / r[f"rank_{name}"] for r in rows)


def diffs(rows, a, b):
    """Tests saved by a over b."""
    return np.array([r[f"tests_{b}"] - r[f"tests_{a}"] for r in rows], float)


def holm(ps):
    order, out, worst = sorted(range(len(ps)), key=ps.__getitem__), [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        worst = max(worst, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = worst
    return out


def clustered(rows, clusters, a, b):
    """Cluster bootstrap of the per-bug mean, and the range when one cluster is left out."""
    groups = defaultdict(list)
    for r, d in zip(rows, diffs(rows, a, b)):
        groups[clusters[r["bug"]]].append(d)
    sums = np.array([sum(v) for v in groups.values()])
    sizes = np.array([len(v) for v in groups.values()])
    pick = np.random.default_rng(0).integers(0, len(sums), (BOOT, len(sums)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    left_out = {k: (sums.sum() - s) / (sizes.sum() - n)
                for k, s, n in zip(groups, sums, sizes) if n < sizes.sum()}
    low, high = min(left_out, key=left_out.get), max(left_out, key=left_out.get)
    return {"clusters": len(sums), "mean": sums.sum() / sizes.sum(),
            "ci95": np.percentile(means, [2.5, 97.5]).tolist(),
            "leave_one_out": [left_out[low], left_out[high]], "lowest_without": low,
            "per_cluster": {k: [int(n), s / n] for k, s, n in
                            sorted(zip(groups, sums, sizes), key=lambda t: -t[2])}}


def spearman(x, y):
    def ranks(v):
        v = np.asarray(v, float)
        order = np.sort(v)
        return (np.searchsorted(order, v, "left") + np.searchsorted(order, v, "right") - 1) / 2
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def spearman_ci(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    pick = np.random.default_rng(0).integers(0, len(x), (2000, len(x)))
    return {"rho": spearman(x, y), "ci95": np.nanpercentile(
        [spearman(x[p], y[p]) for p in pick], [2.5, 97.5]).tolist()}


def agreement(bugs):
    """Rank correlation and medians of the raw scores of the two models."""
    j, c = (np.concatenate([b["scores"][m] for b in bugs]) for m in ("jev", "clef"))
    return {"candidates": len(j), "rho": spearman(j, c), "median_jev": float(np.median(j)),
            "median_clef": float(np.median(c))}


def reliability(bugs, model):
    s = np.concatenate([b["scores"][model] for b in bugs])
    y = np.concatenate([[i == b["k"] for i in range(len(b["commits"]))] for b in bugs]).astype(float)
    bins = []
    for low in np.arange(0, 1, .1):
        m = (s >= low) & ((s < low + .1) | (low > .85))
        if m.any():
            bins.append([round(low, 1), int(m.sum()), float(s[m].mean()), float(y[m].mean())])
    ece = sum(n * abs(a - b) for _, n, a, b in bins) / len(s)
    return {"candidates": len(s), "bins": bins, "ece": ece, "mean_score": float(s.mean()),
            "bic_rate": float(y.mean()),
            "median_score_sum_per_bug": st.median(sum(b["scores"][model]) for b in bugs),
            "at_least_0.9999": int((s >= .9999).sum())}


def pair_all(rows, rules, refs):
    out = {ref: {n: paired(rows, n, ref) for n in rules if n != ref} for ref in refs}
    for column in out.values():
        for n, p in zip(column, holm([p["sign_test_p"] for p in column.values()])):
            column[n]["holm_p"] = p
    return out


def subsets(rows, groups, rules, refs):
    out = {}
    for g in groups:
        sel = [r for r in rows if g in r["groups"] and r["monotone"]]
        out[g] = {"bugs": sum(g in r["groups"] for r in rows), "counted": len(sel),
                  "rules": {n: {"total": total(sel, n), "mean": total(sel, n) / len(sel),
                                **{f"vs_{ref}": paired(sel, n, ref) for ref in refs if ref != n}}
                            for n in rules}}
    return out


# ---------------------------------------------------------------- Defects4J

def clue_labels(file):
    """{bug: 0 or 1} from the hand labels; the index is the number in the report file names."""
    folder = OUT / "clue_check"
    name = dict(f.stem.split("_", 1) for f in (folder / "bugs").glob("*.txt"))
    rows = [line.split(":") for line in (folder / file).read_text().splitlines() if line.strip()]
    out = {name[f"{int(i):03d}"]: int(v) for i, v in rows}
    assert len(rows) == len(out) == len(name) and set(out.values()) <= {0, 1}
    return out


def kappa(a, b):
    n, both = len(a), sum(a[k] == b[k] for k in a)
    pa, pb = sum(a.values()) / n, sum(b.values()) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    return {"agree": both, "of": n, "kappa": (both / n - chance) / (1 - chance)}


def clue_results(rows):
    """Savings with and without a clue in the report, for the final and the two first-round label sets."""
    kinds = json.loads((OUT / "hint_labels.json").read_text())["labels"]  # AI assistant.
    sets = {"final": clue_labels("clue_labels"), "author_round1": clue_labels("clue_labels_round1"),
            "assistant": {b: int(bool(v)) for b, v in kinds.items()}}
    assert all(set(v) == {r["bug"] for r in rows} for v in sets.values())
    result = lambda sel: {"bugs": len(sel), "totals": {n: total(sel, n) for n in ("fonte", "control", "jev_bm25")},
                          **{f"vs_{ref}": paired(sel, "jev_bm25", ref) for ref in ("fonte", "control")}}

    def gap(labels, ref):
        """Mean saving with a clue minus without, with a bootstrap interval."""
        x, y = (diffs([r for r in rows if labels[r["bug"]] == v], "jev_bm25", ref) for v in (1, 0))
        rng = np.random.default_rng(0)
        boot = [rng.choice(x, len(x)).mean() - rng.choice(y, len(y)).mean() for _ in range(BOOT)]
        return {"mean": x.mean() - y.mean(), "ci95": np.percentile(boot, [2.5, 97.5]).tolist()}

    return {"agreement_round1": kappa(sets["author_round1"], sets["assistant"]),
            "assistant_kinds": Counter(k for v in kinds.values() for k in v),
            "change_or_version": result([r for r in rows if {"change", "version"} & set(kinds[r["bug"]])]),
            "sets": {k: {"clue": result([r for r in rows if v[r["bug"]]]),
                         "none": result([r for r in rows if not v[r["bug"]]]),
                         "gap": {ref: gap(v, ref) for ref in ("fonte", "control")}} for k, v in sets.items()}}


def tuned_powers(dev, new):
    """Power and recency chosen per model on the bugs `dev`, tested on the bugs `new`."""
    out, options = {}, list(itertools.product((1, 2, 3, 4, 5, "ln", "rms"), (0, 1)))
    run = lambda bs, rule: [replay(b, weight(None, b, rule))["tests"] for b in bs]
    for model in ("jev", "clef"):
        cost = {o: sum(run(dev, (model, *o, 0, None))) for o in options}
        best = min(options, key=cost.get)
        out[model] = {"power": best[0], "recency": best[1], "dev_total": cost[best],
                      "tests": run(new, (model, *best, 0, None)),
                      "fixed_cubic": run(new, (model, 3, 1, 0, None))}
    rows = [{"tests_jev": a, "tests_clef": b}
            for a, b in zip(out["jev"]["tests"], out["clef"]["tests"])]
    for v in out.values():
        v["test_total"], v["test_fixed_cubic_total"] = sum(v.pop("tests")), sum(v.pop("fixed_cubic"))
    return out | {"dev_bugs": len(dev), "test_bugs": len(new), "clef_vs_jev": paired(rows, "clef", "jev")}


def clef_runtime(folder, artifact, cache):
    """Wall time and concurrency from the time stamps of the saved answers."""
    hashes = set()
    for f in (folder / "bugs").glob(f"*/{artifact}"):
        hashes |= {c["request_hash"] for c in json.loads(f.read_text())["commits"]}
    spans = []
    for h in hashes:
        d = json.loads((ROOT / "reports/jevbisect" / cache / "clef-flash_9b-q8_0"
                        / f"{h}.json").read_text())
        end = datetime.fromisoformat(d["created_at"]).timestamp()
        spans.append((end - d["elapsed_seconds"], end))
    # Union of the request intervals: idle time between runs is not counted.
    busy, reach = 0.0, -math.inf
    for start, end in sorted(spans):
        busy += max(0.0, end - max(start, reach))
        reach = max(reach, end)
    work = sum(e - s for s, e in spans)
    return {"requests": len(spans), "busy_seconds": busy, "request_seconds": work,
            "mean_concurrency": work / busy,
            "median_latency": st.median(e - s for s, e in spans),
            "first_to_last_seconds": max(e for _, e in spans) - min(s for s, _ in spans)}


def error_overlap(rows, a, b, top=5, min_n=10):
    sel = [r for r in rows if r["in_set"] and r["N"] >= min_n]
    miss = Counter((r[f"rank_{a}"] > top, r[f"rank_{b}"] > top) for r in sel)
    n, both = len(sel), miss[True, True]
    ma, mb = both + miss[True, False], both + miss[False, True]
    return {"bugs": n, f"{a}_misses": ma, f"{b}_misses": mb, "both": both,
            "both_if_independent": ma * mb / n,
            "rank_correlation": spearman([r[f"rank_{a}"] / r["N"] for r in sel],
                                         [r[f"rank_{b}"] / r["N"] for r in sel])}


def length(rows, pairs):
    out = {}
    for a, b in pairs:
        d, n = diffs(rows, a, b), np.array([r["N"] for r in rows])
        cuts = np.quantile(n, [1 / 3, 2 / 3])
        band = np.searchsorted(cuts, n, "left")
        out[f"{a} vs {b}"] = spearman_ci(n, d) | {"bands": [
            {"N": [int(n[band == i].min()), int(n[band == i].max())], "bugs": int((band == i).sum()),
             "mean_saved": float(d[band == i].mean())} for i in range(3)]}
    return out


# ---------------------------------------------------------------- kernel

def kernel_meta():
    meta = {b["bug_id"]: b for b in map(json.loads, BUGS_FILE.open())}
    fixes = sorted({f for b in meta.values() for f in b["labels"]["fix_commits"] if f})
    out = subprocess.run(["git", "-C", str(REPO), "cat-file", "--batch-check=%(objectname) %(objecttype)"],
                         input="\n".join(fixes), capture_output=True, text=True, check=True).stdout
    known = [line.split()[0] for line in out.splitlines() if line.endswith(" commit")]
    out = subprocess.run(["git", "-C", str(REPO), "show", "-s", "--format=%H %cs", "--stdin"],
                         input="\n".join(known), capture_output=True, text=True, check=True).stdout
    dates = dict(line.split() for line in out.splitlines() if line)
    return meta, dates


def end_to_end(rows, rules):
    out = {}
    for name in rules:
        cell = lambda sel: {"bugs": len(sel), "tests": total(sel, name),
                            "mean": total(sel, name) / max(1, len(sel)),
                            "bad": sum(r[f"bad_{name}"] for r in sel),
                            "good": sum(r[f"good_{name}"] for r in sel)}
        found = [r for r in rows if r[f"found_{name}"]]
        lost = [r for r in rows if not r[f"found_{name}"]]
        # Check of the answer: the returned commit is bad and its parent is good. Every
        # candidate has one parent, so a wrong commit always fails it (see the paper).
        extra = sum(1 + (not r[f"returned_tested_{name}"]) for r in rows)
        out[name] = {"found": cell(found), "lost": cell(lost), "all": cell(rows),
                     "found_single_transition": sum(r["monotone"] for r in found),
                     "found_other": sum(not r["monotone"] for r in found),
                     "lost_bic_not_candidate": sum(not r["in_set"] for r in lost),
                     "lost_bic_candidate": sum(r["in_set"] for r in lost),
                     "check_extra_tests": extra,
                     "exact": {"bad": sum(r[f"bad_{name}"] for r in rows if r["monotone"]),
                               "good": sum(r[f"good_{name}"] for r in rows if r["monotone"])}}
    return out


def vote_sensitivity(bugs):
    """Recompute the stack votes with other parameters, from the cached function histories."""
    def votes(records, commits, decay=.1, power=lambda r: r["score"]):
        v = defaultdict(float)
        for r in records:
            for depth, sha in enumerate(r.get("history") or []):
                v[sha] += power(r) * (1 - decay) ** depth
        return [v[c] for c in commits]

    weights = {"header": 1.0, "call": 1.0, "free": .7, "alloc": .5, "aux": .3}
    raw = lambda r: 1 / (1 + r["rank"])
    common = lambda r: r["tier"] == "common"
    variants = {
        "published": {}, "decay 0": {"decay": 0.0}, "decay 0.05": {"decay": .05},
        "decay 0.2": {"decay": .2}, "decay 0.3": {"decay": .3},
        "every function votes 1": {"power": lambda r: 1.0},
        "equal section weights": {"power": lambda r: raw(r) * (.1 if common(r) else 1)},
        "shared code factor 0.01": {"power": lambda r: r["score"] * (.1 if common(r) else 1)},
        "shared code factor 0.5": {"power": lambda r: r["score"] * (5 if common(r) else 1)},
        "shared code factor 1": {"power": lambda r: r["score"] * (10 if common(r) else 1)},
    }
    history = {b["bug"]: json.loads((ROOT / f"project_repos/kbench/history/{b['bug']}.json")
                                    .read_text())["records"][:20] for b in bugs}
    for b in bugs:
        for r in history[b["bug"]]:
            expected = weights[r["section"]] * raw(r) * (.1 if common(r) else 1)
            assert abs(expected - r["score"]) < 1e-12
        rebuilt = votes(history[b["bug"]], b["commits"])
        assert np.allclose(rebuilt, b["votes"]), b["bug"]
    out = {}
    for label, options in variants.items():
        changed = [dict(b, votes=votes(history[b["bug"]], b["commits"], **options)) for b in bugs]
        rules = ("fonte", "control", "jev_x_fonte", "jev_bm25")
        rows = [r for r in table([b for b in changed if b["k"] is not None], rules)]
        mono = [r for r in rows if r["monotone"]]
        out[label] = {"mrr": mrr(rows, "fonte"), "tests": {n: total(mono, n) for n in rules},
                      "jev_bm25": paired(mono, "jev_bm25", "fonte"),
                      "jev_bm25_vs_control": paired(mono, "jev_bm25", "control"),
                      "jev_x_fonte": paired(mono, "jev_x_fonte", "fonte")}
    return out


def by_date(rows, dates, cutoffs):
    out = {}
    dated = [r for r in rows if r["bug"] in dates]
    for cut in cutoffs:
        for side, keep in (("before", lambda d: d < cut), ("from", lambda d: d >= cut)):
            sel = [r for r in dated if keep(dates[r["bug"]])]
            mono = [r for r in sel if r["monotone"]]
            in_set = [r for r in sel if r["in_set"]]
            out[f"{side} {cut}"] = {
                "bugs": len(sel), "in_set": len(in_set), "counted": len(mono),
                "mrr": {n: mrr(in_set, n) for n in ("jev", "jev_bm25", "fonte")},
                "mean": {n: total(mono, n) / len(mono) for n in ("fonte", "control", "jev_bm25", "jev_x_fonte")},
                "jev_bm25_vs_fonte": paired(mono, "jev_bm25", "fonte"),
                "jev_bm25_vs_control": paired(mono, "jev_bm25", "control"),
                "jev_x_fonte_vs_fonte": paired(mono, "jev_x_fonte", "fonte")}
    mono = [r for r in dated if r["monotone"]]
    t = [datetime.fromisoformat(dates[r["bug"]]).timestamp() for r in mono]
    out["trend"] = {ref: spearman_ci(t, diffs(mono, "jev_bm25", ref)) for ref in ("fonte", "control")}
    in_set = [r for r in dated if r["in_set"]]
    out["trend"]["jev_reciprocal_rank"] = spearman_ci(
        [datetime.fromisoformat(dates[r["bug"]]).timestamp() for r in in_set],
        [1 / r["rank_jev"] for r in in_set])
    out["range"] = [min(dates[r["bug"]] for r in dated), max(dates[r["bug"]] for r in dated)]
    out["dated"] = len(dated)
    return out


# ---------------------------------------------------------------- main

def main():
    out = {}
    d4j, status = load_d4j()
    assert status == "real"
    sources = json.loads((OUT / "issue_sources.json").read_text())["scores"]
    for b in d4j:
        b["scores"] |= {s: sources[b["bug"]][s] for s in ("irfl", "bug2commit", "fblbert")}
    rows = table(d4j, RULES)
    saved = {r["bug"]: r for r in map(json.loads, (
        ROOT / "reports/final_scores/d4j_per_bug.jsonl").open())}
    assert all(r[f"tests_{n}"] == saved[r["bug"]][f"tests_{n}"] for r in rows
               for n in ("standard", "recency", "fonte", *JEV))
    project = {b["bug"]: b["bug"].split("-")[0] for b in d4j}
    issue = tuple(n for n in RULES if any(s in n for s in ("irfl", "bug2commit", "fblbert")))
    main_pairs = [(n, ref) for ref in ("fonte", "control", "standard") for n in (*JEV, *CLEF)]
    dev = [r for r in rows if "original130" in r["groups"]]
    free = [n for n in RULES if "jev" not in n and "clef" not in n]
    best_free = min(free, key=lambda n: (total(dev, n), -mrr(dev, n)))
    out["d4j"] = {
        "rules": {n: {"total": total(rows, n), "mean": total(rows, n) / len(rows),
                      "mrr": mrr(rows, n), "zero_total": sum(sum(weight(n, b)) == 0 for b in d4j),
                      "zero_intervals": sum(r[f"zero_{n}"] for r in rows)} for n in RULES},
        "best_model_free_on_130": best_free,
        "paired": pair_all(rows, (*JEV, *CLEF), ("standard", "fonte", "control", "jev")),
        "issue_paired": {f"jev_bm25 vs {n}": paired(rows, "jev_bm25", n) for n in issue if "jev" not in n}
        | {f"{a} vs {b}": paired(rows, a, b) for a, b in
           [("jev_x_fonte", f"{s}_x_fonte") for s in ("irfl", "bug2commit", "fblbert")]
           + [(f"jev_x_{s}", s) for s in ("irfl", "bug2commit", "fblbert")]
           + [("jev", s) for s in ("irfl", "bug2commit", "fblbert")]},
        "controls": {f"{a} vs {b}": paired(rows, a, b) for a, b in CONTROLS},
        "clustered": {f"{a} vs {b}": clustered(rows, project, a, b) for a, b in main_pairs},
        "subsets": subsets(rows, ("original130", "new76"),
                           ("standard", "fonte", "control", "irfl", "bug2commit", *JEV, *CLEF, "irfl_control"),
                           ("standard", "fonte", "control")),
        "issue_new76": {f"jev_bm25 vs {n}": paired([r for r in rows if "new76" in r["groups"]],
                                                   "jev_bm25", n) for n in ("irfl_control", best_free)},
        "length": length(rows, LENGTH_PAIRS), "overlap": error_overlap(rows, "jev", "fonte"),
        "reliability": {m: reliability(d4j, m) for m in ("jev", "clef")},
        "tuned": tuned_powers([b for b in d4j if "original130" in b["groups"]],
                              [b for b in d4j if "new76" in b["groups"]]),
        "model_agreement": agreement(d4j),
        "clues": clue_results(rows),
        "max_tests": {n: max(r[f"tests_{n}"] for r in rows) for n in RULES},
        "worse_than_fonte": {n: sum(diffs(rows, n, "fonte") < 0) .item() for n in JEV}}
    out["clef_runtime"] = clef_runtime(CLEF_D4J, "jev_scores.json", "cache_ollama_v2")
    print("Defects4J done", flush=True)

    bugs, status = load_kbench()
    assert status == "real"
    out["clef_runtime_kernel"] = clef_runtime(CLEF_KB, "scores.json", "cache_ollama")
    krows = table(bugs, KERNEL_RULES)
    mono, in_set = [r for r in krows if r["monotone"]], [r for r in krows if r["in_set"]]
    meta, commit_dates = kernel_meta()
    dates = {b: commit_dates[f] for b, m in meta.items()
             for f in m["labels"]["fix_commits"][:1] if f in commit_dates}
    subsystem = {b: (m["inputs"]["subsystems"] or ["none"])[0] for b, m in meta.items()}
    ids = {b["bug"] for b in bugs}
    cause = [m["labels"] for b, m in meta.items() if b in ids and m["labels"]["syzbot_cause"]]
    group = {"exact count": mono, "no single transition": [r for r in in_set if not r["monotone"]],
             "BIC not a candidate": [r for r in krows if not r["in_set"]]}
    by_bug = {b["bug"]: b for b in bugs}
    describe = lambda sel: {
        "bugs": len(sel), "median_N": st.median(r["N"] for r in sel),
        "median_max_score": st.median(max(by_bug[r["bug"]]["scores"]["jev"]) for r in sel),
        "median_mean_score": st.median(st.fmean(by_bug[r["bug"]]["scores"]["jev"]) for r in sel),
        "newest_is_bic": sum(by_bug[r["bug"]]["k"] == 0 for r in sel),
        "mrr_jev": mrr(sel, "jev") if sel[0]["in_set"] else None,
        "mrr_fonte": mrr(sel, "fonte") if sel[0]["in_set"] else None}
    graph = [json.loads(line) for line in (OUT / "kernel_graph_per_bug.jsonl").open()]
    out["kernel"] = {
        "rules": {n: {"total": total(mono, n), "mean": total(mono, n) / len(mono), "mrr": mrr(in_set, n),
                      "zero_total": sum(sum(weight(n, b)) == 0 for b in bugs),
                      "zero_intervals": sum(r[f"zero_{n}"] for r in krows)} for n in KERNEL_RULES},
        "paired": pair_all(mono, (*JEV, *CLEF), ("standard", "fonte", "control", "jev")),
        "controls": {f"{a} vs {b}": paired(mono, a, b) for a, b in CONTROLS},
        "clustered": {f"{a} vs {b}": clustered(mono, subsystem, a, b) for a, b in main_pairs},
        "subsets": subsets(krows, ("pilot100", "heldout200", "new215"),
                           ("standard", "fonte", "control", *JEV, *CLEF), ("standard", "fonte", "control")),
        "end_to_end": end_to_end(krows, KERNEL_RULES),
        "groups": {k: describe(v) for k, v in group.items()},
        "length": length(mono, LENGTH_PAIRS), "overlap": error_overlap(krows, "jev", "fonte"),
        "reliability": {m: reliability([b for b in bugs if b["k"] is not None], m) for m in ("jev", "clef")},
        # Development: pilot and held-out bugs. Test: the remaining bugs. Exact counts only.
        "tuned": tuned_powers([b for b in bugs if b["k"] is not None and b["monotone"] and "new215" not in b["groups"]],
                              [b for b in bugs if b["k"] is not None and b["monotone"] and "new215" in b["groups"]]),
        "model_agreement": agreement(bugs),
        "sensitivity": vote_sensitivity(bugs),
        "dates": by_date(krows, {b: d for b, d in dates.items() if b in ids},
                         ("2025-01-01", "2025-07-01", "2026-01-01")),
        "syzbot_cause": {"bugs": len(cause), "agrees_with_fixes_tag": sum(
            c["syzbot_cause"].startswith(c["fixes"][0]["sha_prefix"]) for c in cause)},
        "graph": {"bugs": len(graph), "rules": {n: {
            "total": total(graph, n), "mean": total(graph, n) / len(graph),
            "bad": sum(r[f"bad_{n}"] for r in graph)} for n in KERNEL_RULES},
            "paired": pair_all(graph, (*JEV, *CLEF), ("standard", "fonte", "control")),
            "by_order": {str(m): {n: total([r for r in graph if r["monotone"] == m], n)
                                  / sum(r["monotone"] == m for r in graph) for n in KERNEL_RULES}
                         for m in (True, False)}},
        "max_tests": {n: max(r[f"tests_{n}"] for r in mono) for n in KERNEL_RULES},
        "worse_than_fonte": {n: sum(diffs(mono, n, "fonte") < 0).item() for n in JEV}}
    held = json.loads((ROOT / "reports/kbench/heldout_200/summary.json").read_text())
    out["registered"] = held["paired_monotone"]

    # Break-even: scoring time (or cost) per bug over tests saved per bug.
    jev_d4j = json.loads((D4J / "progress.json").read_text())["elapsed_seconds"]
    run = json.loads((KBENCH / "progress.json").read_text())
    rate = run["elapsed_seconds"] / run["completed_tasks"]
    kernel_seconds = rate * sum(r["N"] for r in mono)
    clef_kernel = out["clef_runtime_kernel"]
    clef_seconds = (KERNEL_GPU_SPEEDUP * clef_kernel["busy_seconds"] / clef_kernel["requests"]
                    * sum(r["N"] for r in mono))
    even = lambda seconds, saved: seconds / saved if saved > 0 else None
    out["break_even_seconds"] = {
        "Jev, Defects4J": {"scoring_seconds": jev_d4j, "bugs": len(rows), **{
            f"{n} vs {ref}": even(jev_d4j, diffs(rows, n, ref).sum()) for n in ("jev_bm25", "jev_x_fonte")
            for ref in ("standard", "fonte", "control")}},
        "Clef Flash, Defects4J": {"scoring_seconds": out["clef_runtime"]["busy_seconds"], "bugs": len(rows), **{
            f"{n} vs {ref}": even(out["clef_runtime"]["busy_seconds"], diffs(rows, n, ref).sum())
            for n in ("clef_bm25", "clef_x_fonte") for ref in ("standard", "fonte", "control")}},
        "Jev, kernel": {"scoring_seconds": kernel_seconds, "bugs": len(mono), **{
            f"{n} vs {ref}": even(kernel_seconds, diffs(mono, n, ref).sum()) for n in ("jev_bm25", "jev_x_fonte")
            for ref in ("standard", "fonte", "control")}},
        "Clef Flash, kernel": {"scoring_seconds": clef_seconds, "bugs": len(mono), **{
            f"{n} vs {ref}": even(clef_seconds, diffs(mono, n, ref).sum()) for n in ("clef_bm25", "clef_x_fonte")
            for ref in ("standard", "fonte", "control")}}}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    (OUT / "d4j_per_bug.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (OUT / "kernel_per_bug.jsonl").write_text("".join(json.dumps(r) + "\n" for r in krows))
    print("wrote", OUT / "summary.json")


# (rule, its matched control): the control has the same shaping and no model score.
CONTROLS = (("jev", "fonte"), ("jev2", "fonte2"), ("jev3", "fonte3"), ("jev_r", "fonte_r"),
            ("jev_cubic", "fonte_cubic"), ("jev_ln", "fonte_ln"), ("jev_rms", "fonte_rms"),
            ("jev_t", "fonte_t"), ("jev_t_r", "control"), ("jev_bm25", "fonte_bm25"), ("jev_bm25", "bm25_r"), ("jev_bm25", "control"),
            ("jev_x_fonte", "fonte2"), ("jev_x_fonte", "fonte_t"), ("jev_x_fonte", "control"),
            ("jev_cubic", "control"), ("jev_ln", "control"), ("jev_rms", "control"),
            ("jev_cubic", "recency"), ("jev3", "jev"), ("jev3", "fonte"), ("jev_r", "jev"),
            ("jev_cubic", "jev3"), ("jev_cubic", "jev_r"), ("control", "fonte"),
            ("jev_odds", "jev"), ("jev_odds", "fonte"), ("jev_odds_r", "jev_cubic"),
            ("clef_bm25", "bm25_r"), ("clef_x_fonte", "fonte_t"))
LENGTH_PAIRS = (("jev_cubic", "jev"), ("jev3", "jev"), ("jev_bm25", "fonte"), ("jev_bm25", "control"))

if __name__ == "__main__":
    main()
