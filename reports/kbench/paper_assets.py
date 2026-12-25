"""Paper tables and figures for the Linux kernel (Live-kBench) generalization study.

Offline; no model calls. Reads the frozen artifacts and writes LaTeX tables,
CSV data and PDF/PNG figures in the style of the Defects4J results.

Inputs (all must already exist):
- reports/kbench/heldout_200/          pre-registered held-out run (scores, labels, ledger)
- reports/kbench/pilot_sample_100/     pilot run (cost only)
- reports/kbench/stack_audit/          offline audit, all 603 bugs (top 1..20)
- reports/kbench/all_functions/        offline audit, every ranked function
- project_repos/kbench/                bugs.jsonl and history caches
- reports/jevbisect/cache/             response cache (per-call latency)

Outputs: reports/kbench/paper/{tables,figures,data}/ and captions.json.

    python -m reports.kbench.paper_assets
"""

import argparse
import bisect
import collections
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np

from jevbisect import kbench, stacktrace
from jevbisect.kbench_pilot import (METHODS, PRIMARY, BOOTSTRAP_SAMPLES, PRICE_PER_MILLION,
                                    method_scores, paired)

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT / "reports" / "kbench"
HELDOUT = KB / "heldout_200"
PILOT = KB / "pilot_sample_100"
AUDIT = KB / "stack_audit"
ALLF = KB / "all_functions"
DATA_DIR = ROOT / "project_repos" / "kbench"
REPO = ROOT / "project_repos" / "linux.git"
CACHE = ROOT / "reports" / "jevbisect" / "cache"
EXAMPLE_BUG = "a62d3ca922cfa63e21ca76e7600447e69326c8be"  # Bluetooth mgmt UAF, BIC at index 11.

LABEL = {"standard": "Standard (uniform halving)", "recency": "Recency ($1/r$)",
         "fonte_stack": "Fonte stack votes", "fonte_uniform": "Fonte uniform votes",
         "jev": "Jev (direct)", "jev_cubic_recency": "Jev$^3/r$", "jev_x_stack": "Jev $\\times$ stack votes"}
PLAIN = {"standard": "Standard", "recency": "Recency (1/r)", "fonte_stack": "Fonte stack votes",
         "fonte_uniform": "Fonte uniform votes", "jev": "Jev (direct)",
         "jev_cubic_recency": "Jev³/r", "jev_x_stack": "Jev × stack votes"}
FIG_METHODS = ("standard", "fonte_stack", "jev", "jev_cubic_recency", "jev_x_stack")

# Style shared with reports/paper_results/figures.py.
INK, MUTED, RULE = "#132D42", "#405970", "#DCE5EB"
NAVY, BLUE, TEAL, ORANGE, RED, VIOLET, GOLD = ("#264454", "#2264A9", "#007B6D", "#BE5D11",
                                               "#B72738", "#764A9C", "#9E7123")
COLOR = {"standard": "#667989", "recency": GOLD, "fonte_stack": BLUE, "fonte_uniform": "#103E70",
         "jev": TEAL, "jev_cubic_recency": "#00574E", "jev_x_stack": VIOLET}


def style():
    font = "Lato" if any(f.name == "Lato" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": font, "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#B5C4CE", "axes.labelcolor": INK, "text.color": INK,
        "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y", "grid.color": RULE,
        "grid.linewidth": .6, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "ytick.major.size": 0, "xtick.major.size": 2.5,
        "legend.fontsize": 8.2, "legend.frameon": False, "lines.linewidth": 1.6,
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.hashsalt": "kbench-20261221", "figure.facecolor": "white",
        "savefig.facecolor": "white"})


def jsonl(path):
    return [json.loads(line) for line in Path(path).open()]


def pct(values, q):
    return float(np.percentile(values, q))  # Linear interpolation, as in the paper.


def fmt(value, digits=2):
    return f"{value:.{digits}f}"


# ---------------------------------------------------------------- loading

def load_heldout():
    """Per-bug rows with raw method scores and labels (held-out run)."""
    rows = []
    for row in jsonl(HELDOUT / "per_bug.jsonl"):
        folder = HELDOUT / "bugs" / row["bug"]
        dataset = json.loads((folder / "input.json").read_text())
        labels = json.loads((folder / "input.labels.json").read_text())
        scores = json.loads((folder / "jev_scores.json").read_text())
        jev = [c["score"] for c in scores["commits"]]
        rows.append(dict(row, labels=labels, raw=method_scores(dataset, jev),
                         shas=[c["sha"] for c in dataset["commits"]],
                         hashes=[c["request_hash"] for c in scores["commits"]],
                         subjects=[c["message"].splitlines()[0] if c["message"] else ""
                                   for c in dataset["commits"]]))
    return rows


# ---------------------------------------------------------------- metrics

def expected_rr(scores, k):
    """Expected reciprocal rank of index k, with ties broken uniformly at random."""
    greater = sum(s > scores[k] for s in scores)
    tied = sum(s == scores[k] for s in scores)
    return statistics.fmean(1 / r for r in range(greater + 1, greater + tied + 1))


def within_auc(scores, k):
    """Probability that the BIC outranks a random other candidate (ties count half)."""
    others = [s for i, s in enumerate(scores) if i != k]
    return statistics.fmean(1.0 if scores[k] > s else 0.5 if scores[k] == s else 0.0
                            for s in others)


def weight_share(scores, k):
    total = sum(scores)
    return scores[k] / total if total else 1 / len(scores)


def pooled_auc(pos, neg):
    neg = sorted(neg)
    return statistics.fmean((bisect.bisect_left(neg, p)
                             + 0.5 * (bisect.bisect_right(neg, p) - bisect.bisect_left(neg, p)))
                            / len(neg) for p in pos)


# ---------------------------------------------------------------- output helpers

class Writer:
    def __init__(self, out):
        self.out = out
        for sub in ("tables", "figures", "data"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        self.captions = {}

    def csv(self, name, header, rows):
        with (self.out / "data" / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)

    def table(self, name, caption, label, spec, header, body, wide=False, note=None):
        env = "table*" if wide else "table"
        lines = [f"\\begin{{{env}}}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
                 f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                 f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(header) + " \\\\",
                 "\\midrule"]
        for row in body:
            lines.append("\\midrule" if row == "MIDRULE" else " & ".join(row) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        if note:
            lines.append(f"\\\\[2pt]\\parbox{{\\linewidth}}{{\\footnotesize {note}}}")
        lines.append(f"\\end{{{env}}}")
        (self.out / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n")
        self.captions[f"tables/{name}.tex"] = {"label": label, "caption": caption}

    def figure(self, fig, name, caption, label):
        for ext in ("pdf", "png"):
            fig.savefig(self.out / "figures" / f"{name}.{ext}", dpi=300 if ext == "png" else None,
                        bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
        plt.close(fig)
        self.captions[f"figures/{name}.pdf"] = {"label": label, "caption": caption}


# ---------------------------------------------------------------- tables

def table_funnel(w):
    audit = json.loads((AUDIT / "summary.json").read_text())
    audit_rows = jsonl(AUDIT / "per_bug.jsonl")
    valid = [r for r in audit_rows if r.get("bic_ancestor_of_anchor") and not r.get("fix_in_anchor")
             and r.get("cand_top5") is not None]
    in_cap = sum(2 <= r["cand_top5"] <= 150 for r in valid)
    sel = json.loads((HELDOUT / "selection.json").read_text())["counts"]
    held = jsonl(HELDOUT / "per_bug.jsonl")
    bugs = kbench.load(DATA_DIR / "bugs.jsonl")
    fixed = sum(1 for b in bugs if b["status"] == "fixed")
    single = len(kbench.select(bugs))
    if single != audit["bugs"]:
        raise SystemExit("audit does not cover the selected bugs")
    missing = collections.Counter(r["crash_tree"] for r in audit_rows
                                  if r.get("status") == "anchor missing")
    in_clone = single - sum(missing.values())
    steps = [
        ("Live-kBench bugs", len(bugs), ""),
        ("Fixed", fixed, ""),
        ("Exactly one \\texttt{Fixes:} tag", single, "label = tagged commit"),
        ("Crash commit in the clone", in_clone,
         f"{sum(missing.values())} missing ({missing['next/linux-next']} linux-next)"),
        ("Fix not already in the crash commit (valid)", len(valid), "fix in crash commit: "
         f"{audit['status']['fix already in crash commit']}"),
        ("Top-5 candidate set of 2--150 commits", in_cap, "size filter (no labels)"),
        ("Pilot bugs excluded, then sampled (held-out)", sel["sampled"],
         f"seed 20261221; {sel['within_candidate_cap']} eligible"),
        ("BIC in the candidate set", sum(r["bic_in_candidates"] for r in held), "evaluation only"),
        ("Single good-to-bad transition (monotone)", sum(bool(r["monotone"]) for r in held),
         "simulation exact"),
    ]
    w.csv("funnel", ["step", "bugs", "note"], steps)
    body = [[name, str(n), note] for name, n, note in steps]
    w.table("k01_funnel", "Linux kernel bugs from Live-kBench (syzbot). Each step keeps the bugs "
            "that pass it. Labels are used only as declared validity checks and for evaluation.",
            "tab:kbench-funnel", "lrl", ["Step", "Bugs", "Note"], body, wide=True)
    return dict(steps=steps)


def table_recall(w):
    rows = [r for r in jsonl(ALLF / "per_bug.jsonl") if "error" not in r]
    held = {r["bug"] for r in jsonl(HELDOUT / "per_bug.jsonl")}
    usage = json.loads((HELDOUT / "run_usage.json").read_text())
    usd_per_call = usage["estimated_success_cost_usd"] / usage["successful_api_calls"]
    audit = {r["bug_id"]: r for r in jsonl(AUDIT / "per_bug.jsonl")}
    out, body = [], []
    for k in (1, 3, 5, 10, 20, "all"):
        key = f"cand_{k}" if k in (5, 10, 20, "all") else None
        if key:
            sizes = [r[key] for r in rows]
            hits = [r[f"hit_{k}"] for r in rows]
        else:
            sizes = [audit[r["bug_id"]][f"cand_top{k}"] for r in rows]
            hits = [audit[r["bug_id"]][f"hit_top{k}"] for r in rows]
        held_hits = sum(h for r, h in zip(rows, hits) if r["bug_id"] in held)
        rec = dict(k=str(k), bugs=len(rows), bic_in_set=sum(hits), recall=sum(hits) / len(rows),
                   mean=statistics.fmean(sizes), median=statistics.median(sizes), p90=pct(sizes, 90),
                   max=max(sizes), total=sum(sizes), over_150=sum(s > 150 for s in sizes),
                   heldout_bic_in_set=held_hits, est_cost_usd=sum(sizes) * usd_per_call)
        out.append(rec)
        body.append([str(k), f"{rec['bic_in_set']} ({100 * rec['recall']:.0f}\\%)",
                     f"{rec['mean']:.1f}", f"{rec['median']:g}", f"{rec['p90']:.0f}",
                     str(rec["max"]), str(rec["over_150"]), f"\\${rec['est_cost_usd']:.2f}"])
    w.csv("recall_by_top", list(out[0]), [list(r.values()) for r in out])
    w.table("k02_recall", "BIC recall and candidate-set size by the number of stack functions "
            "whose \\texttt{git log -L} histories form the candidate set (516 valid bugs, before the "
            "size filter). Cost is the Jev input cost to score every candidate, at the held-out "
            "rate per call. The full evaluation uses the top 20.",
            "tab:kbench-recall", "lrrrrrrr",
            ["Functions", "BIC in set", "Mean", "Median", "p90", "Max", ">150", "Cost"], body)
    return out


def miss_breakdown(held_rows, w):
    bugs = {b["bug_id"]: b for b in kbench.load(DATA_DIR / "bugs.jsonl")}
    audit = {r["bug_id"]: r for r in jsonl(AUDIT / "per_bug.jsonl")}
    groups = collections.OrderedDict([
        ("rank", ("In the history of a stack function ranked 6--20",
                  "Correct function, ranked too low")),
        ("top5file", ("Touches a top-5 stack file, outside those functions",
                      "Structs, helpers, a feature's first commit")),
        ("stackfile", ("Touches only a lower-ranked stack file", "As above, less suspicious file")),
        ("fixfile", ("Touches no stack file, but a file the fix changed",
                     "Cause in code the crash never ran through")),
        ("neither", ("Touches neither a stack file nor a fixed file",
                     "Config and enabling commits, old changes")),
    ])
    counts = collections.Counter()
    per_bug = []
    for row in held_rows:
        if row["bic_in_candidates"]:
            continue
        bug, aud = bugs[row["bug"]], audit[row["bug"]]
        ranked = stacktrace.suspicious_functions(bug["inputs"]["crash_report"])["functions"]
        out = subprocess.run(["git", "-C", str(REPO), "show", "--no-renames", "--format=",
                              "--name-only", aud["bic"]], capture_output=True, text=True, check=True)
        files = set(out.stdout.split())
        rank = aud["bic_function_rank"]
        if rank is not None and 5 <= rank < 20:
            group = "rank"
        elif files & {f["file"] for f in ranked[:5]}:
            group = "top5file"
        elif files & {f["file"] for f in ranked}:
            group = "stackfile"
        elif files & set(bug["labels"]["patch_files"]):
            group = "fixfile"
        else:
            group = "neither"
        counts[group] += 1
        per_bug.append([row["bug"], aud["bic"], group])
    total = sum(counts.values())
    w.csv("missed_bics", ["bug", "bic", "group"], per_bug)
    body = [[name, str(counts[key]), f"{100 * counts[key] / total:.0f}\\%", what]
            for key, (name, what) in groups.items()]
    body += ["MIDRULE", ["Total", str(total), "100\\%", ""]]
    w.table("k07_misses", f"Why {total} of 200 held-out BICs are outside the top-5 candidate set. "
            "Each BIC is placed in the first matching group. The first three groups are reachable "
            "with broader failure-only candidate sets; the last two are not reachable from stack "
            "locality.", "tab:kbench-misses", "lrrl", ["Group", "BICs", "Share", "Typical cause"],
            body, wide=True)
    return {k: counts[k] for k in groups}, groups


def table_mass(rows, w):
    in_set = [r for r in rows if r["bic_index"] is not None]
    result, body = {}, []
    for m in METHODS:
        shares = [100 * weight_share(r["raw"][m], r["bic_index"]) for r in in_set]
        above = [weight_share(r["raw"][m], r["bic_index"]) > 1 / r["candidates"] + 1e-12
                 for r in in_set]
        mrr = [expected_rr(r["raw"][m], r["bic_index"]) for r in in_set]
        auc = [within_auc(r["raw"][m], r["bic_index"]) for r in in_set]
        rec = dict(method=m, n=len(in_set), mean=statistics.fmean(shares),
                   median=statistics.median(shares), p05=pct(shares, 5), p95=pct(shares, 95),
                   above_uniform=100 * sum(above) / len(in_set), mrr=statistics.fmean(mrr),
                   auc=statistics.fmean(auc))
        result[m] = rec
    best = max((m for m in METHODS), key=lambda m: result[m]["mean"])
    best_mrr = max((m for m in METHODS), key=lambda m: result[m]["mrr"])
    for m in METHODS:
        rec = result[m]
        mean = f"\\textbf{{{rec['mean']:.2f}}}" if m == best else f"{rec['mean']:.2f}"
        mrr = f"\\textbf{{{rec['mrr']:.3f}}}" if m == best_mrr else f"{rec['mrr']:.3f}"
        body.append([LABEL[m], mean, fmt(rec["median"]), fmt(rec["p05"]), fmt(rec["p95"]),
                     fmt(rec["above_uniform"], 1), mrr, f"{rec['auc']:.3f}"])
    w.csv("bic_weight_mass", list(result["jev"]), [list(r.values()) for r in result.values()])
    w.table("k03_mass", f"Percentage of normalized weight allocated to the BIC on the "
            f"{len(in_set)} held-out kernel bugs whose BIC is a candidate (top-5 stack-function "
            f"histories, median {statistics.median(r['candidates'] for r in in_set):g} "
            "candidates). Above uniform is the share of bugs with $w_k>1/N$. "
            "MRR uses the expected rank under random tie breaking; AUC is the within-bug "
            "probability that the BIC outscores another candidate.",
            "tab:kbench-mass", "lrrrrrrr",
            ["Method", "\\shortstack{Mean\\\\(\\%)}", "\\shortstack{Median\\\\(\\%)}",
             "\\shortstack{p05\\\\(\\%)}", "\\shortstack{p95\\\\(\\%)}",
             "\\shortstack{Above\\\\uniform (\\%)}", "MRR", "AUC"], body, wide=True)
    return result


def table_tests(rows, w):
    mono = [r for r in rows if r["bic_in_candidates"] and r["monotone"]]
    in_set = [r for r in rows if r["bic_in_candidates"]]
    result, body = {}, []
    for m in METHODS:
        tests = [r[f"tests_{m}"] for r in mono]
        rec = dict(method=m, n=len(tests), mean=statistics.fmean(tests),
                   median=statistics.median(tests), p95=pct(tests, 95), max=max(tests),
                   total=sum(tests), found_in_set=sum(r[f"found_{m}"] for r in in_set),
                   n_in_set=len(in_set), found_all=sum(r.get(f"found_{m}", False) for r in rows),
                   n_all=len(rows))
        result[m] = rec
    best = min(METHODS, key=lambda m: result[m]["mean"])
    for m in METHODS:
        rec = result[m]
        mean = f"\\textbf{{{rec['mean']:.3f}}}" if m == best else f"{rec['mean']:.3f}"
        total = f"\\textbf{{{rec['total']}}}" if m == best else str(rec["total"])
        body.append([LABEL[m], mean, f"{rec['median']:g}", fmt(rec["p95"]), str(rec["max"]), total,
                     f"{rec['found_in_set']}/{rec['n_in_set']}", f"{rec['found_all']}/{rec['n_all']}"])
    w.csv("tests", list(result["jev"]), [list(r.values()) for r in result.values()])
    w.table("k04_tests", f"Number of simulated commit inspections (tests) on the {len(mono)} held-out "
            "kernel bugs whose BIC is a candidate and whose candidate order has a single "
            "good-to-bad transition. Endpoint checks are excluded. Found counts the bugs where the "
            "search returns the BIC: among the bugs with the BIC in the set (ancestry oracle, "
            "including non-monotone orders) and end to end over all 200 sampled bugs.",
            "tab:kbench-tests", "lrrrrrrr",
            ["Method", "Mean", "Median", "p95", "Max.", "Total", "\\shortstack{Found\\\\(in set)}",
             "\\shortstack{Found\\\\(all)}"], body, wide=True)
    return result


def table_paired(rows, w):
    mono = [r for r in rows if r["bic_in_candidates"] and r["monotone"]]
    # Standard vs Fonte would only mirror Fonte vs Standard, so it is listed once.
    pairs = [(m, ref) for ref in ("fonte_stack", "standard") for m in METHODS
             if m not in (ref, "standard") and not (ref == "standard" and m == "fonte_uniform")]
    out, body = [], []
    primary = {f"{a} vs {b}" for a, b in PRIMARY}
    last_ref = None
    for m, ref in pairs:
        if last_ref and ref != last_ref:
            body.append("MIDRULE")
        last_ref = ref
        p = paired(mono, m, ref)
        tag = f"{m} vs {ref}"
        out.append(dict(method=m, reference=ref, primary=tag in primary, **{
            k: v for k, v in p.items() if k != "ci95"}, ci_low=p["ci95"][0], ci_high=p["ci95"][1]))
        name = LABEL[m] + ("$^{\\dagger}$" if tag in primary else "")
        body.append([name, f"vs {PLAIN[ref]}", f"{p['mean_saved']:+.2f}",
                     f"[{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}]",
                     f"{p['wins']}/{p['ties']}/{p['losses']}", f"{p['sign_test_p']:.2g}"])
    w.csv("paired_effects", list(out[0]), [list(r.values()) for r in out])
    w.table("k05_paired", f"Tests saved per bug relative to a reference on the {len(mono)} monotone "
            "held-out bugs (positive = fewer tests). 95\\% percentile bootstrap intervals "
            f"({BOOTSTRAP_SAMPLES:,} resamples); W/T/L counts bugs; $p$ is the two-sided exact sign "
            "test with ties dropped. $^{\\dagger}$Pre-registered primary comparisons.",
            "tab:kbench-paired", "llrrrr",
            ["Method", "Reference", "Saved", "95\\% CI", "W/T/L", "$p$"], body, wide=True)
    return out


def table_quality(rows, w):
    in_set = [r for r in rows if r["bic_index"] is not None]
    pos, neg, bins = [], [], collections.defaultdict(lambda: [0, 0, 0.0])
    for r in in_set:
        for i, s in enumerate(r["raw"]["jev"]):
            y = int(i == r["bic_index"])
            (pos if y else neg).append(s)
            b = bins[min(int(s * 10), 9)]
            b[0] += 1
            b[1] += y
            b[2] += s
    scores = pos + neg
    labels = [1] * len(pos) + [0] * len(neg)
    brier = statistics.fmean((s - y) ** 2 for s, y in zip(scores, labels))
    base = len(pos) / len(scores)
    brier_ref = statistics.fmean((base - y) ** 2 for y in labels)
    ece = sum(abs(b[1] - b[2]) for b in bins.values()) / len(scores)
    rec = dict(bugs=len(in_set), commits=len(scores), bic_rate=base, brier=brier,
               brier_base_rate=brier_ref, brier_skill=1 - brier / brier_ref,
               auc_pooled=pooled_auc(pos, neg), ece=ece, mean_bic=statistics.fmean(pos),
               mean_other=statistics.fmean(neg), median_bic=statistics.median(pos),
               median_other=statistics.median(neg),
               share_bic_ge_05=sum(p >= .5 for p in pos) / len(pos),
               share_other_ge_05=sum(n >= .5 for n in neg) / len(neg))
    w.csv("jev_calibration_bins", ["bin_low", "count", "bics", "mean_score", "bic_rate"],
          [[k / 10, b[0], b[1], b[2] / b[0], b[1] / b[0]] for k, b in sorted(bins.items())])
    w.csv("jev_score_quality", list(rec), [list(rec.values())])
    body = [["Candidate commits (bugs)", f"{rec['commits']:,} ({rec['bugs']})"],
            ["BIC base rate", f"{100 * base:.2f}\\%"],
            ["Mean Noul, BIC / other", f"{rec['mean_bic']:.3f} / {rec['mean_other']:.3f}"],
            ["Noul $\\geq 0.5$, BIC / other",
             f"{100 * rec['share_bic_ge_05']:.1f}\\% / {100 * rec['share_other_ge_05']:.1f}\\%"],
            ["Pooled AUC", f"{rec['auc_pooled']:.3f}"],
            ["Brier score (base-rate reference)", f"{brier:.4f} ({brier_ref:.4f})"],
            ["Expected calibration error (10 bins)", f"{ece:.3f}"]]
    w.table("k06_quality", "Discrimination and calibration of the Jev Noul score as a probability "
            "that a candidate is the BIC, pooled over the held-out bugs whose BIC is a candidate. "
            "The question asks whether the commit explains the reported symptom, so scores are "
            "not calibrated to the one-BIC-per-bug base rate.", "tab:kbench-quality", "lr",
            ["Measure", "Value"], body)
    return rec, bins


def table_cost(w):
    out, body = [], []
    for name, folder in (("Pilot (100 bugs)", PILOT), ("Held-out (200 bugs)", HELDOUT)):
        usage = json.loads((folder / "run_usage.json").read_text())
        ledger = jsonl(folder / "usage_ledger.jsonl")
        latency = []
        for entry in ledger:
            path = CACHE / f"{entry['request_hash']}.json"
            if path.exists():
                value = json.loads(path.read_text()).get("elapsed_seconds")
                if value is not None:
                    latency.append(value)
        times = sorted(datetime.fromisoformat(e["time"]) for e in ledger)
        wall = (times[-1] - times[0]).total_seconds() if times else 0
        per_bug = collections.Counter()
        for e in ledger:
            per_bug[e["bug"]] += e["input_tokens"] or 0
        rec = dict(run=name, calls=usage["successful_api_calls"],
                   failed=usage["failed_or_unknown_usage_calls"],
                   input_tokens=usage["successful_input_tokens"],
                   tokens_per_call=usage["successful_input_tokens"] / usage["successful_api_calls"],
                   cost_usd=usage["estimated_success_cost_usd"],
                   cost_per_bug_usd=usage["estimated_success_cost_usd"] / len(per_bug),
                   latency_median_s=statistics.median(latency) if latency else None,
                   latency_p95_s=pct(latency, 95) if latency else None,
                   latency_n=len(latency), ledger_span_s=wall)
        out.append(rec)
        body.append([name, f"{rec['calls']:,}", f"{rec['tokens_per_call']:,.0f}",
                     f"\\${rec['cost_usd']:.3f}", f"\\${rec['cost_per_bug_usd']:.4f}",
                     f"{rec['latency_median_s']:.2f}" if latency else "--",
                     f"{rec['latency_p95_s']:.2f}" if latency else "--"])
    total = dict(calls=sum(r["calls"] for r in out), cost=sum(r["cost_usd"] for r in out))
    body += ["MIDRULE", ["Total", f"{total['calls']:,}", "", f"\\${total['cost']:.3f}", "", "", ""]]
    w.csv("cost", list(out[0]), [list(r.values()) for r in out])
    w.table("k08_cost", f"Jev scoring cost on the kernel runs (\\texttt{{jev-1.14.0}}, input "
            f"\\${PRICE_PER_MILLION}/M tokens; no request failed). Latency is the measured time of "
            "one scoring call; calls ran concurrently.", "tab:kbench-cost", "lrrrrrr",
            ["Run", "Calls", "Tokens/call", "Cost", "Cost/bug", "\\shortstack{Latency\\\\median (s)}",
             "\\shortstack{Latency\\\\p95 (s)}"], body, wide=True)
    return out


# ---------------------------------------------------------------- figures

def fig_tests_hist(rows, w):
    mono = [r for r in rows if r["bic_in_candidates"] and r["monotone"]]
    top = max(r[f"tests_{m}"] for r in mono for m in FIG_METHODS)
    xs = np.arange(0, top + 1)
    fig, ax = plt.subplots(figsize=(7.25, 2.8), layout="constrained")
    width = .8 / len(FIG_METHODS)
    for i, m in enumerate(FIG_METHODS):
        counts = [sum(r[f"tests_{m}"] == x for r in mono) for x in xs]
        mean = statistics.fmean(r[f"tests_{m}"] for r in mono)
        ax.bar(xs + (i - (len(FIG_METHODS) - 1) / 2) * width, counts, width=width,
               color=COLOR[m], edgecolor="white", lw=.25, label=f"{PLAIN[m]} (mean {mean:.2f})")
    ax.set_xticks(xs)
    ax.set_xlabel("Simulated tests per bug")
    ax.set_ylabel("Bugs")
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=7.8)
    w.figure(fig, "k01_tests_histogram",
             f"Distribution of simulated tests on the {len(mono)} monotone held-out kernel bugs. "
             "All methods search the same top-5 stack-function candidates.",
             "fig:kbench-tests")


def fig_paired(paired_rows, w):
    groups = [("fonte_stack", "vs Fonte stack votes"), ("standard", "vs standard bisection")]
    # Not sharey: the two panels list different methods, and shared ticks would relabel the left.
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.5), layout="constrained")
    order = [m for m in METHODS]
    for ax, (ref, title) in zip(axes, groups):
        items = [r for r in paired_rows if r["reference"] == ref]
        items.sort(key=lambda r: order.index(r["method"]))
        ys = np.arange(len(items))[::-1]
        for y, r in zip(ys, items):
            color = COLOR[r["method"]]
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, lw=2)
            ax.plot(r["mean_saved"], y, "D" if r["primary"] else "o", color=color, ms=6)
        ax.axvline(0, color=MUTED, lw=.8, ls=":")
        ax.set_yticks(ys)
        ax.set_yticklabels([PLAIN[r["method"]] + (" †" if r["primary"] else "") for r in items])
        ax.set_title(title)
        ax.set_xlabel("Tests saved per bug (95% CI)")
        ax.grid(axis="x", color=RULE)
        ax.grid(axis="y", visible=False)
    w.figure(fig, "k02_paired_effects",
             "Mean tests saved per bug with 95% bootstrap intervals on the monotone held-out kernel "
             "bugs. Positive values mean fewer tests than the reference. Diamonds (†) mark the "
             "pre-registered primary comparisons.", "fig:kbench-paired")


def fig_example(rows, w):
    row = next(r for r in rows if r["bug"] == EXAMPLE_BUG)
    k = row["bic_index"]
    panels = [("fonte_stack", "Fonte stack votes"), ("jev", "Jev Noul score"),
              ("jev_cubic_recency", "Jev³/r weight")]
    fig, axes = plt.subplots(3, 1, figsize=(7.25, 4.2), layout="constrained", sharex=True)
    xs = np.arange(row["candidates"])
    for ax, (m, title) in zip(axes, panels):
        values = row["raw"][m]
        if m == "jev_cubic_recency":
            total = sum(values)
            values = [v / total for v in values]
        share = 100 * weight_share(row["raw"][m], k)
        ax.bar(xs, values, color=[RED if i == k else COLOR[m] for i in xs], width=.75)
        ax.set_title(f"{title}   ·   BIC weight {share:.1f}%   ·   "
                     f"{row[f'tests_{m}']} tests", fontsize=9)
    axes[-1].set_xlabel("Candidate index (newest first)")
    axes[-1].set_xticks(xs[::2])
    w.figure(fig, "k03_example_scores",
             "Scores for the syzbot bug ``KASAN: slab-use-after-free Read in "
             f"mgmt_remove_adv_monitor_complete'' on its {row['candidates']} candidates, newest "
             f"first. Red marks the BIC (index {k}, ``Bluetooth: advmon offload MSFT remove "
             f"monitor''). Standard bisection needs {row['tests_standard']} tests.",
             "fig:kbench-example")


def fig_recall(recall, w):
    fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
    xs = [r["mean"] for r in recall]
    ys = [100 * r["recall"] for r in recall]
    ax.plot(xs, ys, "-o", color=TEAL, ms=4)
    for r, x, y in zip(recall, xs, ys):
        ax.annotate(f"top {r['k']}" if r["k"] != "all" else "all", (x, y),
                    textcoords="offset points", xytext=(4, -10), fontsize=7.5, color=MUTED)
    chosen = next(r for r in recall if r["k"] == "5")
    ax.plot(chosen["mean"], 100 * chosen["recall"], "D", color=RED, ms=6, zorder=3)
    ax.set_xlabel("Mean candidates per bug")
    ax.set_ylabel("BIC in candidate set")
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_ylim(0, 80)
    ax.grid(axis="x", color=RULE)
    w.figure(fig, "k04_recall_vs_size",
             "BIC recall against mean candidate-set size as more stack functions contribute their "
             "histories (516 valid bugs). The red diamond is the top-5 setting used in the study.",
             "fig:kbench-recall")


def fig_ranks(rows, w):
    in_set = [r for r in rows if r["bic_index"] is not None]
    fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
    for m in [x for x in METHODS if x != "standard"]:
        ranks = sorted(r[f"rank_{m}"] for r in in_set)
        xs = np.arange(1, 31)
        ys = [100 * sum(x <= c for x in ranks) / len(ranks) for c in xs]
        ax.step(xs, ys, where="post", color=COLOR[m], label=PLAIN[m],
                lw=2 if m.startswith("jev") else 1.2)
    ax.set_xlabel("BIC rank (worst rank on ties)")
    ax.set_ylabel("Bugs with BIC at or above rank")
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.legend(fontsize=6.8, loc="lower right")
    ax.grid(axis="x", color=RULE)
    w.figure(fig, "k05_bic_rank_cdf",
             f"Cumulative distribution of the BIC rank on the {len(in_set)} held-out kernel bugs "
             "whose BIC is a candidate.", "fig:kbench-ranks")


def fig_quality(rows, bins, w):
    in_set = [r for r in rows if r["bic_index"] is not None]
    pos = [r["raw"]["jev"][r["bic_index"]] for r in in_set]
    neg = [s for r in in_set for i, s in enumerate(r["raw"]["jev"]) if i != r["bic_index"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.25, 2.6), layout="constrained")
    edges = np.linspace(0, 1, 21)
    a.hist(neg, bins=edges, density=True, color="#667989", alpha=.75, label=f"Other ({len(neg):,})")
    a.hist(pos, bins=edges, density=True, color=RED, alpha=.65, label=f"BIC ({len(pos)})")
    a.set_xlabel("Jev Noul score")
    a.set_ylabel("Density")
    a.set_title("Score distribution")
    a.legend()
    keys = sorted(bins)
    mean = [bins[k][2] / bins[k][0] for k in keys]
    rate = [bins[k][1] / bins[k][0] for k in keys]
    size = [bins[k][0] for k in keys]
    b.plot([0, 1], [0, 1], color=MUTED, lw=.8, ls=":")
    b.scatter(mean, rate, s=[max(8, 60 * math.sqrt(n / max(size))) for n in size], color=TEAL)
    b.plot(mean, rate, color=TEAL, lw=1)
    b.set_xlabel("Mean Noul score in bin")
    b.set_ylabel("Share of candidates that are the BIC")
    b.set_title("Reliability")
    b.set_xlim(0, 1)
    b.set_ylim(0, 1)
    b.grid(axis="x", color=RULE)
    w.figure(fig, "k06_jev_score_quality",
             "Jev Noul scores for BICs and other candidates (left) and reliability by score decile "
             "(right; marker area grows with the number of candidates) on the held-out kernel bugs "
             "whose BIC is a candidate.", "fig:kbench-quality")


def fig_misses(counts, groups, w):
    fig, ax = plt.subplots(figsize=(7.25, 1.9), layout="constrained")
    colors = [TEAL, "#3C827C", "#7FB8B0", ORANGE, "#B72738"]
    left = 0
    for (key, (name, _)), color in zip(groups.items(), colors):
        n = counts[key]
        ax.barh([0], [n], left=left, color=color, edgecolor="white", label=f"{name} ({n})")
        ax.text(left + n / 2, 0, str(n), ha="center", va="center", color="white", fontsize=8,
                fontweight="bold")
        left += n
    ax.set_yticks([])
    ax.set_xlabel("Held-out BICs outside the top-5 candidate set")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -0.55), fontsize=7.5)
    ax.grid(axis="x", color=RULE)
    ax.grid(axis="y", visible=False)
    w.figure(fig, "k07_missed_bics",
             "Why held-out BICs are outside the candidate set. Teal groups are reachable with "
             "broader failure-only candidate sets; orange and red groups are not reachable from "
             "stack locality.", "fig:kbench-misses")


# ---------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=KB / "paper")
    args = parser.parse_args(argv)
    style()
    w = Writer(args.output)
    rows = load_heldout()
    if any(r["status"] != "complete" for r in rows):
        raise SystemExit("held-out run is incomplete")
    funnel = table_funnel(w)
    recall = table_recall(w)
    mass = table_mass(rows, w)
    tests = table_tests(rows, w)
    paired_rows = table_paired(rows, w)
    quality, bins = table_quality(rows, w)
    misses, groups = miss_breakdown(rows, w)
    cost = table_cost(w)
    fig_tests_hist(rows, w)
    fig_paired(paired_rows, w)
    fig_example(rows, w)
    fig_recall(recall, w)
    fig_ranks(rows, w)
    fig_quality(rows, bins, w)
    fig_misses(misses, groups, w)
    (args.output / "captions.json").write_text(json.dumps(w.captions, indent=2) + "\n")
    headline = {"funnel": funnel["steps"], "recall": recall, "mass": mass, "tests": tests,
                "paired": paired_rows, "quality": quality, "misses": misses, "cost": cost}
    (args.output / "data" / "headline.json").write_text(json.dumps(headline, indent=2) + "\n")
    print(json.dumps({"tables": sorted(k for k in w.captions if k.startswith("tables")),
                      "figures": sorted(k for k in w.captions if k.startswith("figures"))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
