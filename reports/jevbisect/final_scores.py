"""Final score set on both full datasets: Defects4J 206 and kBench full (515, top 20).

Offline; no model calls. Uses only saved scores, Fonte/stack votes, the requests
the models saw (for BM25) and labels (oracle only).

Scores (weights are normalized per bug; r = 1 for the newest candidate):
  standard      1                         plain bisection
  recency       1/r                       control
  fonte         v                         Fonte votes (kBench: crash-stack votes)
  jev           J                         SOBisect, direct normalization
  jev_cubic     J^3 / r
  jev_ln        J^(ln N) / r              length-adaptive power
  jev_rms       N^(J/RMS(J)) / r          length- and level-aware exponential
  jev_bm25      J^3 / r * (1 + BM25)      title BM25 over the visible patch
  jev_x_fonte   J * v

Second model (RQ3): when Clef Flash results exist, every Jev rule is also computed
with Clef Flash scores (clef, clef_cubic, ...). Clef requests are the Jev requests
with a different model name; their hashes are checked. Clef folders with PLACEHOLDER.txt
(reports/clef_placeholder.py) hold copies of the Jev scores and count as absent, so no
placeholder value reaches a table or a figure.

The kernel baseline uses Fonte's voting formula over crash-stack functions. It is not Fonte,
so the kernel outputs call it StackVote.

    python -m reports.jevbisect.final_scores
"""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

from jevbisect.bisection import search
from jevbisect.context import _terms
from jevbisect.kbench_pilot import paired
from jevbisect.scoring import request_key, requests_for
from reports.jevbisect.compare_diffs import visible_body

ROOT = Path(__file__).resolve().parents[2]
D4J = ROOT / "reports/jevbisect/benchmark_206_git_v2"
ORIGINAL = ROOT / "fonte/data/Defects4J/BIC_dataset/combined.csv"
KBENCH = ROOT / "reports/kbench/full_top20"
KB_HELDOUT = ROOT / "reports/kbench/heldout_200/per_bug.jsonl"
KB_PILOT = ROOT / "reports/kbench/pilot_sample_100/per_bug.jsonl"
VERSION = "issue-commit-v2"
MAX_REQUEST_BYTES = 18432
CLEF_MODEL = "clef-flash:9b-q8_0"
CLEF_D4J = ROOT / "reports/jevbisect/benchmark_206_git_v2_ollama/clef-flash_9b-q8_0"
CLEF_KB = ROOT / "reports/kbench/ollama/clef-flash_9b-q8_0_real"  # Without _real: placeholders.
MARKER = "PLACEHOLDER.txt"

RULES = ("", "_cubic", "_ln", "_rms", "_bm25", "_x_fonte")
METHODS = ("standard", "recency", "fonte", *(f"jev{r}" for r in RULES))
CLEF_METHODS = tuple(f"clef{r}" for r in RULES)
LABEL = {"standard": "Standard", "recency": "Recency", "fonte": "Fonte", "jev": "Jev (direct)",
         "jev_cubic": "Jev$^3/r$", "jev_ln": "Jev ln-scaled", "jev_rms": "Jev RMS-scaled",
         "jev_bm25": "Jev + BM25", "jev_x_fonte": "Jev $\\times$ Fonte"}
PLAIN = {"standard": "Standard", "recency": "Recency", "fonte": "Fonte", "jev": "Jev (direct)",
         "jev_cubic": "Jev³/r", "jev_ln": "Jev ln-scaled", "jev_rms": "Jev RMS-scaled",
         "jev_bm25": "Jev + BM25", "jev_x_fonte": "Jev × Fonte"}
FORMULA = {"standard": "1", "recency": "1/r", "fonte": "v", "jev": "J", "jev_cubic": "J³/r",
           "jev_ln": "J^(ln N)/r", "jev_rms": "N^(J/RMS(J))/r", "jev_bm25": "J³/r·(1+BM25)",
           "jev_x_fonte": "J·v"}
TEX_FORMULA = {"standard": "$1$", "recency": "$1/r$", "fonte": "$v$", "jev": "$J$",
               "jev_cubic": "$J^3/r$", "jev_ln": "$J^{\\ln N}/r$",
               "jev_rms": "$N^{J/\\mathrm{RMS}(J)}/r$", "jev_bm25": "$J^3/r\\,(1+\\mathrm{BM25})$",
               "jev_x_fonte": "$J\\,v$"}
STATUS = {"standard": "baseline", "recency": "control", "fonte": "baseline", "jev": "main method",
          "jev_cubic": "exploratory (D4J); pre-registered (kBench)", "jev_ln": "post hoc",
          "jev_rms": "post hoc", "jev_bm25": "exploratory", "jev_x_fonte": "pre-registered (kBench)"}
for _r in RULES:  # Clef rows reuse the Jev rule; J is the Clef Flash score.
    LABEL[f"clef{_r}"] = LABEL[f"jev{_r}"].replace("Jev", "Clef")
    PLAIN[f"clef{_r}"] = PLAIN[f"jev{_r}"].replace("Jev", "Clef")
    FORMULA[f"clef{_r}"], TEX_FORMULA[f"clef{_r}"] = FORMULA[f"jev{_r}"], TEX_FORMULA[f"jev{_r}"]
    STATUS[f"clef{_r}"] = "second model (RQ3)"


def shown_label(name, key, plain=False):
    """Row label; on the kernel the Fonte votes are the StackVote adaptation."""
    text = (PLAIN if plain else LABEL)[name]
    return text.replace("Fonte", "StackVote") if key == "kbench" else text


def clef_status(folder):
    return "real" if folder.exists() and not (folder / MARKER).exists() else "absent"


def all_methods(status):
    return METHODS + (CLEF_METHODS if status != "absent" else ())


def table_methods(status):
    """Main tables: the nine scores, with Clef (direct) after Jev (direct) when available."""
    if status == "absent":
        return METHODS
    i = METHODS.index("jev") + 1
    return METHODS[:i] + ("clef",) + METHODS[i:]


# ---------------------------------------------------------------- scores

def bm25(title, diffs):
    """Title BM25 within one history over the patches the model saw (same as weight_diagnostics)."""
    query = set(_terms(title))
    docs = []
    for diff in diffs:
        parts = visible_body(diff)
        docs.append(Counter(_terms("\n".join(line for paths, lines in parts
                                             for line in [*sorted(paths), *lines]))))
    lengths = np.array([sum(d.values()) for d in docs])
    k1, b = 1.2, .75
    norm = k1 * (1 - b + b * lengths / max(1, lengths.mean()))
    match = np.zeros(len(docs))
    for term in sorted(query):
        tf = np.array([d[term] for d in docs])
        df = np.count_nonzero(tf)
        match += math.log1p((len(docs) - df + .5) / (df + .5)) * (k1 + 1) * tf / (tf + norm)
    return match


def log_weight(name, scores, v, match):
    """scores: {"jev": array, "clef": array or None}. Clef names reuse the Jev rule."""
    model = "clef" if name.startswith("clef") else "jev"
    rule = "jev" + name[len(model):] if name.startswith(("jev", "clef")) else name
    j = np.asarray(scores[model], float)
    n = len(j)
    r = np.arange(1, n + 1, dtype=float)
    with np.errstate(divide="ignore"):
        lj, lv = np.log(j), np.log(v)
    scale = math.sqrt(float(np.mean(j ** 2)))
    return {"standard": np.zeros(n), "recency": -np.log(r), "fonte": lv, "jev": lj,
            "jev_cubic": 3 * lj - np.log(r),
            "jev_ln": math.log(n) * lj - np.log(r),
            "jev_rms": math.log(n) * (j / scale if scale > 0 else 0 * j) - np.log(r),
            "jev_bm25": 3 * lj - np.log(r) + np.log1p(match),
            "jev_x_fonte": lj + lv}[rule]


def weights(name, scores, v, match):
    n = len(scores["jev"])
    if n == 1:
        return [1.0]
    lw = log_weight(name, scores, v, match)
    finite = np.isfinite(lw)
    if not finite.any():
        return [1.0 / n] * n  # Nothing to go on: uniform, as for an all-zero score vector.
    w = np.where(finite, np.exp(np.where(finite, lw, 0) - lw[finite].max()), 0.0)
    return (w / w.sum()).tolist()


# ---------------------------------------------------------------- loading

def read_clef(path, requests, issue):
    """Clef scores in candidate order; hashes must be the Jev requests with the Clef model."""
    artifact = json.loads(path.read_text())
    if artifact["model_requested"] != CLEF_MODEL or artifact["question_version"] != VERSION \
            or artifact["issue"] != issue:
        raise SystemExit(f"{path}: different model, question or issue")
    for row, (sha, request) in zip(artifact["commits"], requests, strict=True):
        key = request_key(dict(request, model=CLEF_MODEL), question_version=VERSION)
        if row["sha"] != sha or row["request_hash"] != key:
            raise SystemExit(f"{path}: {sha[:12]} request differs from the Jev input")
    return [row["score"] for row in artifact["commits"]]


def load_d4j():
    original = {f"{r['pid']}-{r['vid']}b" for r in csv.DictReader(ORIGINAL.open())}
    manifest = json.loads((D4J / "manifest.json").read_text())
    if manifest["question_version"] != VERSION or manifest["prepared_bugs"] != 206:
        raise SystemExit("unexpected Defects4J run")
    status = clef_status(CLEF_D4J)
    bugs = []
    for folder in sorted((D4J / "bugs").iterdir()):
        fonte = json.loads((folder / "fonte.json").read_text())
        scores = json.loads((folder / "jev_scores.json").read_text())
        previews = [json.loads(line) for line in (folder / "requests.jsonl").open()]
        commits = fonte["commits"]
        diffs = []
        for c, p in zip(scores["commits"], previews, strict=True):
            req = p["request"]
            if not (c["sha"] == p["sha"] and c["request_hash"] == p["request_hash"]
                    == request_key(req, question_version=VERSION)
                    and req["state"]["issue"] == scores["issue"]):
                raise SystemExit(f"{folder.name}: request mismatch")
            diffs.append(req["state"]["candidate"]["diff"])
        if [c["sha"] for c in scores["commits"]] != commits:
            raise SystemExit(f"{folder.name}: order mismatch")
        clef = None
        if status != "absent":
            clef = read_clef(CLEF_D4J / "bugs" / folder.name / "jev_scores.json",
                             [(p["sha"], p["request"]) for p in previews], scores["issue"])
        k = commits.index(fonte["bic"])
        bugs.append(dict(bug=folder.name, groups=["all", "original130" if folder.name in original
                                                  else "new76"],
                         commits=commits, k=k, bad=[i <= k for i in range(len(commits))],
                         monotone=True, scores={"jev": [c["score"] for c in scores["commits"]],
                                                "clef": clef},
                         votes=fonte["votes"], match=bm25(scores["issue"]["title"], diffs)))
    return bugs, status


def load_kbench():
    held = {json.loads(line)["bug"] for line in KB_HELDOUT.open()}
    pilot = {json.loads(line)["bug"] for line in KB_PILOT.open()}
    manifest = json.loads((KBENCH / "manifest.json").read_text())
    limit = manifest["max_request_bytes"]
    if manifest["question_version"] != VERSION or limit != MAX_REQUEST_BYTES:
        raise SystemExit("unexpected kBench run")
    status = clef_status(CLEF_KB)
    bugs = []
    for entry in manifest["entries"]:
        folder = KBENCH / "bugs" / entry["bug"]
        dataset = json.loads((folder / "input.json").read_text())
        labels = json.loads((folder / "input.labels.json").read_text())
        scores = json.loads((folder / "jev_scores.json").read_text())
        commits = [c["sha"] for c in dataset["commits"]]
        diffs, requests = [], []
        for row, (commit, req, key) in zip(scores["commits"], requests_for(
                dataset, manifest["model"], max_request_bytes=limit, question_version=VERSION),
                strict=True):
            if not (row["sha"] == commit["sha"] and row["request_hash"] == key):
                raise SystemExit(f"{folder.name}: rebuilt request differs from the scored one")
            diffs.append(req["state"]["candidate"]["diff"])
            requests.append((commit["sha"], req))
        clef = None
        if status != "absent":
            clef = read_clef(CLEF_KB / "bugs" / entry["bug"] / "scores.json", requests,
                             scores["issue"])
        group = "heldout200" if entry["bug"] in held else "pilot100" if entry["bug"] in pilot \
            else "new215"
        bugs.append(dict(bug=entry["bug"], groups=["all", group], commits=commits,
                         k=labels["bic_index"], bad=labels["bad"], monotone=labels["monotone"],
                         scores={"jev": [c["score"] for c in scores["commits"]], "clef": clef},
                         votes=[dataset["source"]["stack_votes"][s] for s in commits],
                         match=bm25(scores["issue"]["title"], diffs)))
    return bugs, status


# ---------------------------------------------------------------- evaluation

def evaluate(bug, methods):
    v, m = np.array(bug["votes"], float), np.array(bug["match"], float)
    k = bug["k"]
    row = {"bug": bug["bug"], "groups": bug["groups"], "N": len(bug["commits"]),
           "in_set": k is not None, "monotone": bool(bug["monotone"]) and k is not None}
    bad = dict(zip(bug["commits"], bug["bad"]))
    for name in methods:
        if k is None:
            row[f"found_{name}"] = False  # BIC is not a candidate: end-to-end failure.
            continue
        w = weights(name, bug["scores"], v, m)
        result = search(bug["commits"], w, lambda sha: bad[sha])
        row[f"found_{name}"] = result["found_commit"] == bug["commits"][k]
        row[f"tests_{name}"] = result["test_count"]
        row[f"rank_{name}"] = sum(x >= w[k] for x in w)  # Worst rank on ties (Fonte convention).
        row[f"mass_{name}"] = w[k]
    return row


def summarize(rows, methods):
    in_set = [r for r in rows if r["in_set"]]
    mono = [r for r in in_set if r["monotone"]]
    out = {"bugs": len(rows), "bic_in_set": len(in_set), "monotone": len(mono),
           "median_N": statistics.median(r["N"] for r in rows), "methods": {}, "paired": {}}
    for name in methods:
        tests = [r[f"tests_{name}"] for r in mono]
        out["methods"][name] = {
            "mean_tests": statistics.fmean(tests), "median_tests": statistics.median(tests),
            "total_tests": sum(tests),
            "mrr": None if name == "standard" else statistics.fmean(1 / r[f"rank_{name}"]
                                                                    for r in in_set),
            "top1": None if name == "standard" else sum(r[f"rank_{name}"] == 1 for r in in_set),
            "bic_mass_pct": 100 * statistics.fmean(r[f"mass_{name}"] for r in in_set),
            "found": sum(r[f"found_{name}"] for r in rows)}
        for ref in ("fonte", "jev", "standard"):
            if name != ref:
                out["paired"][f"{name} vs {ref}"] = paired(mono, name, ref)
        if name.startswith("clef"):  # Same rule, other model.
            out["paired"][f"{name} vs jev{name[4:]}"] = paired(mono, name, f"jev{name[4:]}")
    return out


# ---------------------------------------------------------------- output

def latex_main(name, title, s, groups_note, status):
    shown = table_methods(status)
    best_tests = min(s["methods"][m]["mean_tests"] for m in shown)
    best_mrr = max(s["methods"][m]["mrr"] for m in shown if m != "standard")
    lines = ["\\begin{table*}[t]", "\\centering", "\\small",
             f"\\caption{{{title} {groups_note}}}", f"\\label{{tab:final-{name}}}",
             "\\begin{tabular}{llrrrrrrr}", "\\toprule",
             "Score & Weight & Mean & Median & Total & MRR & Top-1 & BIC mass (\\%) & Found \\\\",
             "\\midrule"]
    for m in shown:
        v = s["methods"][m]
        mean = f"{v['mean_tests']:.3f}"
        mean = f"\\textbf{{{mean}}}" if v["mean_tests"] == best_tests else mean
        mrr = "--" if v["mrr"] is None else f"{v['mrr']:.3f}"
        mrr = f"\\textbf{{{mrr}}}" if v["mrr"] == best_mrr else mrr
        top1 = "--" if v["top1"] is None else str(v["top1"])
        lines.append(f"{shown_label(m, name)} & {TEX_FORMULA[m]} & {mean} & {v['median_tests']:g} & "
                     f"{v['total_tests']} & {mrr} & {top1} & {v['bic_mass_pct']:.1f} & "
                     f"{v['found']}/{s['bugs']} \\\\")
        if m == "fonte" or m == ("clef" if "clef" in shown else "jev"):
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def latex_paired(name, title, s, status):
    lines = ["\\begin{table*}[t]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}",
             f"\\caption{{{title}}}",
             f"\\label{{tab:final-{name}-paired}}", "\\begin{tabular}{lrrrrrr}", "\\toprule",
             f"Score & \\multicolumn{{3}}{{c}}{{vs {shown_label('fonte', name)}}} & "
             "\\multicolumn{3}{c}{vs Jev (direct)} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
             " & Saved [95\\% CI] & W/T/L & $p$ & Saved [95\\% CI] & W/T/L & $p$ \\\\", "\\midrule"]
    for m in table_methods(status):
        if m in ("standard", "fonte"):
            continue
        cells = []
        for ref in ("fonte", "jev"):
            if m == ref:
                cells.append("\\multicolumn{3}{c}{--}")
                continue
            p = s["paired"][f"{m} vs {ref}"]
            cells.append(f"{p['mean_saved']:+.2f} [{p['ci95'][0]:+.2f}, {p['ci95'][1]:+.2f}] & "
                         f"{p['wins']}/{p['ties']}/{p['losses']} & {p['sign_test_p']:.2g}")
        lines.append(f"{shown_label(m, name)} & {' & '.join(cells)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def latex_models(name, title, s, status):
    """RQ3: the same rule with Jev and with Clef Flash scores."""
    lines = ["\\begin{table*}[t]", "\\centering", "\\small", f"\\caption{{{title}}}",
             f"\\label{{tab:final-{name}-models}}", "\\begin{tabular}{llrrrrrrr}", "\\toprule",
             "Rule & Weight & \\multicolumn{2}{c}{Mean tests} & \\multicolumn{2}{c}{MRR} & "
             "\\multicolumn{3}{c}{Clef vs Jev} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}",
             " & & Jev & Clef & Jev & Clef & Saved [95\\% CI] & W/T/L & $p$ \\\\", "\\midrule"]
    for r in RULES:
        j, c = s["methods"][f"jev{r}"], s["methods"][f"clef{r}"]
        p = s["paired"][f"clef{r} vs jev{r}"]
        lines.append(f"{shown_label('jev' + r, name).replace('Jev', 'Model')} & {TEX_FORMULA['jev' + r]} & "
                     f"{j['mean_tests']:.3f} & {c['mean_tests']:.3f} & {j['mrr']:.3f} & "
                     f"{c['mrr']:.3f} & {p['mean_saved']:+.2f} [{p['ci95'][0]:+.2f}, "
                     f"{p['ci95'][1]:+.2f}] & {p['wins']}/{p['ties']}/{p['losses']} & "
                     f"{p['sign_test_p']:.2g} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def load_all():
    """{key: (title, bugs, clef status, rows)} for both datasets."""
    out = {}
    for key, title, loader in (("d4j", "Defects4J (206 bugs)", load_d4j),
                               ("kbench", "Linux kernel, Live-kBench (515 bugs, top-20 stack functions)",
                                load_kbench)):
        bugs, status = loader()
        out[key] = (title, bugs, status, [evaluate(b, all_methods(status)) for b in bugs])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "reports/final_scores")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "tables").mkdir(exist_ok=True)
    summary, csv_rows, statuses = {}, [], {}
    for key, (title, bugs, status, rows) in load_all().items():
        statuses[key] = status
        methods = all_methods(status)
        (args.output / f"{key}_per_bug.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))
        groups = sorted({g for r in rows for g in r["groups"]}, key=lambda g: g != "all")
        summary[key] = {g: summarize([r for r in rows if g in r["groups"]], methods)
                        for g in groups}
        for g, s in summary[key].items():
            for m in methods:
                v = s["methods"][m]
                csv_rows.append([key, g, s["bugs"], s["bic_in_set"], s["monotone"], m, FORMULA[m],
                                 STATUS[m], status if m.startswith("clef") else "real",
                                 round(v["mean_tests"], 4), v["median_tests"], v["total_tests"],
                                 v["mrr"] and round(v["mrr"], 4), v["top1"],
                                 round(v["bic_mass_pct"], 2), v["found"]])
        s = summary[key]["all"]
        if key == "d4j":
            note = ("Every bug has its BIC in the candidate set and a single transition. "
                    "Mean, median and total count simulated tests; MRR and Top-1 use the worst rank "
                    "on ties; BIC mass is the mean normalized weight on the BIC. $J$ is the model "
                    "score, $r$ the position (1 = newest), $N$ the candidate count, $v$ the Fonte vote.")
        else:
            note = (f"Tests are counted on the {s['monotone']} bugs whose BIC is a candidate and whose "
                    f"order has a single transition; MRR, Top-1 and BIC mass on the {s['bic_in_set']} "
                    "bugs with the BIC in the set; Found counts the BIC returned end to end over all "
                    "bugs (ancestry oracle). $v$ is the StackVote score, an adaptation of the Fonte vote to crash-stack functions.")
        tables = args.output / "tables"
        (tables / f"final_{key}.tex").write_text(latex_main(key, title + ".", s, note, status))
        (tables / f"final_{key}_paired.tex").write_text(latex_paired(
            key, f"{title}: tests saved per bug against {shown_label('fonte', key)} and against Jev (direct), on the "
            f"{s['monotone']} bugs with exact test counts (positive = fewer tests). 95\\% percentile "
            "bootstrap intervals; W/T/L counts bugs; $p$ is the two-sided exact sign test.", s,
            status))
        models = tables / f"final_{key}_models.tex"
        models.unlink(missing_ok=True)
        if status != "absent":
            models.write_text(latex_models(
                key, f"{title}: effect of the model. Each rule uses Jev or Clef Flash scores on the "
                f"same candidates and requests ({s['monotone']} bugs with exact test counts). "
                "Saved is Jev tests minus Clef tests per bug (positive = Clef needs fewer).", s,
                status))
    with (args.output / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "group", "bugs", "bic_in_set", "monotone", "score", "weight",
                         "status", "scores", "mean_tests", "median_tests", "total_tests", "mrr",
                         "top1", "bic_mass_pct", "found"])
        writer.writerows(csv_rows)
    summary["clef_status"] = statuses
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for key, groups in summary.items():
        if key == "clef_status":
            continue
        for g, s in groups.items():
            print(f"\n== {key}/{g}: {s['bugs']} bugs, in set {s['bic_in_set']}, monotone "
                  f"{s['monotone']}, median N {s['median_N']:g}, Clef {statuses[key]}")
            for m in s["methods"]:
                v = s["methods"][m]
                mrr = "  -  " if v["mrr"] is None else f"{v['mrr']:.3f}"
                print(f"  {shown_label(m, key, plain=True):16s} tests {v['mean_tests']:.3f} (total {v['total_tests']:5d})"
                      f"  MRR {mrr}  mass {v['bic_mass_pct']:5.1f}%  found {v['found']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
