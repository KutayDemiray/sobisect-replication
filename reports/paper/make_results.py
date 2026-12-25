"""Paper tables and figures, replacing the paper cells of jevbisect/compare_fonte.ipynb.

The draft's figures and tables came from the notebook as committed in f1cdba2a9
(cells 8, 10, 19 and 33; helpers in jevbisect/paper.py at that commit). This
script regenerates the same assets offline from the current data and the final
score set (reports/jevbisect/final_scores.py).

Data:
- Defects4J: 206 bugs, question v2, Git diffs (reports/jevbisect/benchmark_206_git_v2).
- kBench: 515 bugs, top-20 stack functions (reports/kbench/full_top20).
- Clef Flash (second model, RQ3), when present:
  reports/jevbisect/benchmark_206_git_v2_ollama/clef-flash_9b-q8_0 and
  reports/kbench/ollama/clef-flash_9b-q8_0_real. Folders with PLACEHOLDER.txt are ignored.

Outputs in reports/paper/out/ (review_tables.py adds the search and paired tables):
  tables/   bic_weight_<ds>.tex  notebook cell 10 -> tab:bic-weight-mass
            models_<ds>.tex      RQ3: each rule with Jev and with Clef Flash scores
            lang46.tex           tab:lang46 (worked example)
  figures/  checks_histogram_<ds>.{pdf,png}   notebook cell 8  -> fig:checks-histogram
            score_distributions.{pdf,png}     notebook cell 33 -> fig:math87-scores
            lang46_traversal.{pdf,png}        notebook cell 19
  data/     per-method summaries, histogram counts, Lang-46 traces, report.json

    python -m reports.paper.make_results
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from jevbisect.bisection import search
from reports.jevbisect.final_scores import (PLAIN, all_methods, latex_models, load_all,
                                            shown_label, summarize, table_methods, weights)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/paper/out"

# Notebook palette (jevbisect/visualization.py and paper.CLEF_FLASH_COLOR at f1cdba2a9),
# extended to the final scores.
COLORS = {"standard": "#64748b", "recency": "#94a3b8", "fonte": "#2563eb", "jev": "#d97706",
          "clef": "#4d7c0f", "jev_cubic": "#f59e0b", "jev_ln": "#b45309", "jev_rms": "#92400e",
          "jev_bm25": "#7c3aed", "jev_x_fonte": "#059669"}
BIC_COLOR = "#dc2626"
# The grouped histogram stays readable with five or six series; all scores are in the tables.
HISTOGRAM_METHODS = ("standard", "fonte", "jev", "clef", "jev_bm25", "jev_x_fonte")
EXAMPLE_BUG, WORKED_BUG = "Math-87b", "Lang-46b"
DATASETS = {"d4j": "Defects4J (206 bugs)", "kbench": "Linux kernel, Live-kBench (259 bugs)"}


def style():
    plt.rcdefaults()
    plt.rcParams.update({  # Notebook cell 3.
        "figure.dpi": 110, "savefig.dpi": 170, "font.size": 10, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "axes.grid": False})


def save(fig, folder, name):
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def write_csv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def latex_table(label, caption, spec, header, body, wide=False):
    env = "table*" if wide else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    lines += ["\\midrule" if row == "MIDRULE" else " & ".join(row) + " \\\\" for row in body]
    return "\n".join(lines + ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"]) + "\n"


def divider_after(status):
    return {"fonte", "clef" if status != "absent" else "jev"}


def scope(key, rows, kind):
    n = len([r for r in rows if r["monotone"]] if kind == "tests" else [r for r in rows if r["in_set"]])
    if key == "d4j":
        return f"the {n} Defects4J bugs"
    return (f"the {n} Live-kBench bugs whose BIC is a candidate and whose order has a single transition"
            if kind == "tests" else f"the {n} Live-kBench bugs whose BIC is a candidate")


# ---------------------------------------------------------------- tables

def checks_table(key, rows, status, out):
    """Notebook cell 8, method_summary (data only; the table is in review_tables.py)."""
    mono = [r for r in rows if r["monotone"]]
    shown = table_methods(status)
    stats = {}
    for m in shown:
        t = np.array([r[f"tests_{m}"] for r in mono])
        stats[m] = dict(bugs=len(t), mean=t.mean(), median=float(np.median(t)),
                        p95=float(np.percentile(t, 95)), max=int(t.max()), total=int(t.sum()))
    write_csv(out / "data" / f"checks_{key}.csv", ["score", *stats["jev"]],
              [[m, *s.values()] for m, s in stats.items()])
    return stats


def bic_weight_table(key, rows, status, out):
    """Notebook cell 10, bic_weight_summary: equal bug weighting, uniform reference."""
    in_set = [r for r in rows if r["in_set"]]
    shown = table_methods(status)
    stats = {}
    for m in shown:
        mass = np.array([100 * r[f"mass_{m}"] for r in in_set])
        above = np.array([r[f"mass_{m}"] * r["N"] > 1 + 1e-12 for r in in_set])
        stats[m] = dict(bugs=len(mass), mean=mass.mean(), median=float(np.median(mass)),
                        p05=float(np.percentile(mass, 5)), p95=float(np.percentile(mass, 95)),
                        above_uniform=100 * above.mean())
    write_csv(out / "data" / f"bic_weight_{key}.csv", ["score", *stats["jev"]],
              [[m, *s.values()] for m, s in stats.items()])
    best = max(s["mean"] for s in stats.values())
    body = []
    for m in shown:
        s = stats[m]
        mean = f"\\textbf{{{s['mean']:.2f}}}" if s["mean"] == best else f"{s['mean']:.2f}"
        body.append([shown_label(m, key), mean, f"{s['median']:.2f}", f"{s['p05']:.2f}", f"{s['p95']:.2f}",
                     f"{s['above_uniform']:.2f}"])
        if m in divider_after(status):
            body.append("MIDRULE")
    (out / "tables" / f"bic_weight_{key}.tex").write_text(latex_table(
        f"tab:bic-weight-mass-{key}",
        f"Percentage of normalized weight allocated to the BIC on {scope(key, rows, 'mass')}. "
        "Above uniform is the percentage of bugs with $w_k>1/N$. Percentiles use linear "
        "interpolation.",
        "lrrrrr", ["Score", "\\shortstack{Mean\\\\(\\%)}", "\\shortstack{Median\\\\(\\%)}",
                   "\\shortstack{p05\\\\(\\%)}", "\\shortstack{p95\\\\(\\%)}",
                   "\\shortstack{Above\\\\uniform (\\%)}"], body))
    return stats


def bug_weights(bug, name):
    return weights(name, bug["scores"], np.array(bug["votes"], float),
                   np.array(bug["match"], float))


def bug_search(bug, name):
    bad = dict(zip(bug["commits"], bug["bad"]))
    return search(bug["commits"], bug_weights(bug, name), lambda sha: bad[sha])


def lang46(bug, status, out):
    """tab:lang46 and notebook cell 19: candidates, scores, weights and search traces."""
    j, v, k = np.array(bug["scores"]["jev"]), np.array(bug["votes"]), bug["k"]
    methods = all_methods(status)
    w = {name: bug_weights(bug, name) for name in methods}
    traces = {name: bug_search(bug, name)["trace"] for name in methods}
    subjects = json.loads((ROOT / "reports/jevbisect/benchmark_206_git_v2/bugs" / WORKED_BUG
                           / "input.json").read_text())["commits"]
    has_clef = status != "absent"
    body = []
    for i, sha in enumerate(bug["commits"]):
        cells = [str(i), f"\\texttt{{{sha[:7]}}}", f"{v[i]:.2f}", f"{j[i]:.2f}",
                 *([f"{bug['scores']['clef'][i]:.2f}"] if has_clef else []),
                 f"{w['jev'][i]:.2f}", f"{w['jev_bm25'][i]:.2f}"]
        body.append([f"\\textbf{{{c}}}" for c in cells] if i == k else cells)
    header = ["$i$", "Commit", "Fonte score", "Jev $s_i$", *(["Clef $s_i$"] if has_clef else []),
              "Jev $w_i$", "Jev + BM25 $w_i$"]
    (out / "tables" / "lang46.tex").write_text(latex_table(
        "tab:lang46",
        f"Candidate commits for Defects4J Lang-46 after filtering, newest first. The BIC is "
        f"$c_{k}$. $s_i$ is the Noul score; weights are normalized per bug, and Jev (direct) uses "
        f"$w_i=s_i/\\sum_j s_j$ with $\\sum_j s_j={j.sum():.2f}$.",
        "rl" + "r" * (len(header) - 2), header, body, wide=True))
    data = {"bug": WORKED_BUG, "bic_index": k, "commits": bug["commits"],
            "subjects": [c["message"].splitlines()[0] for c in subjects],
            "fonte_votes": v.tolist(), "noul": j.tolist(),
            "clef_noul": bug["scores"]["clef"], "clef_status": status,
            "bm25": list(bug["match"]), "weights": w,
            "traces": {name: [dict(step=s + 1, **t) for s, t in enumerate(tr)]
                       for name, tr in traces.items()}}
    (out / "data" / "lang46.json").write_text(json.dumps(data, indent=2) + "\n")
    return data


# ---------------------------------------------------------------- figures

def checks_histogram(key, rows, status, out):
    """Notebook cell 8 / paper.plot_check_histogram at f1cdba2a9."""
    methods = [m for m in HISTOGRAM_METHODS if m != "clef" or status != "absent"]
    mono = [r for r in rows if r["monotone"]]
    top = max(r[f"tests_{m}"] for r in mono for m in methods)
    checks = np.arange(top + 1)
    counts = {m: np.array([sum(r[f"tests_{m}"] == c for r in mono) for c in checks])
              for m in methods}
    fig, ax = plt.subplots(figsize=(max(8.5, .7 * len(checks) + 2), 4.3), layout="constrained")
    width = .84 / len(methods)
    for i, m in enumerate(methods):
        bars = ax.bar(checks + (i - (len(methods) - 1) / 2) * width, counts[m], width=width,
                      color=COLORS[m], edgecolor="white", linewidth=.4, zorder=3,
                      label=("Standard bisection" if m == "standard" else shown_label(m, key, plain=True)))
        ax.bar_label(bars, labels=[str(c) if c else "" for c in counts[m]], padding=2, fontsize=6)
    peak = max(c.max() for c in counts.values())
    ax.set(xlabel="Number of tests", ylabel="Number of bugs",
           title=f"Tests per bug · {DATASETS[key]}", xticks=checks,
           xlim=(-.65, top + .65), ylim=(0, peak * 1.25 + 1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=.18, zorder=0)
    ax.legend(frameon=False, ncol=3 if key == "kbench" else 1)
    save(fig, out / "figures", f"checks_histogram_{key}")
    write_csv(out / "data" / f"checks_histogram_{key}.csv", ["checks", *methods],
              [[int(c), *(int(counts[m][c]) for m in methods)] for c in checks])


def path_text(trace):
    return " → ".join(f"{t['index']}{'✗' if t['outcome'] == 'bad' else '✓'}" for t in trace)


def score_distributions(bug, status, out):
    """Notebook cell 33: Fonte, Jev and Clef Flash raw scores, plus Jev + BM25 search weights."""
    k, n = bug["k"], len(bug["commits"])
    names = ["standard", "fonte", "jev", "jev_bm25"] + (["clef"] if status != "absent" else [])
    runs = {name: bug_search(bug, name) for name in names}
    panels = [("fonte", "Fonte", bug["votes"], "Fonte vote"),
              ("jev", "SOBisect (Jev)", bug["scores"]["jev"], "Jev Noul")]
    if status != "absent":
        panels.append(("clef", "SOBisect (Clef Flash)", bug["scores"]["clef"], "Clef Flash Noul"))
    panels.append(("jev_bm25", "Jev + BM25", bug_weights(bug, "jev_bm25"), "Search weight"))
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3.1 * len(panels)), layout="constrained")
    standard = runs["standard"]
    for ax, (name, title, values, ylabel) in zip(axes, panels):
        ax.set_title(title)
        ax.bar(range(n), values, width=.85,
               color=[BIC_COLOR if i == k else COLORS[name] for i in range(n)])
        ax.axvline(k, color=BIC_COLOR, linestyle=":", alpha=.5)
        ax.set_ylabel(ylabel)
        ax.set_xlim(-.7, n - .3)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        count = runs[name]["test_count"]
        ax.text(.98, .96, f"{count} test{'s' * (count != 1)} · {path_text(runs[name]['trace'])}\n"
                f"Standard: {standard['test_count']} tests · {path_text(standard['trace'])}\n"
                f"Red: BIC {bug['commits'][k][:7]}", transform=ax.transAxes, ha="right", va="top",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .9})
        if name in ("jev", "clef"):
            ax.set_ylim(0, 1.07)
    axes[-1].set_xlabel("Candidate index (newest → oldest)")
    fig.suptitle(f"{EXAMPLE_BUG} · scores on the same {n} commits (different scales)", fontsize=13)
    save(fig, out / "figures", "score_distributions")
    return {name: r["test_count"] for name, r in runs.items()}


def lang46_traversal(data, out):
    """Notebook cell 19: raw Jev scores with the SOBisect (Jev) selection order."""
    scores, commits, k = data["noul"], data["commits"], data["bic_index"]
    steps = {t["index"]: t["step"] for t in data["traces"]["jev"]}
    fig, ax = plt.subplots(figsize=(9.2, 4.4), layout="constrained")
    ax.bar(range(len(scores)), scores, width=.64,
           color=[BIC_COLOR if i == k else COLORS["jev"] for i in range(len(scores))])
    for i, s in enumerate(scores):
        label = ax.annotate(f"{s:.2f}", xy=(i, s), xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", color="#475569")
        if i in steps:
            ax.annotate(f"Step {steps[i]}", xy=(.5, 1), xycoords=label, xytext=(0, 21),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9,
                        fontweight="bold", arrowprops={"arrowstyle": "-|>", "color": "#334155",
                                                       "lw": 1.3, "shrinkA": 2, "shrinkB": 2})
    ax.set_xticks(range(len(commits)), [f"{i}{' (BIC)' if i == k else ''}\n{sha[:7]}"
                                        for i, sha in enumerate(commits)])
    ax.set(title=f"{WORKED_BUG} · SOBisect (Jev) commit traversal",
           xlabel="Candidate index and commit SHA (newest → oldest)",
           ylabel="Raw Jev score (Noul)", ylim=(0, 1.2), yticks=np.linspace(0, 1, 6))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.18)
    save(fig, out / "figures", "lang46_traversal")


# ---------------------------------------------------------------- main

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args(argv)
    out = args.output
    for sub in ("tables", "figures", "data"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for stale in (out / "tables").glob("models_*.tex"):
        stale.unlink()  # Rewritten below only when Clef results exist.
    style()
    report = {}
    for key, (title, bugs, status, rows) in load_all().items():
        summary = summarize(rows, all_methods(status))
        report[key] = {"bugs": len(rows), "bic_in_set": summary["bic_in_set"],
                       "monotone": summary["monotone"], "clef_status": status,
                       "checks": checks_table(key, rows, status, out),
                       "bic_weight": bic_weight_table(key, rows, status, out)}
        note = (f"the {summary['monotone']} bugs with exact test counts (positive = fewer tests). "
                "95\\% percentile bootstrap intervals; W/T/L counts bugs; $p$ is the two-sided "
                "exact sign test.")
        if status != "absent":
            (out / "tables" / f"models_{key}.tex").write_text(latex_models(
                key, f"{DATASETS[key]}: effect of the model. Each rule uses Jev or Clef Flash "
                "scores on the same candidates and requests. Saved is Jev tests minus Clef tests "
                "per bug (positive = Clef needs fewer), on " + note, summary, status))
            report[key]["models"] = {m: summary["methods"][m] for m in all_methods(status)
                                     if m.startswith(("jev", "clef"))}
        checks_histogram(key, rows, status, out)
        if key == "d4j":
            by_id = {b["bug"]: b for b in bugs}
            report["math87_tests"] = score_distributions(by_id[EXAMPLE_BUG], status, out)
            data = lang46(by_id[WORKED_BUG], status, out)
            lang46_traversal(data, out)
            report["lang46_tests"] = {name: len(t) for name, t in data["traces"].items()}
    (out / "data" / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    for key in DATASETS:
        r = report[key]
        print(f"\n{DATASETS[key]}: tests on {r['monotone']}, weights on {r['bic_in_set']}; "
              f"Clef {r['clef_status']}")
        for m, c in r["checks"].items():
            w = r["bic_weight"][m]
            print(f"  {shown_label(m, key, plain=True):16s} mean {c['mean']:.3f} median {c['median']:g} p95 {c['p95']:.2f} "
                  f"max {c['max']} total {c['total']} | mass {w['mean']:.2f}% "
                  f"above-uniform {w['above_uniform']:.1f}%")
    print("\nMath-87b tests:", report["math87_tests"])
    print("Lang-46b tests:", report["lang46_tests"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
