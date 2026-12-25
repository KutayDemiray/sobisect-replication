"""Search, control and robustness tables of the paper, from reports/review_analyses/summary.json.

Run after reports.jevbisect.review_analyses (and rescore, if its answers exist).

    python -m reports.paper.review_tables
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reports.jevbisect.final_scores import ROOT

SOURCE = ROOT / "reports/review_analyses"
OUT = ROOT / "reports/paper/out"
JEV = ("jev", "jev_cubic", "jev_ln", "jev_rms", "jev_bm25", "jev_x_fonte")
NAMES = {"standard": "Standard", "recency": "Recency", "fonte": "Fonte", "control": "Control",
         "jev": "Jev (direct)", "jev_cubic": "Jev$^3/r$", "jev_ln": "Jev ln-scaled",
         "jev_rms": "Jev RMS-scaled", "jev_bm25": "Jev + BM25", "jev_x_fonte": "Jev $\\times$ Fonte"}
CLEF = tuple(n.replace("jev", "clef") for n in JEV)
NAMES |= {n.replace("jev", "clef"): v.replace("Jev", "Clef") for n, v in NAMES.items() if "jev" in n}


def name(n, kernel=False):
    return NAMES[n].replace("Fonte", "StackVote") if kernel else NAMES[n]


def saved(p):
    return f"${p['mean_saved']:+.2f}$ [${p['ci95'][0]:+.2f}$, ${p['ci95'][1]:+.2f}$]"


def wtl(p):
    return f"{p['wins']}/{p['ties']}/{p['losses']}"


def pvalue(p):
    if p >= .001:
        return f"{p:.2g}" if p < .995 else "1"
    mantissa, exponent = f"{p:.0e}".split("e")
    return f"${mantissa}{{\\cdot}}10^{{{int(exponent)}}}$"


def write(file, label, caption, spec, head, body, wide=False, size="\\small", sep=None):
    env = "table*" if wide else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", size]
    if sep:
        lines.append(f"\\setlength{{\\tabcolsep}}{{{sep}pt}}")
    lines += [f"\\caption{{{caption}}}", f"\\label{{tab:{label}}}", f"\\begin{{tabular}}{{{spec}}}",
              "\\toprule", *head, "\\midrule",
              *(row if isinstance(row, str) else " & ".join(map(str, row)) + " \\\\" for row in body),
              "\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"]
    (OUT / "tables" / f"{file}.tex").write_text("\n".join(lines) + "\n")


def checks(key, data, rows):
    kernel = key == "kbench"
    order = ["standard", "recency", "fonte", "control", "jev",
             "clef", *JEV[1:]]
    stats = {n: np.array([r[f"tests_{n}"] for r in rows if r["monotone"]]) for n in order}
    best = min(v.sum() for v in stats.values())
    body = []
    for n, v in stats.items():
        bold = (lambda x: f"\\textbf{{{x}}}") if v.sum() == best else str
        body.append([name(n, kernel), bold(f"{v.mean():.3f}"), f"{np.median(v):g}",
                     f"{np.percentile(v, 95):.1f}", v.max(), bold(v.sum())])
        if n in ("control", "clef"):
            body.append("\\midrule")
    where = ("the 259 of 515 kernel bugs with exact counts (BIC among the candidates, single "
             "transition)" if kernel else "the 206 Defects4J bugs")
    vote = "StackVote" if kernel else "Fonte"
    write(f"checks_{key}", f"commit-checks-{key}",
          f"Simulated tests on {where}. Control is the {vote} vote with the recency factor and the "
          "title match, without a model score.", "lrrrrr",
          ["Rule & Mean & Median & p95 & Max.\\ & Total \\\\"], body)


def paired_table(file, label, caption, data, rules, refs, kernel, spare=""):
    titles = {"standard": "Standard", "fonte": name("fonte", kernel), "control": "Control"}
    head = [" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{vs {titles[r]}}}" for r in refs) + " \\\\",
            "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(refs))),
            "Rule" + " & Saved [95\\% CI] & W/T/L & $p_H$" * len(refs) + " \\\\"]
    body = [[name(n, kernel), *(c for r in refs for c in (
        saved(data[r][n]), wtl(data[r][n]), pvalue(data[r][n]["holm_p"])))] for n in rules]
    write(file, label, caption + " Saved is the mean number of tests saved per bug (positive = the rule "
          "needs fewer), W/T/L counts bugs, and $p_H$ is the sign test with Holm correction within "
          "each comparison block." + spare, "l" + "rrr" * len(refs), head, body, wide=True,
          size="\\footnotesize", sep=3)


def controls(s):
    shapes = [("$x$", "jev", "fonte", "standard"), ("$x^2$", "jev2", "fonte2", None),
              ("$x^3$", "jev3", "fonte3", None), ("$x/r$", "jev_r", "fonte_r", "recency"),
              ("$x^3/r$", "jev_cubic", "fonte_cubic", None), ("$x^{\\ln N}/r$", "jev_ln", "fonte_ln", None),
              ("$N^{x/\\mathrm{RMS}(x)}/r$", "jev_rms", "fonte_rms", None),
              ("$x\\,(1+\\mathrm{BM25})$", "jev_t", "fonte_t", "bm25"),
              ("$x\\,(1+\\mathrm{BM25})/r$", "jev_t_r", "control", "bm25_r"),
              ("$x^3(1+\\mathrm{BM25})/r$", "jev_bm25", "fonte_bm25", None)]
    body = []
    for shape, j, v, free in shapes:
        row = [shape]
        for data in (s["d4j"], s["kernel"]):
            t = lambda n: data["rules"][n]["total"] if n else "--"
            row += [t(free), t(v), t(j), saved(data["controls"][f"{j} vs {v}"])]
        body.append(row)
    write("controls", "controls", "Matched controls: total tests when the same shaping is applied to no "
          "score ($x=1$), to the votes ($v$) and to the Jev score ($s$). The votes are Fonte on Defects4J "
          "(206 bugs) and StackVote on the kernel (259 of 515 bugs). The last column of each block gives the "
          "tests saved per bug by Jev over the votes with the same shaping. "
          "The control rule is $v\\,(1+\\mathrm{BM25})/r$.",
          "lrrrrrrrr", [" & \\multicolumn{4}{c}{Defects4J} & \\multicolumn{4}{c}{Linux kernel} \\\\",
                        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
                        "Shaping" + " & $x=1$ & $v$ & $s$ & Saved, $s$ vs $v$ [95\\% CI]" * 2 + " \\\\"],
          body, wide=True, size="\\footnotesize", sep=4)


def issue_table(s):
    r = s["d4j"]["rules"]
    sources = [("Fonte (coverage)", "fonte"), ("Fonte-IRFL", "irfl"), ("Bug2Commit", "bug2commit"),
               ("FBL-BERT", "fblbert"), ("Jev", "jev"), ("Clef Flash", "clef")]
    extra = {"fonte": "control", "irfl": "irfl_control", "bug2commit": "bug2commit_control",
             "fblbert": "fblbert_control", "jev": "jev_t_r"}
    body = []
    for label, x in sources:
        t = lambda n: r[n]["total"] if n in r else "--"
        body.append([label, "no" if x == "fonte" else "yes", f"{r[x]['mrr']:.3f}", t(x), t(f"{x}_cubic"),
                     t(f"{x}_ln"), t(f"{x}_rms"), t(extra.get(x, "")), t(f"{x}_bm25"),
                     t(f"{x}_x_fonte") if x != "fonte" else "--"])
    write("issue_sources", "issue-sources", "Earlier issue-aware methods as weight sources on the 206 "
          "Defects4J bugs: MRR of the BIC and total tests under the same rules. $x$ is the score of the "
          "source and $v$ the Fonte vote.", "llrrrrrrrr",
          ["Source & Reads issue & MRR & $x$ & $x^3/r$ & $x^{\\ln N}/r$ & RMS-scaled & "
           "$x(1{+}\\mathrm{BM25})/r$ & $x^3(1{+}\\mathrm{BM25})/r$ & $x\\,v$ \\\\"], body, wide=True,
          size="\\footnotesize", sep=4)


def subset_table(s):
    groups = [("d4j", "original130", "Original 130"), ("d4j", "new76", "Added 76"),
              ("kernel", "pilot100", "Pilot"), ("kernel", "heldout200", "Held-out"),
              ("kernel", "new215", "Remaining")]
    get = lambda k, g: s[k]["subsets"][g]
    cell = lambda p: (f"\\begin{{tabular}}[t]{{@{{}}r@{{}}}}${p['mean_saved']:+.2f}$\\\\{{}}"
                      f"[${p['ci95'][0]:+.2f}$, ${p['ci95'][1]:+.2f}$]\\\\{wtl(p)}\\end{{tabular}}")
    body = [["Bugs (exact counts)", *(f"{get(k, g)['bugs']} ({get(k, g)['counted']})" for k, g, _ in groups)],
            ["Mean tests, votes", *(f"{get(k, g)['rules']['fonte']['mean']:.2f}" for k, g, _ in groups)],
            ["Mean tests, control", *(f"{get(k, g)['rules']['control']['mean']:.2f}" for k, g, _ in groups)]]
    for ref, title in (("fonte", "Tests saved per bug against the votes (Fonte or StackVote)"),
                       ("control", "Tests saved per bug against the control")):
        body += ["\\midrule", f"\\multicolumn{{6}}{{l}}{{\\emph{{{title}}}}} \\\\[2pt]"]
        for n in (("standard", "control") if ref == "fonte" else ("standard",)) + JEV:
            body.append(" & ".join([NAMES[n].replace("Fonte", "votes"),
                                    *(cell(get(k, g)["rules"][n][f"vs_{ref}"]) for k, g, _ in groups)])
                        + " \\\\[3pt]")
    write("subsets", "subsets", "Results by the role of the bugs. Each cell gives the mean tests saved, its "
          "95\\% interval and wins/ties/losses. The original 130 bugs served to develop Jev$^3/r$, Jev + BM25 "
          "and to choose the control; the pilot served to select Jev$^3/r$ and Jev $\\times$ votes for the "
          "kernel. The ln- and RMS-scaled rules were defined after results on all groups were known, so no "
          "column is confirmatory for them.", "lrrrrr",
          [" & \\multicolumn{2}{c}{Defects4J} & \\multicolumn{3}{c}{Linux kernel} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}",
           " & " + " & ".join(t for *_, t in groups) + " \\\\"], body, wide=True, size="\\scriptsize", sep=5)


def end_to_end(s):
    data, body = s["kernel"]["end_to_end"], []
    for n in ("standard", "recency", "fonte", "control", *JEV):
        e = data[n]
        body.append([name(n, True), f"{e['found']['bugs']} ({e['found_other']})", e["found"]["tests"],
                     f"{e['found']['mean']:.2f}", f"{e['lost']['bugs']} ({e['lost_bic_candidate']})",
                     e["lost"]["tests"], f"{e['lost']['mean']:.2f}", e["all"]["tests"],
                     e["all"]["bad"], e["all"]["good"]])
        if n == "control":
            body.append("\\midrule")
    write("end_to_end", "end-to-end", "End-to-end results on all 515 kernel bugs. A search succeeds when it "
          "returns the labeled BIC. In parentheses: successes on orders without a single transition, and "
          "failures although the BIC is a candidate; the other 159 failures of each rule have no BIC among "
          "the candidates. Bad and good count the simulated verdicts.", "lrrrrrrrrr",
          [" & \\multicolumn{3}{c}{BIC returned} & \\multicolumn{3}{c}{Wrong commit returned} & "
           "\\multicolumn{3}{c}{All 515 bugs} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
           "Rule & Bugs & Tests & Mean & Bugs & Tests & Mean & Tests & Bad & Good \\\\"], body, wide=True)


def break_even(s):
    body = []
    for run, rules in (("Jev, Defects4J", ("jev_bm25", "jev_x_fonte")),
                       ("Clef Flash, Defects4J", ("clef_bm25", "clef_x_fonte")),
                       ("Jev, kernel", ("jev_bm25", "jev_x_fonte")),
                       ("Clef Flash, kernel", ("clef_bm25", "clef_x_fonte"))):
        e = s["break_even_seconds"][run]
        for i, n in enumerate(rules):
            f = lambda v: "never" if v is None else f"{v:.1f}" if v < 100 else f"{v:.0f}"
            body.append([run if i == 0 else "", f"{e['scoring_seconds'] / e['bugs']:.1f}" if i == 0 else "",
                         "+ BM25" if "bm25" in n else "$\\times$ votes",
                         *(f(e[f"{n} vs {r}"]) for r in ("standard", "fonte", "control"))])
    write("break_even", "break-even", "Break-even inspection time in seconds: scoring time divided by tests "
          "saved. Scoring pays off in time when one build and test takes longer. Four concurrent requests; "
          "never = the rule saves no tests. The times of Clef Flash on the kernel are scaled to an RTX 3090 "
          "(Section~\\ref{sec:cost}).", "lrlrrr",
          [" & Scoring & & \\multicolumn{3}{c}{Break-even against} \\\\", "\\cmidrule(lr){4-6}",
           "Scorer & s/bug & Rule & Standard & Votes & Control \\\\"], body, size="\\footnotesize", sep=3)


def graph(s):
    g, body = s["kernel"]["graph"], []
    for n in ("standard", "recency", "fonte", "control", *JEV):
        p = [saved(g["paired"][r][n]) if n in JEV else "--" for r in ("fonte", "control")]
        body.append([name(n, True), f"{g['by_order']['True'][n]:.2f}", f"{g['by_order']['False'][n]:.2f}",
                     f"{g['rules'][n]['mean']:.2f}", *p])
    write("graph", "graph", "Weighted bisection on the commit graph for all 356 kernel bugs whose BIC is a "
          "candidate. Mean tests on the 259 bugs with a single transition in the linear order, on the other "
          "97, and on all; tests saved per bug on all 356.", "lrrrrr",
          [" & \\multicolumn{3}{c}{Mean tests} & \\multicolumn{2}{c}{Saved [95\\% CI]} \\\\",
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}",
           "Rule & 259 & 97 & All 356 & vs StackVote & vs Control \\\\"], body, wide=True)


def registered(s):
    r = s["registered"]
    body = [[h, rule, saved(r[f"{k} vs fonte_stack"]), wtl(r[f"{k} vs fonte_stack"]),
             pvalue(r[f"{k} vs fonte_stack"]["sign_test_p"]), "supported"] for h, rule, k in (
        ("H1", "Jev$^3/r$", "jev_cubic_recency"), ("H2", "Jev $\\times$ StackVote", "jev_x_stack"))]
    write("registered", "registered", "Pre-registered test: tests saved per bug over StackVote on the 102 of "
          "200 held-out kernel bugs with exact counts, with top-5 stack functions. A hypothesis is "
          "supported if $p<0.025$ and the mean is positive.", "llrrrl",
          ["& Rule & Saved [95\\% CI] & W/T/L & $p$ & Outcome \\\\"], body, size="\\footnotesize", sep=3)


def robustness(s):
    body = []
    for key, title in (("d4j", "Defects4J, 16 projects"), ("kernel", "Linux kernel, 60 subsystems")):
        if body:
            body.append("\\midrule")
        body.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
        for n in JEV:
            row = [name(n, key == "kernel")]
            for ref in ("fonte", "control"):
                c = s[key]["clustered"][f"{n} vs {ref}"]
                lo, hi = c["ci95"]
                a, b = c["leave_one_out"]
                row += [f"${c['mean']:+.2f}$ [${lo:+.2f}$, ${hi:+.2f}$]", f"${a:+.2f}$ to ${b:+.2f}$"]
            body.append(row)
    write("clustered", "clustered", "Tests saved per bug with intervals from a bootstrap over projects or "
          "subsystems, and the range of the mean when one cluster is left out.", "lrrrr",
          [" & \\multicolumn{2}{c}{vs votes} & \\multicolumn{2}{c}{vs Control} \\\\",
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
           "Rule & Clustered 95\\% CI & Leave one out & Clustered 95\\% CI & Leave one out \\\\"], body,
          wide=True, size="\\footnotesize")

    body = []
    for cut in ("2025-01-01", "2025-07-01", "2026-01-01"):
        for side in ("before", "from"):
            d = s["kernel"]["dates"][f"{side} {cut}"]
            body.append([f"{side} {cut[:7]}", f"{d['bugs']} ({d['counted']})", f"{d['mrr']['jev']:.3f}",
                         f"{d['mrr']['fonte']:.3f}", saved(d["jev_bm25_vs_fonte"]),
                         saved(d["jev_bm25_vs_control"]), saved(d["jev_x_fonte_vs_fonte"])])
    write("dates", "dates", "Kernel results by the date of the fix commit. Counts in parentheses are bugs "
          "with exact test counts. MRR uses the bugs whose BIC is a candidate.", "lrrrrrr",
          [" & & \\multicolumn{2}{c}{MRR} & \\multicolumn{3}{c}{Tests saved per bug [95\\% CI]} \\\\",
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}",
           "Fix date & Bugs & Jev & StackVote & Jev + BM25 vs StackVote & Jev + BM25 vs Control & "
           "Jev $\\times$ StackVote vs StackVote \\\\"], body, wide=True, size="\\footnotesize", sep=4)

    labels = {"published": "as used ($\\lambda=0.1$)"}
    body = [[labels.get(k, k.replace("decay ", "$\\lambda=$ ")), f"{v['mrr']:.3f}", v["tests"]["fonte"],
             v["tests"]["control"], v["tests"]["jev_x_fonte"], saved(v["jev_bm25"]),
             saved(v["jev_bm25_vs_control"]), saved(v["jev_x_fonte"])]
            for k, v in s["kernel"]["sensitivity"].items()]
    write("sensitivity", "sensitivity", "Sensitivity to the parameters of StackVote on the kernel: MRR (356 "
          "bugs), total tests (259 bugs) and tests saved per bug. Jev + BM25 does not use the votes and "
          "needs 1000 tests in every row.", "lrrrrrrr",
          [" & & \\multicolumn{3}{c}{Total tests} & \\multicolumn{3}{c}{Saved per bug [95\\% CI]} \\\\",
           "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
           "StackVote variant & MRR & StackVote & Control & Jev $\\times$ SV & Jev + BM25 vs SV & "
           "Jev + BM25 vs Control & Jev $\\times$ SV vs SV \\\\"], body, wide=True, size="\\scriptsize", sep=3)


def skips():
    data, body = json.loads((SOURCE / "skips.json").read_text()), []
    for key, title in (("d4j", "Defects4J (206 bugs)"), ("kernel", "Linux kernel (259 of 515 bugs)")):
        body += ["\\midrule"] * bool(body) + [f"\\multicolumn{{10}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for setting, r in data[key].items():
            pattern, share = setting.split()
            a = r["attempts"]
            body.append([pattern, f"{100 * float(share):.0f}\\%", f"{100 * r['single']:.0f}\\%",
                         *(f"{a[n]:.2f}" for n in ("standard", "fonte", "control", "jev_bm25", "jev_x_fonte")),
                         *(saved(r["paired"][f"jev_bm25 vs {b}"]) for b in ("fonte", "control"))])
    write("skips", "skips", "Untestable commits: mean attempts per bug (verdicts and skipped commits) when a "
          "share of the candidates gives no verdict. Unique is the share of searches that end with a single "
          "suspect; it is the same for all rules. Means over 100 random patterns per bug.", "lrrrrrrrrr",
          [" & & & \\multicolumn{5}{c}{Mean attempts} & \\multicolumn{2}{c}{Saved by Jev + BM25 [95\\% CI]} \\\\",
           "\\cmidrule(lr){4-8}\\cmidrule(lr){9-10}",
           "Pattern & Share & Unique & Standard & Votes & Control & Jev + BM25 & Jev $\\times$ votes & "
           "vs Votes & vs Control \\\\"], body, wide=True, size="\\footnotesize", sep=4)


def reliability(s):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(4.4, 2.9), layout="constrained")
    for data, model, label, color, mark in (("d4j", "jev", "Jev, Defects4J", "#d97706", "o"),
                                            ("d4j", "clef", "Clef Flash, Defects4J", "#4d7c0f", "s"),
                                            ("kernel", "jev", "Jev, kernel", "#7c3aed", "^"),
                                            ("kernel", "clef", "Clef Flash, kernel", "#0f766e", "D")):
        bins = [b for b in s[data]["reliability"][model]["bins"] if b[1] >= 30]
        ax.plot([b[2] for b in bins], [b[3] for b in bins], marker=mark, color=color, label=label)
    ax.plot([0, 1], [0, 1], ":", color="#64748b", label="calibrated")
    ax.set(xlabel="Mean score in the bin", ylabel="Share that is the labeled BIC", xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "figures/reliability.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "figures/reliability.png", dpi=170)


def main():
    s = json.loads((SOURCE / "summary.json").read_text())
    for key, file in (("d4j", "d4j_per_bug.jsonl"), ("kbench", "kernel_per_bug.jsonl")):
        checks(key, s, [json.loads(line) for line in (SOURCE / file).open()])
    refs = ("standard", "fonte", "control")
    paired_table("paired_d4j", "final-d4j-paired", "Paired comparisons on the 206 Defects4J bugs.",
                 s["d4j"]["paired"], JEV, refs, False)
    paired_table("paired_kbench", "final-kbench-paired", "Paired comparisons on the 259 of 515 kernel bugs "
                 "with exact counts.", s["kernel"]["paired"], JEV, refs, True)
    paired_table("clef_vs_fonte", "clef-vs-fonte", "Clef Flash rules on the 206 Defects4J bugs.",
                 s["d4j"]["paired"], CLEF, refs, False,
                 " The Defects4J blocks of this table and of Table~\\ref{tab:final-d4j-paired} share one "
                 "correction.")
    paired_table("clef_vs_stackvote", "clef-vs-stackvote", "Clef Flash rules on the 259 of 515 kernel bugs "
                 "with exact counts.", s["kernel"]["paired"], CLEF, refs, True,
                 " The blocks of this table and of Table~\\ref{tab:final-kbench-paired} share one correction.")
    for build in (controls, issue_table, subset_table, end_to_end, break_even, graph, registered,
                  robustness, reliability):
        build(s)
    skips()
    print("wrote", OUT / "tables")


if __name__ == "__main__":
    main()
