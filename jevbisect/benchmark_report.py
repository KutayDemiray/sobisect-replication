"""Paired benchmark statistics and exportable figures; never calls Jev."""

from pathlib import Path

import numpy as np
import pandas as pd

from .data import read_json, write_json


def paired_statistics(rows):
    """Only fully scored/evaluable bugs enter either side of a comparison."""
    complete = [row for row in rows if row["status"] == "complete"]
    if not complete:
        return {"bugs": 0, "methods": {}, "jev_vs_fonte": {}}
    frame = pd.DataFrame(complete)
    methods = {}
    for name, tests, ranks in [("Standard", "standard_tests", None),
                               ("Fonte", "fonte_tests", "fonte_rank"),
                               ("JevBisect", "jev_tests", "jev_rank")]:
        values = frame[tests].to_numpy(dtype=float)
        methods[name] = {"mean_tests": float(values.mean()), "median_tests": float(np.median(values)),
                         "total_tests": int(values.sum())}
        if ranks:
            rank = frame[ranks].to_numpy(dtype=float)
            methods[name].update(mrr=float(np.mean(1 / rank)),
                                 top1=float(np.mean(rank <= 1)), top5=float(np.mean(rank <= 5)),
                                 top10=float(np.mean(rank <= 10)))
    savings = (frame.fonte_tests - frame.jev_tests).to_numpy(dtype=float)
    interval = None
    if len(savings) > 1:
        rng = np.random.default_rng(20261029)
        samples = rng.choice(savings, size=(10000, len(savings)), replace=True).mean(axis=1)
        interval = [float(x) for x in np.quantile(samples, [.025, .975])]
    total_fonte = methods["Fonte"]["total_tests"]
    return {
        "bugs": len(complete), "methods": methods,
        "jev_vs_fonte": {"wins": int(np.sum(savings > 0)), "ties": int(np.sum(savings == 0)),
                         "losses": int(np.sum(savings < 0)), "mean_tests_saved": float(savings.mean()),
                         "median_tests_saved": float(np.median(savings)),
                         "mean_tests_saved_bootstrap_95ci": interval,
                         "total_test_reduction_fraction": float(savings.sum() / total_fonte) if total_fonte else None},
        "jev_vs_standard": {
            "wins": int((frame.jev_tests < frame.standard_tests).sum()),
            "ties": int((frame.jev_tests == frame.standard_tests).sum()),
            "losses": int((frame.jev_tests > frame.standard_tests).sum()),
            "mean_tests_saved": float((frame.standard_tests - frame.jev_tests).mean()),
        },
    }


def _table(stats):
    lines = ["| Method | Mean tests | Median tests | Total tests | MRR | Top-1 | Top-5 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method, values in stats["methods"].items():
        rank = f"{values['mrr']:.3f} | {values['top1']:.1%} | {values['top5']:.1%}" if "mrr" in values else "— | — | —"
        lines.append(f"| {method} | {values['mean_tests']:.3f} | {values['median_tests']:.1f} | "
                     f"{values['total_tests']} | {rank} |")
    return "\n".join(lines)


def write_report(directory, manifest, rows):
    directory = Path(directory)
    frame = pd.DataFrame(rows)
    frame.to_csv(directory / "per_bug.csv", index=False)
    complete = frame[frame.status == "complete"].copy()
    excluded = frame[frame.status != "complete"]
    excluded.to_csv(directory / "incomplete.csv", index=False)
    all_stats = paired_statistics(rows)
    remaining_rows = [row for row in rows if row["bug"] != "Math-87b"]
    remaining_stats = paired_statistics(remaining_rows)
    summary = {"requested_bugs": len(rows), "complete_bugs": len(complete),
               "incomplete_bugs": len(excluded), "all_bugs": all_stats,
               "context_limit_affected_bugs": sum(row.get("context_limit_errors", 0) > 0 for row in rows),
               "context_limit_failed_candidate_pairs": sum(row.get("context_limit_errors", 0) for row in rows),
               "remaining_bugs_excluding_Math_87b": remaining_stats,
               "settings": {key: manifest.get(key) for key in (
                   "model", "question_version", "uniform_mix", "max_diff_chars", "context_policy",
                   "diff_policy", "fonte")}}
    write_json(directory / "statistics.json", summary)
    project_rows = []
    if len(complete):
        for project, group in complete.groupby("project"):
            stats = paired_statistics(group.to_dict("records"))
            project_rows.append({"project": project, "bugs": stats["bugs"],
                                 "fonte_mean_tests": stats["methods"]["Fonte"]["mean_tests"],
                                 "jev_mean_tests": stats["methods"]["JevBisect"]["mean_tests"],
                                 **{k: v for k, v in stats["jev_vs_fonte"].items()
                                    if k != "mean_tests_saved_bootstrap_95ci"}})
    pd.DataFrame(project_rows).to_csv(directory / "per_project.csv", index=False)
    coverage = frame.assign(
        complete=frame.status.eq("complete"),
        context_failed=frame.get("context_limit_errors", pd.Series(0, index=frame.index)).fillna(0).gt(0),
    ).groupby("project").agg(requested=("bug", "size"), complete=("complete", "sum"),
                              context_failed=("context_failed", "sum"))
    coverage.to_csv(directory / "coverage_by_project.csv")
    lines = ["# Fonte versus JevBisect", "",
             f"Complete paired results cover **{len(complete)} / {len(rows)} bugs**."]
    if len(excluded):
        lines.append(f"See [incomplete.csv](incomplete.csv) for the other {len(excluded)} bugs.")
    lines += ["", f"The run uses `{manifest['model']}`, eta **{manifest['uniform_mix']}**, "
              "Fonte candidate/style/file filtering, Ochiai inverse max-rank voting and depth decay 0.1."]
    if manifest.get("diff_policy"):
        lines.append(f"Patch policy `{manifest['diff_policy']}` detects renames on the entire parent diff "
                     "before selecting associated files.")
    if manifest.get("context_policy"):
        policy = manifest["context_policy"]
        lines.append(f"The `{policy['version']}` policy budgets {policy['max_request_bytes']:,} bytes per "
                     f"JSON request. The largest request was {manifest['largest_request_bytes']:,} bytes. "
                     f"{manifest['truncated_diffs']:,} of {manifest['candidate_requests']:,} diffs were shortened.")
    if manifest["max_diff_chars"]:
        lines.append(f"The additional diff character cap was {manifest['max_diff_chars']:,}.")
    lines += ["",
             "Each method uses exactly the same ordered candidates for a bug. Fonte scores and pivot "
             "sequences are computed by the local Fonte implementation. Jev scores come only from "
             "completed API responses with matching request hashes. A bug with even one missing score "
             "is excluded from both sides of aggregate comparisons; missing scores are never set to zero.", "",
             "## Remaining dataset (excluding the previously explored Math-87b)", "",
             f"Complete bugs: **{remaining_stats['bugs']} / {len(remaining_rows)}**.", ""]
    if remaining_stats["bugs"]:
        lines += [_table(remaining_stats), ""]
        paired = remaining_stats["jev_vs_fonte"]
        lines += [f"Against Fonte, JevBisect wins / ties / loses on **{paired['wins']} / "
                  f"{paired['ties']} / {paired['losses']}** bugs. Mean tests saved per bug: "
                  f"**{paired['mean_tests_saved']:.3f}** (positive favors Jev).", ""]
        if paired["mean_tests_saved_bootstrap_95ci"]:
            lo, hi = paired["mean_tests_saved_bootstrap_95ci"]
            lines += [f"Paired bootstrap 95% interval for mean tests saved: **[{lo:.3f}, {hi:.3f}]** "
                      "(10,000 bug-level resamples, seed 20261029; exploratory, not project-cluster adjusted).", ""]
    else:
        lines += ["No complete paired results for the remaining bugs yet.", ""]
    lines += ["## All available paired results, including Math-87b", "", _table(all_stats), "",
              "## Dataset coverage", "",
              "| Project | Requested bugs | Complete bugs | Bugs with context-limit errors |",
              "|---|---:|---:|---:|"]
    for project, row in coverage.iterrows():
        lines.append(f"| {project} | {int(row.requested)} | {int(row.complete)} | {int(row.context_failed)} |")
    if len(excluded):
        lines += ["", "Excluded cases can disproportionately involve large commits or particular projects. "
                  "The paired statistics describe the completed cohort only."]
    lines += ["", "## Interpretation and reproducibility", "",
              "- Test outcomes are simulated from the known inducing commit with one monotone transition. "
              "Endpoint tests are excluded. These are simulated test counts, not measured build/test runtime.",
              "- Ranking uses the worst rank within a tie, matching Fonte's max-rank convention. "
              "A one-candidate bug needs zero search tests; aggregate reductions use total test counts.",
              "- Stored issue reports are used verbatim and may mention fixes or culprits. "
              "Treat this as an exploratory comparison, not a leakage-controlled paper result.",
              "- Scoring uses the same pinned model and question for every commit. Model costs and "
              "latency are separate from simulated test savings. Cached scores avoid repeat charges.",
              "- At eta zero, Jev weights are proportional to scores. Zero-weight candidates remain; "
              "a zero-mass active interval uses midpoint search. All-zero original scores are an evaluation error.",
              "- [Manifest](manifest.json), [per-bug results](per_bug.csv), [per-project results](per_project.csv), "
              "and [machine-readable statistics](statistics.json) accompany the report. "
              "Each `bugs/<bug>/` directory contains exact inputs, request previews, and available traces.", ""]
    usage_path = directory / "run_usage.json"
    if usage_path.exists():
        usage = read_json(usage_path)
        lines += ["## API usage", "",
                  f"Successful new API calls (including resumed runs): **{usage['successful_api_calls']}**; "
                  f"reported input tokens: **{usage['successful_input_tokens']:,}**. "
                  f"Estimated successful-call cost: **${usage['estimated_success_cost_usd']:.4f}** "
                  "at [$0.042 per million input tokens](https://docs.typesafe.ai/models).", "",
                  f"Conservative budget accounting: **${usage['conservative_accounted_cost_usd']:.4f}**. "
                  "Failed calls are reserved at the default request limit because billed usage is unknown; "
                  "this accounting is not a billing statement.", ""]
        progress_path = directory / "progress.json"
        if progress_path.exists():
            progress = read_json(progress_path)
            lines += [f"The last scoring pass processed **{progress['completed_tasks']} / "
                      f"{progress['total_tasks']}** unique uncached requests in "
                      f"**{progress['elapsed_seconds'] / 60:.1f} minutes** with concurrent calls. "
                      "This includes failed/deferred requests and excludes initial Fonte preparation.", ""]
    plot_frame = complete[complete.bug != "Math-87b"] if len(complete) else complete
    if len(plot_frame):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 180, "axes.spines.top": False,
                             "axes.spines.right": False, "font.size": 10})

        def save(fig, name):
            fig.tight_layout()
            for extension in ("png", "pdf"):
                fig.savefig(directory / f"{name}.{extension}", bbox_inches="tight")
            plt.close(fig)
            lines.extend([f"![{name.replace('_', ' ')}]({name}.png)", ""])

        lines += ["## Plots (remaining bugs with complete scores)", ""]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(plot_frame.fonte_tests, plot_frame.jev_tests, alpha=.55, color="#d97706", edgecolor="white")
        maximum = max(plot_frame.fonte_tests.max(), plot_frame.jev_tests.max()) + 1
        ax.plot([0, maximum], [0, maximum], "--", color="#64748b", linewidth=1)
        ax.set(xlabel="Fonte tests", ylabel="JevBisect tests", title=f"Paired search cost · {len(plot_frame)} bugs",
               xlim=(-.5, maximum), ylim=(-.5, maximum))
        save(fig, "tests_scatter")
        savings = (plot_frame.fonte_tests - plot_frame.jev_tests).astype(int)
        counts = savings.value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(counts.index, counts.values, color=["#0f766e" if x > 0 else "#dc2626" if x < 0 else "#64748b" for x in counts.index])
        ax.set(xlabel="Fonte tests − JevBisect tests (positive favors Jev)", ylabel="Bugs", title="Tests saved per bug")
        save(fig, "tests_saved")
        fig, ax = plt.subplots(figsize=(7, 4))
        project = plot_frame.groupby("project")[["fonte_tests", "jev_tests"]].mean()
        project.plot.bar(ax=ax, color=["#2563eb", "#d97706"], rot=35)
        ax.set(xlabel="Project", ylabel="Mean simulated tests", title="Search cost by project")
        ax.legend(["Fonte", "JevBisect"])
        save(fig, "project_means")
    (directory / "summary.md").write_text("\n".join(lines), encoding="utf-8")
