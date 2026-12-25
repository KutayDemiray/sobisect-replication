"""Reproducible paper figures from validated saved results, without API calls."""

import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .bisection import make_weights, select_pivot
from .comparison import simulate_weights, smoothed_fonte_weights
from .data import read_json, write_json
from .visualization import COLORS, DEFAULT_PLOT_ETAS, DEFAULT_SENSITIVITY_ETAS, eta_plot_colors, model_label
from .model_comparison import method_summary, scorer_spec

METHODS = {"Standard": "standard_tests", "Fonte": "fonte_tests", "JevBisect": "jev_tests"}
ETA_GRID = (0, .01, .025, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1)


def paired_effects(frame, samples=10000, seed=20261114, methods=None, comparisons=None):
    """Positive savings favor the method; all differences use the same bugs.

    Project intervals resample whole projects, retaining the bug-weighted estimand.
    A single project cannot support a project bootstrap interval.
    """
    rng = np.random.default_rng(seed)
    methods = METHODS if methods is None else methods
    comparisons = ([("Standard", "Fonte"), ("Standard", "JevBisect"), ("Fonte", "JevBisect")]
                   if comparisons is None else comparisons)
    rows = []
    for baseline, method in comparisons:
        delta = (frame[methods[baseline]] - frame[methods[method]]).to_numpy(float)
        if not len(delta):
            continue
        means = rng.choice(delta, size=(samples, len(delta)), replace=True).mean(axis=1)
        lo, hi = np.quantile(means, [.025, .975]) if len(delta) > 1 else (np.nan, np.nan)
        grouped = pd.DataFrame({"project": frame.project.to_numpy(), "delta": delta}).groupby("project").delta
        totals, sizes = grouped.sum().to_numpy(), grouped.size().to_numpy()
        cluster_lo, cluster_hi = np.nan, np.nan
        if len(totals) > 1:
            draws = rng.integers(len(totals), size=(samples, len(totals)))
            cluster_lo, cluster_hi = np.quantile(totals[draws].sum(axis=1) / sizes[draws].sum(axis=1), [.025, .975])
        baseline_total = frame[methods[baseline]].sum()
        rows.append({"baseline": baseline, "method": method, "bugs": len(delta),
                     "wins": int((delta > 0).sum()), "ties": int((delta == 0).sum()),
                     "losses": int((delta < 0).sum()), "mean_checks_saved": delta.mean(),
                     "bug_bootstrap_low": lo, "bug_bootstrap_high": hi,
                     "project_bootstrap_low": cluster_lo, "project_bootstrap_high": cluster_hi,
                     "total_check_reduction_fraction": delta.sum() / baseline_total if baseline_total else np.nan})
    return pd.DataFrame(rows)


def decision_depths(weights, midpoint=False):
    """Exact number of tests for every possible BIC position in a fixed history.

    The counterfactual positions do not represent additional observed faults.
    Scores stay fixed; no assumption about their calibration is made.
    """
    if not weights or any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Expected a nonempty sequence of finite nonnegative weights")
    depths = [0] * len(weights)
    pending = [(0, len(weights), 0)]
    while pending:
        bad, good, depth = pending.pop()
        if good - bad == 1:
            depths[bad] = depth
            continue
        pivot = (bad + good) // 2 if midpoint else select_pivot(weights, bad, good)
        pending.extend([(bad, pivot, depth + 1), (pivot, good, depth + 1)])
    return depths


def robustness_table(cases, bugs, methods=("Standard", "JevBisect")):
    """Standard and Jev worst-case depths, distinct from the observed maximum."""
    rows = []
    for bug in bugs:
        case = cases[bug]
        for method in methods:
            depths = decision_depths(case["methods"][method]["weights"], midpoint=method == "Standard")
            if depths[case["bic_index"]] != case["methods"][method]["tests"]:
                raise ValueError(f"{bug}: {method} decision tree differs from saved result")
            rows.append({"bug": bug, "method": method, "candidate_count": case["candidate_count"],
                         "observed_checks": depths[case["bic_index"]],
                         "worst_case_checks": max(depths),
                         "uniform_location_mean_checks": float(np.mean(depths))})
    return pd.DataFrame(rows)


def smoothing_table(cases, bugs, mixes, methods=("Fonte", "JevBisect")):
    """Post hoc sensitivity only: reuse scores, candidate sets and monotone oracle."""
    mixes = tuple(float(mix) for mix in mixes)
    if not mixes or len(set(mixes)) != len(mixes) or any(
        not math.isfinite(mix) or not 0 <= mix <= 1 for mix in mixes
    ):
        raise ValueError("Eta grid must contain unique finite values in [0, 1]")
    rows = []
    for bug in bugs:
        case = cases[bug]
        standard_depths = decision_depths(case["methods"]["Standard"]["weights"], midpoint=True)
        for mix in mixes:
            for method in methods:
                scores = case["methods"][method]["scores"]
                weights = (smoothed_fonte_weights(scores, mix) if method == "Fonte"
                           else make_weights(scores, mix))
                result = simulate_weights(case["commits"], weights, case["bic"])
                depths = decision_depths(weights)
                if depths[case["bic_index"]] != result["test_count"]:
                    raise ValueError(f"{bug}: eta={mix} tree and simulation disagree")
                if mix == 1 and depths != standard_depths:
                    raise ValueError(f"{bug}: eta=1 must reproduce every standard search depth")
                rows.append({"bug": bug, "method": method, "uniform_mix": mix,
                             "checks": result["test_count"],
                             "worst_case_checks": max(depths),
                             "standard_worst_case_checks": max(standard_depths),
                             "standard_checks": case["methods"]["Standard"]["tests"],
                             "fonte_original_checks": case["methods"]["Fonte"]["tests"]})
    return pd.DataFrame(rows)


def smoothing_summary(sensitivity):
    """One row per method/eta on an identical paired bug cohort."""
    rows = []
    expected = None
    for (method, mix), group in sensitivity.groupby(["method", "uniform_mix"], sort=True):
        bugs = frozenset(group.bug)
        if len(bugs) != len(group) or (expected is not None and bugs != expected):
            raise ValueError("Every method/eta must use the same unique bugs")
        expected = bugs
        saved = group.standard_checks - group.checks
        rows.append({"method": method, "uniform_mix": mix, "bugs": len(group),
                     "mean_checks": group.checks.mean(), "median_checks": group.checks.median(),
                     "p95_checks": group.checks.quantile(.95), "max_observed_checks": group.checks.max(),
                     "max_worst_case_checks": group.worst_case_checks.max(),
                     "mean_checks_saved_vs_standard": saved.mean(),
                     "mean_checks_saved_vs_native_fonte": (group.fonte_original_checks - group.checks).mean(),
                     "wins_vs_standard": int((saved > 0).sum()),
                     "ties_vs_standard": int((saved == 0).sum()),
                     "losses_vs_standard": int((saved < 0).sum()),
                     "regression_fraction_vs_standard": float((saved < 0).mean())})
    return pd.DataFrame(rows)


def cost_table(frame, price_per_million, prefix="jev"):
    """Historical successful-request evidence cost, including reused responses.

    Summed request latency is a serial proxy, not concurrent wall-clock runtime.
    Missing timing/token records remain unknown, never zero.
    """
    columns = ["bug", "candidate_count", "standard_tests", "fonte_tests", f"{prefix}_tests",
               f"{prefix}_input_tokens", f"{prefix}_scoring_seconds"]
    result = frame.reindex(columns=columns).copy()
    for column in (f"{prefix}_input_tokens", f"{prefix}_scoring_seconds"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if (result[column].dropna() < 0).any():
            raise ValueError(f"Negative {column}")
    result["input_tokens"] = result[f"{prefix}_input_tokens"]
    result["scoring_seconds"] = result[f"{prefix}_scoring_seconds"]
    result["successful_evidence_cost_usd"] = (result.input_tokens * price_per_million / 1e6
                                              if price_per_million is not None else np.nan)
    saved = result.standard_tests - result[f"{prefix}_tests"]
    result["checks_saved_vs_standard"] = saved
    result["serial_break_even_check_seconds"] = result.scoring_seconds / saved.where(saved > 0)
    result["break_even_status"] = np.where(
        saved <= 0, "no break-even with positive overhead",
        np.where(result.scoring_seconds.isna(), "timing unavailable", "finite"))
    return result


def plot_check_histogram(frame, methods=None):
    """Grouped integer check-count frequencies on the common complete cohort."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    methods = METHODS if methods is None else methods
    values = frame[list(methods.values())].to_numpy(dtype=float)
    if not len(frame) or not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Histogram needs nonempty, finite, nonnegative integer check counts")
    counts = pd.DataFrame({"checks": np.arange(int(values.max()) + 1)})
    fig, ax = plt.subplots(figsize=(8.5, 4.3), layout="constrained")
    width = .8 / len(methods)
    for i, (method, column) in enumerate(methods.items()):
        counts[method] = (frame[column].value_counts().reindex(counts.checks, fill_value=0)
                          .to_numpy(dtype=int))
        bars = ax.bar(counts.checks + (i - (len(methods) - 1) / 2) * width, counts[method], width=width,
                      color=COLORS[method], label="Standard bisection" if method == "Standard" else method,
                      edgecolor="white", linewidth=.4, zorder=3)
        ax.bar_label(bars, labels=[str(v) if v else "" for v in counts[method]], padding=3, fontsize=8)
    ax.set(xlabel="Number of commit checks", ylabel="Number of bugs",
           title=f"Check-count distribution",
           xticks=counts.checks, xlim=(-.65, counts.checks.max() + .65),
           ylim=(0, counts[list(methods)].to_numpy().max() * 1.2 + 1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=.18, zorder=0)
    ax.legend(frameon=False)
    return fig, counts


def _ecdf(ax, values, label, color, **kwargs):
    values = np.sort(np.asarray(values, dtype=float))
    if len(values):
        ax.step(np.r_[0, values], np.r_[0, np.arange(1, len(values) + 1) / len(values)],
                where="post", label=label, color=color, **kwargs)


def _plot_check_comparison(frame, methods, comparisons, colors, styles):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for method, column in methods.items():
        _ecdf(axes[0], frame[column], method, colors[method], linestyle=styles[method])
    axes[0].set(xlabel="Commit check budget", ylabel="Fraction of paired bugs isolated",
                title=f"Simulated recovery within budget (n={len(frame)})", ylim=(0, 1.04))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(frameon=False, fontsize=8)
    for i, row in comparisons.iterrows():
        axes[1].plot(row.mean_checks_saved, i, "o", color=colors[row.method])
        # Draw interval endpoints directly: percentile CIs need not contain the point estimate.
        for low, high, offset, width in [(row.bug_bootstrap_low, row.bug_bootstrap_high, 0, 2.5),
                                          (row.project_bootstrap_low, row.project_bootstrap_high, -.12, 1)]:
            axes[1].plot([low, high], [i + offset, i + offset], color=colors[row.method], linewidth=width)
    axes[1].set(yticks=range(len(comparisons)),
                yticklabels=[r.method for r in comparisons.itertuples()],
                xlabel="Mean checks saved per bug (positive = improvement)",
                title="Savings versus standard · 95% bootstrap intervals\nThick: bugs · thin: projects")
    axes[1].axvline(0, color=COLORS["Standard"], linestyle="--", linewidth=1)
    return fig


def export_paper_evaluation(directory, manifest, frame, cases, output_dir,
                            exclude_reference=True, mixes=ETA_GRID,
                            bootstrap_samples=10000, seed=20261114, plot_mixes=DEFAULT_PLOT_ETAS,
                            sensitivity_plot_mixes=DEFAULT_SENSITIVITY_ETAS):
    """Write PDF/PNG figures, source CSVs and provenance; return tables and figures."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    directory, output_dir = Path(directory), Path(output_dir)
    methods = manifest.get("methods", METHODS)
    scorers = manifest.get("scorers", {"JevBisect": scorer_spec(manifest)})
    # Standalone Ollama exports use the legacy jev_* columns without mislabelling the model.
    if manifest.get("backend") == "ollama" and "methods" not in manifest:
        label = "Clef Flash" if manifest["model"].startswith("clef-flash:") else "Ollama"
        methods = {"Standard": "standard_tests", "Fonte": "fonte_tests", label: "jev_tests"}
        scorers = {label: scorer_spec(manifest)}
        cases = {bug: {**case, "methods": {label if m == "JevBisect" else m: data
                                           for m, data in case["methods"].items()}}
                 for bug, case in cases.items()}
    cohort = frame[frame.bug.ne("Math-87b")].copy() if exclude_reference else frame.copy()
    paired = cohort[cohort.status.eq("complete")].copy()
    if paired.empty:
        raise ValueError("No complete paired results for paper evaluation")
    if not set(paired.bug).issubset(cases):
        raise ValueError("Missing validated cases")
    if any(cases[bug]["status"] != "complete" for bug in paired.bug):
        raise ValueError("CSV and validated case eligibility differ")
    for method, column in methods.items():
        if not np.isfinite(paired[column]).all():
            raise ValueError(f"Missing/nonfinite checks for {method}")
        if any(row[column] != cases[row.bug]["methods"][method]["tests"] for _, row in paired.iterrows()):
            raise ValueError(f"CSV and validated {method} counts differ")
    for method, spec in scorers.items():
        price = spec.get("price_per_million_input_tokens_usd")
        if price is None and spec["backend"] != "ollama":
            raise ValueError(f"Historical input-token price required for {method}")
        if price is not None and (not math.isfinite(price) or price < 0):
            raise ValueError(f"Invalid historical input-token price for {method}")
    comparisons = [(a, b) for i, a in enumerate(methods) for b in list(methods)[i + 1:]]
    effects = paired_effects(paired, bootstrap_samples, seed, methods, comparisons)
    robust = robustness_table(cases, paired.bug, ("Standard", *scorers))
    mixes = tuple(mixes)
    sensitivity = smoothing_table(cases, paired.bug, mixes, ("Fonte", *scorers))
    eta_summary = smoothing_summary(sensitivity)
    plot_mixes = tuple(float(eta) for eta in plot_mixes)
    if not plot_mixes or len(set(plot_mixes)) != len(plot_mixes) or not set(plot_mixes).issubset(mixes):
        raise ValueError("Plot eta values must be a nonempty unique subset of the computed grid")
    sensitivity_plot_mixes = tuple(float(eta) for eta in sensitivity_plot_mixes)
    if not sensitivity_plot_mixes or len(set(sensitivity_plot_mixes)) != len(sensitivity_plot_mixes) or not set(sensitivity_plot_mixes).issubset(mixes):
        raise ValueError("Sensitivity plot eta values must be a nonempty unique subset of the computed grid")
    study_mixes = tuple(dict.fromkeys((*plot_mixes, *sensitivity_plot_mixes)))
    plot_frame = paired.copy()
    study_methods = {"Standard": "standard_tests", "Fonte (original)": "fonte_tests"}
    plot_colors = {"Standard": COLORS["Standard"], "Fonte (original)": COLORS["Fonte"]}
    line_styles = {"Standard": "--", "Fonte (original)": "-"}
    for method in scorers:
        plot_colors.update(eta_plot_colors(study_mixes, method))
        for i, eta in enumerate(study_mixes):
            name = model_label(method, eta)
            plot_frame[name] = plot_frame.bug.map(sensitivity[
                sensitivity.method.eq(method) & sensitivity.uniform_mix.eq(eta)].set_index("bug").checks)
            study_methods[name] = name
            line_styles[name] = ("-", "--", "-.", ":")[i % 4]
    main_names = {"Standard", "Fonte (original)", *[model_label(m, eta) for m in scorers for eta in plot_mixes]}
    plot_methods = {name: column for name, column in study_methods.items() if name in main_names}
    sensitivity_effects = paired_effects(plot_frame, bootstrap_samples, seed, methods=study_methods,
                                        comparisons=[("Standard", method) for method in study_methods if method != "Standard"])
    display_effects = paired_effects(plot_frame, bootstrap_samples, seed, methods=plot_methods,
                                    comparisons=[("Standard", method) for method in plot_methods if method != "Standard"])
    costs = pd.concat([
        cost_table(paired, spec.get("price_per_million_input_tokens_usd"), spec["prefix"]).assign(
            method=method, model=spec["model"], backend=spec["backend"],
            cost_status="local cost not estimated" if spec["backend"] == "ollama" else "historical token estimate")
        for method, spec in scorers.items()], ignore_index=True)
    coverage = cohort.assign(complete=cohort.status.eq("complete")).groupby("project").agg(
        requested=("bug", "size"), complete=("complete", "sum"))
    tables = {"method_summary": method_summary(paired, methods), "paired_effects": effects,
              "per_bug": paired, "coverage": coverage.reset_index(),
              "counterfactual_depths": robust, "smoothing_sensitivity": sensitivity,
              "smoothing_summary": eta_summary,
              "plotted_checks": plot_frame[["bug", "project", "candidate_count", *plot_methods.values()]],
              "plotted_paired_effects": display_effects,
              "sensitivity_plotted_checks": plot_frame[["bug", "project", "candidate_count", *study_methods.values()]],
              "sensitivity_paired_effects": sensitivity_effects,
              "inference_costs": costs}
    figures = {}
    # Preserve the caller's notebook style; embed vector text for paper editing.
    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 11, "axes.titleweight": "normal"}):
        figures["checks_histogram"], tables["checks_histogram"] = plot_check_histogram(paired, methods)
        figures["checks_and_paired_effects"] = _plot_check_comparison(
            plot_frame, plot_methods, display_effects, plot_colors, line_styles)
        figures["eta_comparison"] = _plot_check_comparison(
            plot_frame, study_methods, sensitivity_effects, plot_colors, line_styles)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        project_means = plot_frame.groupby("project")[list(plot_methods.values())].mean()
        x = np.arange(len(project_means))
        width = .8 / len(plot_methods)
        for offset, (method, column) in enumerate(plot_methods.items()):
            axes[0].bar(x + (offset - (len(plot_methods) - 1) / 2) * width, project_means[column],
                        width=width, label=method, color=plot_colors[method])
        labels = [f"{p}\n(n={int((paired.project == p).sum())})" for p in project_means.index]
        axes[0].set(xticks=x, xticklabels=labels, ylabel="Mean commit checks", title="Same complete bugs for every method")
        axes[0].set_ylim(0, max(1, float(project_means.max().max())) * 1.35)
        axes[0].tick_params(axis="x", labelrotation=60)
        axes[0].legend(frameon=False, loc="upper center", ncol=3, fontsize=8)
        axes[1].barh(coverage.index, coverage.complete, color="#0f766e", label="Complete paired")
        axes[1].barh(coverage.index, coverage.requested - coverage.complete, left=coverage.complete,
                     color="#cbd5e1", label="Incomplete")
        axes[1].set(xlabel="Requested bugs", title=f"Coverage: {len(paired)}/{len(cohort)} bugs")
        axes[1].legend(frameon=False)
        figures["project_checks_and_coverage"] = fig

        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
        for i, (method, column) in enumerate(plot_methods.items()):
            axes[0].scatter(plot_frame.candidate_count, plot_frame[column], label=method,
                            color=plot_colors[method], alpha=.4, marker=("o", "s", "^", "D", "v", "x")[i % 6])
        axes[0].set(xlabel="Candidates in fixed search history", ylabel="Observed commit checks", xscale="log",
                    title="Scale on the complete paired cohort")
        axes[0].legend(frameon=False, fontsize=8)
        _ecdf(axes[1], robust[robust.method.eq("Standard")].worst_case_checks,
              "Standard", COLORS["Standard"], linestyle="--")
        for method in scorers:
            for eta in plot_mixes:
                name = model_label(method, eta)
                selected = sensitivity[sensitivity.method.eq(method) & sensitivity.uniform_mix.eq(eta)]
                _ecdf(axes[1], selected.worst_case_checks, name, plot_colors[name], linestyle=line_styles[name])
        axes[1].set(xlabel="Worst-case checks over all BIC positions", ylabel="Fraction of histories",
                    title="Fixed weights per history", ylim=(0, 1.04))
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1].legend(frameon=False, fontsize=8)
        axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
        axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
        figures["scale_and_worst_case"] = fig

        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        metrics = ("mean_checks", "p95_checks", "max_worst_case_checks", "regression_fraction_vs_standard")
        for method in scorers:
            values = eta_summary[eta_summary.method.eq(method)]
            for ax, metric in zip(axes.flat, metrics):
                ax.plot(values.uniform_mix, values[metric], "o-", color=COLORS[method], label=f"{method} (η sweep)")
                for eta in sensitivity_plot_mixes:
                    point = values[values.uniform_mix.eq(eta)].iloc[0]
                    ax.scatter([eta], [point[metric]], color=plot_colors[model_label(method, eta)], s=50, zorder=3,
                                label="_nolegend_")
        standard_metrics = (paired.standard_tests.mean(), paired.standard_tests.quantile(.95),
                            sensitivity.standard_worst_case_checks.max(), 0)
        for ax, aggregate in zip(axes.flat, standard_metrics):
            ax.axhline(aggregate, color=COLORS["Standard"], linestyle="--", label="Standard")
            ax.set(xlabel="Uniform mixing fraction η", ylabel="Commit checks", xlim=(-.02, 1.02))
        native_metrics = (paired.fonte_tests.mean(), paired.fonte_tests.quantile(.95), None,
                          float((paired.fonte_tests > paired.standard_tests).mean()))
        for ax, reference in zip(axes.flat, native_metrics):
            if reference is not None:
                ax.axhline(reference, color=COLORS["Fonte"], linestyle=":", linewidth=1,
                            label="Fonte (original)")
            ax.legend(frameon=False, fontsize=8, loc="upper right")
        axes[0, 0].set_title("Mean checks · post hoc sensitivity")
        axes[0, 1].set_title("95th percentile of observed checks")
        for ax in axes[0]:
            ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, .9))
        axes[1, 0].set_title("Worst case over all BIC positions\nWeights fixed per history")
        axes[1, 0].yaxis.set_major_locator(MaxNLocator(integer=True))
        regression_limit = max(.1, float(eta_summary.regression_fraction_vs_standard.max()) * 1.25)
        axes[1, 1].set(title="Regression frequency versus standard", ylabel="Fraction of paired bugs",
                       ylim=(-.002, min(1.01, regression_limit)))
        axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1))
        figures["smoothing_sensitivity"] = fig

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
        for method in scorers:
            selected = costs[costs.method.eq(method)]
            priced = selected[selected.successful_evidence_cost_usd.notna()]
            if len(priced):
                axes[0].scatter(priced.candidate_count, priced.successful_evidence_cost_usd,
                                color=COLORS[method], alpha=.65, label=method)
            axes[1].scatter(selected.candidate_count, selected.scoring_seconds, color=COLORS[method],
                            alpha=.65, label=method)
        cost_title = "Historical token-price estimates"
        if any(spec["backend"] == "ollama" for spec in scorers.values()):
            cost_title += "\nLocal inference cost not estimated"
        axes[0].axhline(0, color=COLORS["Standard"], linestyle="--", label="Standard: no model inference")
        axes[0].set(xlabel="Candidates scored", ylabel="Estimated inference cost per bug (USD)",
                    title=cost_title)
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].axhline(0, color=COLORS["Standard"], linestyle="--", label="Standard: no model inference")
        axes[1].set(xlabel="Candidates scored", ylabel="Sum of request durations (seconds)",
                    title="Scoring overhead proxy\nSum of saved request durations")
        axes[1].legend(frameon=False, fontsize=8)
        timings = costs.pivot(index="bug", columns="method", values="scoring_seconds").dropna()
        modeled = plot_frame.set_index("bug").loc[timings.index]
        if len(timings):
            durations = np.geomspace(.1, 600, 100)
            axes[2].plot(durations, [float((modeled.standard_tests * t).mean()) for t in durations],
                         color=COLORS["Standard"], label="Standard: checks only")
            for method in scorers:
                for eta in plot_mixes:
                    name = model_label(method, eta)
                    counts = modeled[name].to_numpy()
                    axes[2].plot(durations, [float((timings[method].to_numpy() + counts * t).mean()) for t in durations],
                                 color=plot_colors[name], linestyle=line_styles[name], label=name)
        else:
            axes[2].text(.5, .5, "No common cohort with recorded timing", transform=axes[2].transAxes,
                         ha="center", fontsize=8)
        axes[2].set(xlabel="Assumed time per commit check (seconds)",
                    ylabel="Modeled mean seconds per bug", xscale="log", yscale="log",
                    title=f"Constant-duration scenario (n={len(modeled)})\nShared preparation omitted")
        if len(timings):
            axes[2].legend(frameon=False, fontsize=8)
        figures["inference_and_time_scenario"] = fig

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    for name, figure in figures.items():
        for extension in ("pdf", "png"):
            figure.savefig(output_dir / f"{name}.{extension}", bbox_inches="tight", dpi=300)
    observed = {name: read_json(directory / name) for name in ("progress.json", "run_usage.json")
                if (directory / name).is_file()}
    write_json(output_dir / "metadata.json", {
        "model": manifest["model"], "question_version": manifest["question_version"],
        "methods": methods, "scorers": scorers,
        "source_benchmarks": manifest.get("source_benchmarks", {}),
        "uniform_mix": manifest["uniform_mix"], "max_diff_chars": manifest["max_diff_chars"],
        "context_policy": manifest.get("context_policy"),
        "fonte": manifest["fonte"], "fonte_filtering": manifest.get("fonte_filtering"),
        "source_benchmark_created_at": manifest.get("created_at"),
        "excluded_bugs": ["Math-87b"] if exclude_reference else [],
        "requested_bugs": len(cohort), "paired_bugs": len(paired), "paired_bug_ids": list(paired.bug),
        "bootstrap_samples": bootstrap_samples, "bootstrap_seed": seed,
        "bootstrap_units": ["bug", "project (bug-weighted mean)"],
        "p95_convention": "Linear interpolation of empirical quantiles (pandas default)",
        "histogram_scope": "All selected methods, integer check counts, same complete paired cohort; zero checks retained",
        "environment": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                        "matplotlib": plt.matplotlib.__version__},
        "source_sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                          for name in ("manifest.json", "per_bug.csv")},
        "smoothing_grid": list(mixes),
        "historical_input_token_price_per_million_usd": manifest.get("price_per_million_input_tokens_usd"),
        "main_method": "Direct semantic score normalization",
        "plotted_etas": list(plot_mixes), "sensitivity_plotted_etas": list(sensitivity_plot_mixes), "smoothed_fonte_plotted": False,
        "plotted_jev_etas": list(plot_mixes), "sensitivity_plotted_jev_etas": list(sensitivity_plot_mixes),
        "smoothing_scope": "Post hoc; identical complete bugs, fixed scores and candidates; default eta unchanged",
        "historical_price_source": manifest.get("price_source"),
        "cost_scope": "Successful saved response input tokens, including reused evidence; local compute costs unknown, not zero; not invoices or failed-call charges",
        "time_scope": "Per-bug sum of saved request durations; serial proxy, not concurrent wall time",
        "evaluation": "Monotone simulated outcomes, known BIC retained, initial boundary tests excluded",
        "worst_case_scope": "Exact max depth over candidate positions for Standard and each semantic scorer; fixed weights per observed history",
        "recorded_run_accounting_all_bugs": observed,
    })
    return tables, figures
