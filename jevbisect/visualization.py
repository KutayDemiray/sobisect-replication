"""Offline views of saved benchmark results; no scoring or Fonte recomputation."""

import json
import hashlib
import math
from pathlib import Path

import pandas as pd

from .bisection import make_weights
from .comparison import align_jev_scores, replay_trace, simulate_weights
from .data import read_json, read_prepared
from .questions import saved_request_limit
from .scoring import requests_for

COLORS = {"Standard": "#64748b", "Fonte": "#2563eb", "JevBisect": "#d97706",
          "Clef Flash": "#059669", "Ollama": "#059669"}
BIC_COLOR = "#dc2626"
DEFAULT_PLOT_ETAS = (0,)
DEFAULT_SENSITIVITY_ETAS = (0, .1, .2, .5)


def jev_label(eta):
    return model_label("JevBisect", eta)


def model_label(method, eta):
    return method if eta == 0 else f"{method} (η={eta:g})"


def eta_plot_colors(mixes=DEFAULT_SENSITIVITY_ETAS, method="JevBisect"):
    """One shared palette for dataset, single-bug and paper figures."""
    palette = ("#d97706", "#7c3aed", "#0f766e", "#db2777", "#92400e", "#475569")
    if method in ("Clef Flash", "Ollama"):
        palette = (COLORS[method], "#047857", "#65a30d", "#15803d", "#84cc16", "#166534")
    return {model_label(method, eta): palette[i % len(palette)] for i, eta in enumerate(mixes)}


def case_with_etas(case, mixes=DEFAULT_PLOT_ETAS):
    """Derive display traces without altering the saved benchmark case."""
    methods = {name: case["methods"][name] for name in ("Standard", "Fonte") if name in case["methods"]}
    scorers = case.get("scored_methods", ["JevBisect"])
    colors = dict(COLORS)
    for method in scorers:
        colors.update(eta_plot_colors(mixes, method))
        source = case["methods"].get(method)
        if source is not None:
            for eta in mixes:
                weights = make_weights(source["scores"], eta)
                result = simulate_weights(case["commits"], weights, case["bic"])
                methods[model_label(method, eta)] = {
                    "tests": result["test_count"], "trace": replay_trace(case["commits"], result),
                    "weights": weights, "scores": source["scores"], "bic_rank": source["bic_rank"]}
    return {**case, "methods": methods, "plot_etas": list(mixes),
            "plot_colors": colors,
            "plot_method_order": ["Standard", "Fonte", *[model_label(m, eta) for m in scorers for eta in mixes]]}


def load_cases(directory):
    """Load and check saved traces, retaining incomplete cases as explicitly pending."""
    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    limit = saved_request_limit(manifest)
    frame = pd.read_csv(directory / "per_bug.csv")
    if frame.bug.duplicated().any():
        raise ValueError("Duplicate bugs in saved benchmark")
    cases = {}
    for row in frame.to_dict("records"):
        bug = row["bug"]
        bug_dir = directory / "bugs" / bug
        case = {"bug": bug, "status": row["status"], "methods": {},
                "missing_scores": int(row.get("missing_scores", 0) or 0)
                if pd.notna(row.get("missing_scores")) else 0,
                "note": str(row["error"]) if pd.notna(row.get("error")) else ""}
        cases[bug] = case
        if row["status"] == "preparation_error":
            continue
        source = read_json(bug_dir / "fonte.json")
        dataset = read_prepared(bug_dir / "input.json", manifest)
        # Compare exact model-visible evidence across providers, excluding only the model name.
        evidence = [(c["sha"], request["state"], request["questions"])
                    for c, request, _ in requests_for(dataset, manifest["model"], manifest["max_diff_chars"],
                                                       max_request_bytes=limit,
                                                       question_version=manifest["question_version"])]
        case["evidence_hash"] = hashlib.sha256(
            json.dumps(evidence, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        commits = source["commits"]
        if commits != [c["sha"] for c in dataset["commits"]]:
            raise ValueError(f"{bug}: saved Fonte and input candidates differ")
        votes = source["votes"]
        if len(votes) != len(commits) or any(not math.isfinite(v) or v <= 0 for v in votes):
            raise ValueError(f"{bug}: invalid saved Fonte votes")
        bic = source["bic"]
        bic_index = commits.index(bic)
        case.update(commits=commits, bic=bic, bic_index=bic_index, candidate_count=len(commits),
                    issue_title=dataset["issue"]["title"],
                    messages=[c["message"] for c in dataset["commits"]],
                    uniform_mix=manifest["uniform_mix"])

        def add_method(name, result, weights, scores=None):
            if result["found_commit"] != bic:
                raise ValueError(f"{bug}: {name} trace reports a different BIC")
            trace = replay_trace(commits, result)
            if any(t["outcome"] != ("bad" if t["index"] <= bic_index else "good") for t in trace):
                raise ValueError(f"{bug}: {name} trace has inconsistent simulated outcomes")
            column = {"Standard": "standard_tests", "Fonte": "fonte_tests", "JevBisect": "jev_tests"}[name]
            if result["test_count"] != row[column]:
                raise ValueError(f"{bug}: {name} trace and per-bug statistics differ")
            case["methods"][name] = {"tests": result["test_count"], "trace": trace,
                                    "weights": weights, "scores": scores,
                                    "bic_rank": sum(s >= scores[bic_index] for s in scores)
                                    if scores is not None else None}

        add_method("Standard", source["standard"], [1 / len(commits)] * len(commits))
        add_method("Fonte", source["fonte"], [v / math.fsum(votes) for v in votes], votes)
        # The CSV status controls eligibility, even if stale Jev files still exist.
        if row["status"] == "complete":
            artifact = read_json(bug_dir / "jev_scores.json")
            sources = ("ollama", "jev") if manifest.get("backend") == "ollama" else ("jev",)
            aligned = align_jev_scores(artifact, dataset, manifest["model"], manifest["max_diff_chars"],
                                       score_sources=sources, max_request_bytes=limit,
                                       question_version=manifest["question_version"])
            scores = [c["score"] for c in aligned]
            weights = make_weights(scores, manifest["uniform_mix"])
            result = read_json(bug_dir / "jev_simulation.json")
            expected = simulate_weights(commits, weights, bic)
            if result != expected:
                raise ValueError(f"{bug}: saved Jev traversal differs from the recorded weights/settings")
            add_method("JevBisect", result, weights, scores)
    return manifest, frame, cases


def case_tables(case):
    """Summary and full traversal, including exact inclusive candidate bounds."""
    summary, steps = [], []
    for method in case.get("plot_method_order", ("Standard", "Fonte", "JevBisect")):
        data = case["methods"].get(method)
        summary.append({"method": method, "status": "ready" if data else "unavailable",
                        "tests": data["tests"] if data else None,
                        "BIC_rank": data["bic_rank"] if data else None,
                        "pivot_indices": " → ".join(str(t["index"]) for t in data["trace"])
                        or "No additional tests" if data else "Missing scores"})
        if data:
            for t in data["trace"]:
                steps.append({"method": method, "step": t["step"], "pivot_index": t["index"],
                              "commit": t["sha"], "outcome": t["outcome"],
                              "candidates_before": f"{t['bad_before']}–{t['good_before'] - 1}",
                              "candidates_after": f"{t['bad_after']}–{t['good_after'] - 1}",
                              "remaining": t["remaining_after"],
                              "eliminated": t["remaining_before"] - t["remaining_after"],
                              "commit_message": case["messages"][t["index"]]})
    return pd.DataFrame(summary), pd.DataFrame(steps, columns=[
        "method", "step", "pivot_index", "commit", "outcome", "candidates_before",
        "candidates_after", "remaining", "eliminated", "commit_message"])


def plot_overview(frame, exclude_reference=True, cases=None, mixes=DEFAULT_PLOT_ETAS):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    cohort = frame[frame.bug.ne("Math-87b")] if exclude_reference else frame
    paired = cohort[cohort.status.eq("complete")].copy()
    methods = {"Fonte": "fonte_tests", "JevBisect": "jev_tests"}
    colors = dict(COLORS)
    if cases is not None:
        methods = {"Fonte": "fonte_tests"}
        scorers = next(iter(cases.values()), {}).get("aggregate_scorers", ["JevBisect"])
        for method in scorers:
            colors.update(eta_plot_colors(mixes, method))
            for eta in mixes:
                name = model_label(method, eta)
                paired[name] = [case_with_etas(cases[bug], (eta,))["methods"][name]["tests"] for bug in paired.bug]
                methods[name] = name
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    fig.suptitle(f"Saved benchmark · {len(paired)}/{len(cohort)} bugs with complete paired results")
    ax = axes[0]
    if len(paired):
        for index, (method, column) in enumerate(methods.items()):
            counts = paired.groupby(["standard_tests", column]).size().reset_index(name="bugs")
            ax.scatter(counts.standard_tests, counts[column], s=50 + 20 * counts.bugs,
                       color=colors[method], alpha=.45, marker=("o", "s", "^", "D", "v")[index % 5],
                       label="Fonte (original)" if method == "Fonte" else method)
        maximum = max(paired[["standard_tests", *methods.values()]].max()) + 1
        ax.plot([0, maximum], [0, maximum], "--", color="#94a3b8")
        ax.set(xlim=(-.7, maximum), ylim=(-.7, maximum))
        ax.legend(frameon=False, fontsize=8)
        width = .8 / len(methods)
        for index, (method, column) in enumerate(methods.items()):
            offset = (index - (len(methods) - 1) / 2) * width
            savings = (paired.standard_tests - paired[column]).astype(int).value_counts().sort_index()
            axes[1].bar(savings.index + offset, savings.values, width=width,
                        color=colors[method], label="Fonte (original)" if method == "Fonte" else method)
        axes[1].axvline(0, color=COLORS["Standard"], linestyle="--", linewidth=1)
        axes[1].legend(frameon=False, fontsize=8)
    else:
        for panel in axes[:2]:
            panel.text(.5, .5, "No complete paired results", transform=panel.transAxes, ha="center")
    ax.set(xlabel="Standard bisection tests", ylabel="Guided bisection tests", title="Marker area = number of bugs")
    axes[1].set(xlabel="Standard tests − method tests", ylabel="Bugs", title="Positive = fewer tests than standard")
    for panel in axes[:2]:
        panel.xaxis.set_major_locator(MaxNLocator(integer=True))
        panel.yaxis.set_major_locator(MaxNLocator(integer=True))
    coverage = cohort.assign(complete=cohort.status.eq("complete")).groupby("project").agg(
        total=("bug", "size"), complete=("complete", "sum"))
    axes[2].barh(coverage.index, coverage.complete, label="Complete", color="#0f766e")
    axes[2].barh(coverage.index, coverage.total - coverage.complete, left=coverage.complete,
                 label="Incomplete", color="#cbd5e1")
    axes[2].set(xlabel="Requested bugs", title="Coverage by project")
    axes[2].legend(frameon=False)
    return fig


def plot_case(case):
    """Weight distributions plus active interval after each test, on common axes."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    methods = case.get("plot_method_order", ["Standard", "Fonte", "JevBisect"])
    colors = {**COLORS, **eta_plot_colors(case.get("plot_etas", DEFAULT_PLOT_ETAS)), **case.get("plot_colors", {})}
    fig, axes = plt.subplots(len(methods), 2, figsize=(12, 2.7 * len(methods)), squeeze=False, layout="constrained")
    if not case["methods"]:
        for ax in axes.flat:
            ax.text(.5, .5, "Preparation failed", transform=ax.transAxes, ha="center")
        return fig
    n, bic = case["candidate_count"], case["bic_index"]
    max_weight = max(max(case["methods"][m]["weights"]) for m in methods if m in case["methods"])
    max_tests = max(case["methods"][m]["tests"] for m in methods if m in case["methods"])
    for row, method in enumerate(methods):
        top, bottom = axes[row]
        data = case["methods"].get(method)
        label = "Fonte (original)" if method == "Fonte" else method
        top.set_title(f"{label} · {data['tests']} tests" if data else f"{label} · unavailable")
        for ax in (top, bottom):
            ax.set_xlim(-.6, n - .4)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
            ax.set_xlabel("Candidate index · newest → oldest")
            ax.axvline(bic, color=BIC_COLOR, linestyle=":", linewidth=1)
        if data is None:
            for ax in (top, bottom):
                ax.text(.5, .5, "Complete compatible scores unavailable\nNo traversal simulated",
                        transform=ax.transAxes, ha="center", va="center", color="#64748b")
            continue
        top.bar(range(n), data["weights"], color=[BIC_COLOR if i == bic else colors[method] for i in range(n)])
        top.set(ylim=(0, max_weight * 1.45), ylabel="Normalized search weight")
        for t in data["trace"]:
            top.annotate(f"{t['step']}:{t['outcome'][0].upper()}",
                         (t["index"], data["weights"][t["index"]]),
                         xytext=(0, 8 + 13 * ((t["step"] - 1) % 3)), textcoords="offset points",
                         ha="center", fontsize=8, arrowprops={"arrowstyle": "-", "color": "#64748b"})
        bottom.barh(0, n, left=-.5, height=.55, color=colors[method], alpha=.2)
        for t in data["trace"]:
            bottom.barh(t["step"], t["remaining_after"], left=t["bad_after"] - .5,
                        height=.55, color=colors[method], alpha=.3)
            bottom.scatter(t["index"], t["step"], color="#0f766e" if t["outcome"] == "good" else BIC_COLOR,
                           marker="o" if t["outcome"] == "good" else "X", s=42, zorder=3)
        bottom.scatter(bic, data["tests"], marker="*", s=140, color=BIC_COLOR, zorder=4)
        bottom.set(ylim=(max_tests + .7, -.7), ylabel="Tests completed")
        bottom.yaxis.set_major_locator(MaxNLocator(integer=True))
        bottom.set_title("Shaded = remaining candidates · red star = isolated BIC", fontsize=10)
    fig.suptitle(f"{case['bug']} · BIC index {bic}\n"
                 "Pivot labels: step:G (good) / step:B (bad) · red line/bar = BIC", fontsize=12)
    return fig


def plot_progress(case):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    colors = {**COLORS, **eta_plot_colors(case.get("plot_etas", DEFAULT_PLOT_ETAS)), **case.get("plot_colors", {})}
    styles = {model_label(method, eta): ("-", "--", "-.", ":")[i % 4]
              for method in case.get("scored_methods", ["JevBisect"])
              for i, eta in enumerate(case.get("plot_etas", DEFAULT_PLOT_ETAS))}
    styles["Standard"] = "--"
    for method, data in case["methods"].items():
        remaining = [case["candidate_count"]] + [t["remaining_after"] for t in data["trace"]]
        label = "Fonte (original)" if method == "Fonte" else method
        ax.step(range(len(remaining)), remaining, where="post", label=f"{label} ({data['tests']} tests)",
                color=colors[method], linestyle=styles.get(method, "-"), marker="o", alpha=.8)
    ax.set(xlabel="Simulated tests completed", ylabel="Candidates remaining (log scale)",
           title=f"{case['bug']} · search progress", yscale="log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=.15)
    if case["methods"]:
        ax.legend(frameon=False)
    return fig


def write_explorer(cases, manifest, path, initial_bug="Math-87b"):
    """Standalone HTML/SVG explorer: no widget install, CDN, API, or web server."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"cases": cases, "model": manifest["model"], "eta": manifest["uniform_mix"],
               "methods": ["Standard", "Fonte", *manifest.get("display_scorers", ["JevBisect"])],
               "models": {name: spec["model"] for name, spec in manifest.get("scorers", {}).items()},
               "colors": COLORS,
               "initialBug": initial_bug if initial_bug in cases else next(iter(cases), None)}
    # Safe in an HTML script tag even if a stored issue/message contains markup.
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
    template = Path(__file__).with_name("trace_explorer.html").read_text(encoding="utf-8")
    path.write_text(template.replace("__BENCHMARK_DATA__", data), encoding="utf-8")
    return path
