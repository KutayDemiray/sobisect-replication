"""Join saved Jev and Clef runs on validated, identical evidence. Never calls a model."""

import copy
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .data import read_json
from .visualization import load_cases

CLEF_MODEL = "clef-flash:9b-q8_0"
CLEF_METHOD = "Clef Flash"
BASE_METHODS = {"Standard": "standard_tests", "Fonte": "fonte_tests", "JevBisect": "jev_tests"}


def method_summary(frame, methods):
    """All methods use exactly the same complete bug rows, including singletons."""
    paired = frame[frame.status.eq("complete")]
    rows = []
    for method, column in methods.items():
        if paired.empty:
            continue
        values = paired[column]
        row = {"method": method, "bugs": len(paired), "mean_checks": values.mean(),
               "median_checks": values.median(), "p95_checks": values.quantile(.95),
               "max_observed_checks": values.max(), "total_checks": values.sum(),
               "simulated_recovery_fraction": 1.0}
        rank_column = column.removesuffix("_tests") + "_rank"
        if rank_column in paired:
            ranks = paired[rank_column]
            row.update(mrr=(1 / ranks).mean(), top1=ranks.le(1).mean(), top5=ranks.le(5).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def scorer_spec(manifest, prefix="jev"):
    return {"model": manifest["model"], "backend": manifest.get("backend", "typesafe"),
            "prefix": prefix,
            "price_per_million_input_tokens_usd": manifest.get("price_per_million_input_tokens_usd"),
            "price_source": manifest.get("price_source")}


def source_record(directory):
    directory = Path(directory)
    return {"directory": str(directory.resolve()),
            "sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                       for name in ("manifest.json", "per_bug.csv") if (directory / name).is_file()}}


def load_model_comparison(directory, clef_directory=None, clef_model=CLEF_MODEL):
    """Use the primary run's requested bugs; four-way aggregates require both scores.

    Without a Clef result table, retain the Jev aggregates and show Clef as pending
    in diagnostic views. Once that table exists, even an incomplete Clef run limits
    aggregates to the common complete cohort. Mismatched evidence is an error.
    """
    manifest, frame, cases = load_cases(directory)
    manifest = {**manifest, "methods": dict(BASE_METHODS),
                "scorers": {"JevBisect": scorer_spec(manifest)},
                "display_scorers": ["JevBisect"],
                "source_benchmarks": {"JevBisect": source_record(directory)}}
    frame = frame.copy()
    frame["jev_status"] = frame.status
    for case in cases.values():
        case["scored_methods"] = ["JevBisect"]
        case["aggregate_scorers"] = ["JevBisect"]
    run_status = [{"method": "JevBisect", "model": manifest["model"], "status": "loaded",
                   "requested_bugs": len(frame), "complete_bugs": int(frame.status.eq("complete").sum())}]
    if clef_directory is None:
        return manifest, frame, cases, pd.DataFrame(run_status)

    clef_directory = Path(clef_directory)
    manifest["display_scorers"].append(CLEF_METHOD)
    for case in cases.values():
        case["scored_methods"].append(CLEF_METHOD)
    frame["clef_status"] = "pending"
    for field in ("tests", "rank", "input_tokens", "scoring_seconds", "missing_scores"):
        frame[f"clef_{field}"] = np.nan

    clef_manifest = read_json(clef_directory / "manifest.json") if (clef_directory / "manifest.json").is_file() else None
    if clef_manifest is not None:
        if clef_manifest.get("model") != clef_model or clef_manifest.get("backend") != "ollama":
            raise ValueError(f"Expected Ollama model {clef_model!r} in {clef_directory}")
    if not (clef_directory / "per_bug.csv").is_file():
        run_status.append({"method": CLEF_METHOD, "model": clef_model,
                           "status": "pending: run the Ollama benchmark to generate saved results",
                           "requested_bugs": clef_manifest.get("total_bugs") if clef_manifest else None,
                           "complete_bugs": None})
        return manifest, frame, cases, pd.DataFrame(run_status)
    if clef_manifest is None:
        raise ValueError(f"Missing manifest in {clef_directory}")

    clef_manifest, clef_frame, clef_cases = load_cases(clef_directory)
    for key in ("question_version", "max_diff_chars", "context_policy", "diff_policy",
                "fonte", "fonte_filtering", "uniform_mix"):
        if manifest.get(key) != clef_manifest.get(key):
            raise ValueError(f"Jev/Clef {key} settings differ; regenerate comparable benchmark inputs")
    by_bug = clef_frame.set_index("bug")
    for index, row in frame.iterrows():
        bug = row.bug
        case = cases[bug]
        other = clef_cases.get(bug)
        if other is not None and case["methods"] and other["methods"]:
            if any(case.get(key) != other.get(key) for key in ("commits", "bic", "evidence_hash")):
                raise ValueError(f"{bug}: Jev/Clef candidates, BIC, or model-visible evidence differ")
            for method in ("Standard", "Fonte"):
                if case["methods"][method] != other["methods"][method]:
                    raise ValueError(f"{bug}: Jev/Clef {method} baselines differ")
        status = by_bug.loc[bug, "status"] if bug in by_bug.index else "not_requested"
        frame.at[index, "clef_status"] = status
        if bug in by_bug.index:
            for field in ("tests", "rank", "input_tokens", "scoring_seconds"):
                frame.at[index, f"clef_{field}"] = by_bug.loc[bug].get(f"jev_{field}", np.nan)
            frame.at[index, "clef_missing_scores"] = by_bug.loc[bug].get("missing_scores", np.nan)
        if other is not None and status == "complete" and case["methods"]:
            case["methods"][CLEF_METHOD] = copy.deepcopy(other["methods"]["JevBisect"])
        if row.status == "complete" and status != "complete":
            frame.at[index, "status"] = "incomplete"
        case["status"] = frame.at[index, "status"]
        case["note"] = "; ".join(f"{name}: {state}" for name, state in
                                  [("JevBisect", row.jev_status), (CLEF_METHOD, status)] if state != "complete")
        case["aggregate_scorers"] = ["JevBisect", CLEF_METHOD]

    manifest["methods"][CLEF_METHOD] = "clef_tests"
    manifest["scorers"][CLEF_METHOD] = scorer_spec(clef_manifest, "clef")
    manifest["source_benchmarks"][CLEF_METHOD] = source_record(clef_directory)
    run_status.append({"method": CLEF_METHOD, "model": clef_model, "status": "loaded",
                       "requested_bugs": len(clef_frame),
                       "complete_bugs": int(clef_frame.status.eq("complete").sum())})
    return manifest, frame, cases, pd.DataFrame(run_status)
