"""Reproduce the full matched model comparison from saved scores, without network access."""

import argparse
from datetime import datetime
import itertools
import json
import math

import numpy as np
import pandas as pd

from jevbisect.bisection import make_weights, probability
from jevbisect.comparison import simulate_weights
from jevbisect.data import read_json
from jevbisect.ollama_scoring import model_slug
from jevbisect.paper import decision_depths, paired_effects
from jevbisect.questions import QUESTION_ID
from jevbisect.scoring import request_key, requests_for
from jevbisect.visualization import load_cases
from .score_local import BENCH, HERE, MODELS, OUTPUT, requests

LOCAL = dict(zip(MODELS, ("Clef Flash", "Tev1", "Clef 27B"), strict=True))
GRID = tuple(itertools.product((1, 2, 3), (0, .5, 1)))
SQUARED, CUBIC, CONTROL = "Jev squared", "Jev cubic", "Fonte + recency"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def cloud_records(cases, model):
    """Bind each pair to the measured original response, including those shared across bugs."""
    records, keys = {}, {}
    for bug, case in cases.items():
        saved = read_json(BENCH / "bugs" / bug / "jev_scores.json")["commits"]
        check(case["commits"] == [r["sha"] for r in saved], f"{bug} order mismatch")
        keys[bug] = [r["request_hash"] for r in saved]
        for row in saved:
            key = row["request_hash"]
            if key not in records:
                cached = read_json(HERE / "cache" / f"{key}.json")
                response = cached["response"]
                check(cached["status"] == "complete" and cached["request_hash"] == key == request_key(cached["request"])
                      and response["model"] == model, f"Invalid Jev response {key}")
                records[key] = dict(score=response["answers"][QUESTION_ID]["noul"],
                                    tokens=response["usage"]["input_tokens"],
                                    elapsed=cached["elapsed_seconds"], started=cached["created_at"], gpu_mj=None)
            record = records[key]
            check(record["score"] == row["score"] and record["tokens"] == row["usage"]["input_tokens"]
                  and record["elapsed"] == row["elapsed_seconds"],
                  f"{bug} score, latency or token count mismatch")
    return keys, records


def local_records(model, keys):
    folder = OUTPUT / model_slug(model)
    config = read_json(folder / "model.json")
    expected = requests(model)
    check(config["model"] == model and set(expected) == keys and config["unique"] == len(keys),
          f"{model} has different benchmark inputs")
    with (folder / "runs.jsonl").open() as stream:
        for run in map(json.loads, stream):
            check(config["digest"] == run["loaded"]["digest"], "Model digest mismatch")
    records = {}
    with (folder / "scores.jsonl").open() as stream:
        for row in map(json.loads, stream):
            key = row["jev_hash"]
            check(key not in records and row["model"] == model and row["request_hash"] == expected[key][1],
                  f"Duplicate or mismatched {model} response for {key}")
            probability(row["score"])
            records[key] = row
    check(records.keys() == keys, f"{model} has {len(records)} of {len(keys)} required scores")
    return records


def active_seconds(records):
    """Length of the union of measured intervals, excluding gaps and counting overlaps once."""
    elapsed, end = 0.0, 0.0
    intervals = [(datetime.fromisoformat(r["started"]).timestamp(), r["elapsed"])
                 for r in records.values()]
    for start, duration in sorted(intervals):
        stop = start + duration
        elapsed += max(0.0, stop - max(start, end))
        end = max(stop, end)
    return elapsed


def costs(name, records, keys, price, *, include_energy=True):
    """Report observed durations for unique calls and serial sums for independent bug searches."""
    times = np.array([r["elapsed"] for r in records.values()])
    tokens = [r["tokens"] for r in records.values()]
    check(np.isfinite(times).all() and times.min() > 0 and min(tokens) > 0, f"{name} invalid usage")
    per_bug = [dict(bug=bug, model=name, pairs=len(ks),
                    seconds=sum(records[k]["elapsed"] for k in ks),
                    tokens=sum(records[k]["tokens"] for k in ks)) for bug, ks in keys.items()]
    serial = np.array([r["seconds"] for r in per_bug])
    pair_tokens = sum(r["tokens"] for r in per_bug)
    summary = dict(model=name, bugs=len(keys), pairs=sum(map(len, keys.values())),
                   unique=len(records), input_tokens=sum(tokens), max_tokens=max(tokens),
                   mean_ms=1000*times.mean(), p50_ms=1000*np.median(times),
                   p95_ms=1000*np.quantile(times, .95), unique_seconds=times.sum(),
                   active_seconds=active_seconds(records),
                   per_pair_tokens=pair_tokens, per_pair_seconds=serial.sum(),
                   median_bug_seconds=np.median(serial), p95_bug_seconds=np.quantile(serial, .95),
                   unique_api_usd=sum(tokens)*price/1e6, per_pair_api_usd=pair_tokens*price/1e6)
    if include_energy:
        energy = [r["gpu_mj"] for r in records.values()]
        check(all(e is None or e >= 0 for e in energy), f"{name} invalid energy")
        summary.update(gpu_samples=sum(e is not None for e in energy),
                       gpu_kwh=sum(energy)/3.6e9 if None not in energy else None)
    return summary, per_bug


def original_cohort(cases):
    """Intersect the original Jev scores with Flash successes by exact request hash."""
    old = HERE / "benchmark"
    flash = HERE / "benchmark_ollama" / model_slug(MODELS[0])
    failures = {r["request_hash"] for r in read_json(flash / "request_failures.json")}
    progress = read_json(flash / "progress.json")
    check(progress["completed_tasks"] == progress["total_tasks"]
          and progress["errors"] == len(failures), "Incomplete legacy Flash run")
    matched = {}
    for bug, case in cases.items():
        path = old / "bugs" / bug / "jev_scores.json"
        if not path.is_file():
            continue
        data = read_json(BENCH / "bugs" / bug / "input.json")
        if any(k in failures for _, _, k in requests_for(data, MODELS[0], max_request_bytes=None)):
            continue
        rows = read_json(path)["commits"]
        check([r["sha"] for r in rows] == case["commits"], f"Legacy order mismatch for {bug}")
        weights = make_weights([r["score"] for r in rows])
        matched[bug] = simulate_weights(case["commits"], weights, case["bic"])["test_count"]
    check(len(matched) == 70 and sum(matched.values()) == 118, "Paper cohort mismatch")
    return matched


def power_weights(scores, power, decay):
    raw = [s**power / r**decay for r, s in enumerate(scores, 1)]
    total = math.fsum(raw)
    return [v / total for v in raw]


def select_out_of_project(grid):
    """Select solely on total checks in other projects, breaking ties in grid order."""
    rows = []
    for project in grid.project.unique():
        training = grid[grid.project != project]
        counts = training.groupby(["power", "decay"]).checks.sum()
        power, decay = min(GRID, key=lambda pair: counts.at[pair])
        test = grid[(grid.project == project) & (grid.power == power) & (grid.decay == decay)]
        rows.extend(test.to_dict("records"))
    return pd.DataFrame(rows)


def replay(case, name, weights):
    """Compute the actual path and independently check it against the full decision tree."""
    commits, bic, target = case["commits"], case["bic"], case["bic_index"]
    result = simulate_weights(commits, weights, bic)
    depths = decision_depths(weights)
    check(result["found_commit"] == bic and result["test_count"] == depths[target],
          f"{case['bug']} {name} tree or target mismatch")
    values = np.array(weights)
    n, mass = len(weights), weights[target]
    rank = int((values >= mass).sum())
    correct = int((values < mass).sum())
    tied = int((values == mass).sum()) - 1
    return dict(method=name, checks=result["test_count"], worst=max(depths), rank=rank,
                pivots=" ".join(str(t["index"]) for t in result["trace"]),
                mass=mass, above=mass > 1/n, top1=rank == 1, top5=rank <= 5, rr=1/rank,
                auc=(correct + .5*tied)/(n-1) if n > 1 else None,
                brier=float(values @ values) - 2*mass + 1, confidence=max(weights),
                prediction_correct=int(np.argmax(values)) == target)


def per_method(cases, projects, keys, records, original):
    observations, grid, sensitivity = [], [], []
    for bug, case in cases.items():
        n = len(case["commits"])
        spec = dict(bug=bug, project=projects[bug], candidates=n, target=case["bic_index"],
                    paper=bug in original, legacy_jev=original.get(bug))
        scores = {name: [replies[k]["score"] for k in keys[bug]] for name, replies in records.items()}
        votes = case["methods"]["Fonte"]["scores"]
        methods = {"Standard": [1/n]*n, "Fonte": power_weights(votes, 1, 0),
                   CONTROL: power_weights(votes, 1, .5)}
        methods.update({name: make_weights(raw) for name, raw in scores.items()})
        for name, raw in scores.items():
            methods[f"{name} squared"] = make_weights(raw, weighting="squared-recency")
            methods[f"{name} cubic"] = make_weights(raw, weighting="cubic-recency")
        for name, weights in methods.items():
            obs = replay(case, name, weights)
            if name in ("Standard", "Fonte", "Jev"):
                saved = case["methods"]["JevBisect" if name == "Jev" else name]
                check(obs["checks"] == saved["tests"], f"{bug} {name} count mismatch")
            observations.append({**spec, **obs})
        for power, decay in GRID:
            w = power_weights(scores["Jev"], power, decay)
            result = simulate_weights(case["commits"], w, case["bic"])
            grid.append(dict(**spec, power=power, decay=decay, checks=result["test_count"]))
        for name, w in methods.items():
            if name == "Standard":
                continue
            for eta in (0, .05, .1, .2, .5, 1):
                mixed = make_weights(w, eta)
                depths = decision_depths(mixed)
                sensitivity.append(dict(bug=bug, method=name, eta=eta, checks=depths[case["bic_index"]],
                                        worst=max(depths)))
    return pd.DataFrame(observations), pd.DataFrame(grid), pd.DataFrame(sensitivity)


def calibration(obs):
    """Top-choice reliability of normalized weights, using the first maximum for tied predictions."""
    bins = np.minimum(9, np.floor(10 * obs.confidence)).astype(int)
    table = obs.groupby(["method", bins.rename("bin")]).agg(
        bugs=("bug", "size"), confidence=("confidence", "mean"),
        accuracy=("prediction_correct", "mean")).reset_index()
    table["error"] = (table.confidence - table.accuracy).abs()
    return table


def summarize(obs):
    rows = []
    for label, part in [("All", obs), ("Paper 70", obs[obs.paper]),
                        ("Added 60", obs[~obs.paper]), ("Under 100", obs[obs.candidates < 100]),
                        ("100+", obs[obs.candidates >= 100])]:
        for name, group in part.groupby("method", sort=False):
            rel = calibration(group)
            rows.append(dict(cohort=label, method=name, bugs=len(group),
                             checks=group.checks.sum(), mean=group.checks.mean(),
                             p95=group.checks.quantile(.95), observed_max=group.checks.max(),
                             worst=group.worst.max(), mean_mass=group.mass.mean(),
                             median_mass=group.mass.median(), p05_mass=group.mass.quantile(.05),
                             p95_mass=group.mass.quantile(.95), above_uniform=group.above.mean(),
                             top1=group.top1.mean(), top5=group.top5.mean(), mrr=group.rr.mean(),
                             macro_auc=group.auc.mean(), brier=group.brier.mean(),
                             top_ece=np.average(rel.error, weights=rel.bugs)))
    return pd.DataFrame(rows)


def analyze(models):
    manifest, frame, cases = load_cases(BENCH)
    check(len(cases) == len(manifest["entries"]) == 130 and frame.status.eq("complete").all()
          and manifest["uniform_mix"] == 0 and frame.candidate_count.sum() == 13612,
          "Expected the complete 130-bug benchmark")
    keys, cloud = cloud_records(cases, manifest["model"])
    records = {"Jev": cloud}
    for model in models:
        records[LOCAL[model]] = local_records(model, set(cloud))
    cost, pairs = [], []
    for name, replies in records.items():
        rate = manifest["price_per_million_input_tokens_usd"] if name == "Jev" else 0
        total, details = costs(name, replies, keys, rate)
        cost.append(total)
        pairs.extend(details)
    original = original_cohort(cases)
    obs, grid, sensitivity = per_method(cases, frame.set_index("bug").project, keys, records, original)
    cv = select_out_of_project(grid)
    wide = obs.pivot(index=["bug", "project"], columns="method", values="checks").reset_index()
    wide["Jev held out"] = wide.bug.map(cv.set_index("bug").checks)
    for (a, b), name in [((1, 0), "Jev"), ((2, .5), SQUARED), ((3, 1), CUBIC)]:
        counts = grid[(grid.power == a) & (grid.decay == b)].set_index("bug").checks
        check(wide[name].eq(wide.bug.map(counts)).all(), f"Policy mismatch for {name}")
    methods = {m: m for m in wide.columns if m not in ("bug", "project")}
    check(wide[CONTROL].sum() == 423 and wide[CONTROL].sum() > wide[CUBIC].sum(),
          "Expected the specified 423-check control and a lower Jev total")
    check(wide.loc[wide.bug.isin(original), ["Standard", "Fonte"]].sum().tolist() == [172, 143],
          "Legacy baselines do not match the paper")
    # Reuse the same resamples for all contrasts, independent of local model availability.
    variants = [m for m in methods if m not in ("Standard", "Fonte", CONTROL)]
    comparisons = [(baseline, method) for method in variants
                   for baseline in ("Standard", "Fonte", CONTROL, "Jev") if method != baseline]
    effects = pd.concat([paired_effects(wide, methods=methods, comparisons=[pair])
                         for pair in comparisons], ignore_index=True)
    sensitivity_totals = sensitivity.groupby(["method", "eta"]).agg(
        checks=("checks", "sum"), observed_max=("checks", "max"), worst=("worst", "max")).reset_index()
    summary = summarize(obs)
    totals = grid.groupby(["power", "decay"]).checks.sum().reset_index()
    by_project = wide.groupby("project").agg({**{m: "sum" for m in methods}, "bug": "size"})
    by_project = by_project.rename(columns={"bug": "bugs"}).reset_index()
    returned = {"methods": summary, "usage": pd.DataFrame(cost), "project": by_project,
                "effects": effects, "power_grid": totals, "held_out": cv,
                "checks": wide, "per_bug": obs, "latency": pd.DataFrame(pairs),
                "reliability": calibration(obs), "smoothing": sensitivity_totals}
    return returned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jev-only", action="store_true",
                        help="Run the complete Jev and baseline comparison without local model data")
    args = parser.parse_args()
    tables = analyze([] if args.jev_only else MODELS)
    folder = OUTPUT / ("jev_only" if args.jev_only else "tables")
    folder.mkdir(exist_ok=True, parents=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    summary = tables["methods"]
    print(summary[summary.cohort == "All"].round(4).to_string(index=False))
    print(tables["usage"].round(5).to_string(index=False))
    print("Jev held out", tables["held_out"].checks.sum())


if __name__ == "__main__":
    main()
