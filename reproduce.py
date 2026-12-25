"""Offline replay for the extended JevBisect experiments. Run from the extracted package."""

import argparse
from contextlib import redirect_stdout
import csv
from functools import cache
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"


def verify_files():
    entries = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in entries:
        expected, name = line.split("  ", 1)
        with (ROOT / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise SystemExit(f"Checksum mismatch in {name}")
    print(f"Verified {len(entries):,} files for {(ROOT / 'REVISION').read_text().strip()}", flush=True)


def read(path):
    return json.loads(path.read_bytes())


def compare(actual, expected, name):
    """Compare structured data with tolerance only for floating point roundoff."""
    if isinstance(expected, dict) and isinstance(actual, dict) and expected.keys() == actual.keys():
        for key in expected:
            compare(actual[key], expected[key], f"{name}/{key}")
    elif isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f"{name}/{i}")
    elif isinstance(expected, float) and isinstance(actual, (int, float)):
        if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
            raise SystemExit(f"{name} differs. Got {actual}, expected {expected}")
    elif actual != expected:
        raise SystemExit(f"Result differs at {name}")


def check_file(actual, expected):
    if actual.suffix == ".json":
        compare(read(actual), read(expected), actual.name)
    elif actual.suffix == ".jsonl":
        with actual.open() as a, expected.open() as b:
            for i, (x, y) in enumerate(zip(a, b, strict=True), 1):
                compare(json.loads(x), json.loads(y), f"{actual.name} line {i}")
    elif actual.suffix == ".csv":
        # The original summary iterates over a set of subgroup names.
        with actual.open(newline="") as a, expected.open(newline="") as b:
            left, right = list(csv.reader(a)), list(csv.reader(b))
        if actual.name == "summary.csv":
            left, right = sorted(left), sorted(right)
        for i, (x, y) in enumerate(zip(left, right, strict=True), 1):
            for p, q in zip(x, y, strict=True):
                if p != q:
                    compare(float(p), float(q), f"{actual.name} row {i}")
    elif actual.suffix in (".pdf", ".png"):
        signature = b"%PDF-" if actual.suffix == ".pdf" else b"\x89PNG\r\n\x1a\n"
        if not actual.read_bytes().startswith(signature) or actual.stat().st_size < 1024:
            raise SystemExit(f"Invalid figure {actual}")
    elif actual.read_bytes() != expected.read_bytes():
        raise SystemExit(f"Result differs in {actual}")


def replay_reviews(datasets, out):
    """Rebuild per-bug controls, paired effects and subsets from candidate scores."""
    from reports.jevbisect import review_analyses as review

    out.mkdir()
    summary = read(review.OUT / "summary.json")
    sources = read(review.OUT / "issue_sources.json")["scores"]
    models = (*review.JEV, *review.CLEF)
    for key, rules, groups in [
        ("d4j", review.RULES, ("original130", "new76")),
        ("kernel", review.KERNEL_RULES, ("pilot100", "heldout200", "new215")),
    ]:
        bugs = datasets["kbench" if key == "kernel" else key][1]
        if key == "d4j":
            for bug in bugs:
                bug["scores"].update(sources[bug["bug"]])
        rows = review.table(bugs, rules)
        filename = f"{key}_per_bug.jsonl"
        (out / filename).write_text("".join(json.dumps(row) + "\n" for row in rows))
        check_file(out / filename, review.OUT / filename)
        exact = [r for r in rows if r["monotone"]]
        ranked = [r for r in rows if r["in_set"]]
        block = summary[key]
        for name in rules:
            stats = block["rules"][name]
            stats["total"] = review.total(exact, name)
            stats["mean"] = stats["total"] / len(exact)
            stats["mrr"] = review.mrr(ranked, name)
        block["paired"] = review.pair_all(exact, models, ("standard", "fonte", "control", "jev"))
        block["controls"] = {f"{a} vs {b}": review.paired(exact, a, b) for a, b in review.CONTROLS}
        block["subsets"] = review.subsets(rows, groups, block["subsets"][groups[0]]["rules"],
                                          ("standard", "fonte", "control"))
        if key == "kernel":
            block["end_to_end"] = review.end_to_end(rows, rules)
        else:
            block["clues"] = review.clue_results(rows)
        block["reliability"] = {
            name: review.reliability([b for b in bugs if b["k"] is not None], name)
            for name in ("jev", "clef")}
        print(f"Checked {len(rules)} rules on {len(rows)} {key} cases", flush=True)
    # Keep the measurements and analyses that depend on external repositories.
    compare(summary, read(review.OUT / "summary.json"), "review summary")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    shutil.copyfile(review.OUT / "skips.json", out / "skips.json")


def replay_heldout(out):
    """Verify all registered top-five searches and render the self-contained kBench assets."""
    from jevbisect.bisection import search, make_weights
    from jevbisect.kbench_pilot import summarize
    from reports.kbench import paper_assets as assets

    rows = assets.load_heldout()
    for row in rows:
        labels, shas = row["labels"], row["shas"]
        outcomes = dict(zip(shas, labels["bad"], strict=True))
        for name, values in row["raw"].items():
            if labels["bic_index"] is None:
                compare(row[f"found_{name}"], False, row["bug"])
                continue
            peak = max(values)
            weights = make_weights([v / peak for v in values])
            result = search(shas, weights, outcomes.__getitem__)
            compare(result["test_count"], row[f"tests_{name}"], row["bug"])
            compare(result["found_commit"] == labels["bic"], row[f"found_{name}"], row["bug"])
    compare(summarize(rows), read(assets.HELDOUT / "summary.json"), "held-out")
    assets.style()
    writer = assets.Writer(out)
    recall = assets.table_recall(writer)
    assets.table_mass(rows, writer)
    assets.table_tests(rows, writer)
    pairs = assets.table_paired(rows, writer)
    _, bins = assets.table_quality(rows, writer)
    # The original table_cost reads latency by hash. Recover that field from per-bug records.
    with tempfile.TemporaryDirectory() as temp:
        assets.CACHE = Path(temp)
        for folder in (assets.PILOT, assets.HELDOUT):
            for path in (folder / "bugs").glob("*/jev_scores.json"):
                for c in read(path)["commits"]:
                    target = assets.CACHE / (c["request_hash"] + ".json")
                    target.write_text(json.dumps({"elapsed_seconds": c["elapsed_seconds"]}))
        assets.table_cost(writer)
    assets.fig_tests_hist(rows, writer)
    assets.fig_paired(pairs, writer)
    assets.fig_example(rows, writer)
    assets.fig_recall(recall, writer)
    assets.fig_ranks(rows, writer)
    assets.fig_quality(rows, bins, writer)
    for path in out.rglob("*"):
        if path.is_file():
            check_file(path, assets.KB / "paper" / path.relative_to(out))
    print("Checked the 200 held-out cases and registered comparisons", flush=True)


def robustness(out):
    """Recompute repeat-score and skipped-commit analyses without sending requests."""
    from reports.jevbisect import rescore, skip_simulation

    print("Replaying saved repeat scores and simulating skipped commits", flush=True)
    with (out / "robustness.log").open("w") as log, redirect_stdout(log):
        with tempfile.TemporaryDirectory() as temp:
            source = rescore.OUT
            rescore.OUT = Path(temp)
            for name in ("no_bonus", "repeat0", "repeat1", "repeat2"):
                (rescore.OUT / name).symlink_to(source / name, target_is_directory=True)
            sample, tasks, changed = rescore.plan()
            if any(not path.is_file() for _, (path, _) in tasks.values()):
                raise SystemExit("Missing repeat answers")
            rescore.summarize(sample, changed)
            check_file(rescore.OUT / "summary.json", source / "summary.json")
            shutil.copyfile(rescore.OUT / "summary.json", out / "rescore.json")
        skip_simulation.OUT = out / "skips.json"
        skip_simulation.main()
        check_file(skip_simulation.OUT, REPORTS / "review_analyses/skips.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="verify package checksums and exit")
    parser.add_argument("--full", action="store_true", help="also replay repeat scores and skip simulations")
    parser.add_argument("--output", type=Path, default=REPORTS / "reproduced",
                        help="new output directory (default reports/reproduced)")
    args = parser.parse_args()
    verify_files()
    if args.check_only:
        return
    if not __debug__:
        raise SystemExit("Run Python without -O so the experiment assertions are active.")
    from reports.jevbisect import final_scores
    from reports.paper import make_results, review_tables

    out = args.output.resolve()
    if out.exists():
        raise SystemExit(f"{out} already exists. Choose a fresh directory with --output.")
    out.mkdir(parents=True)
    print("Rebuilding request hashes, BM25 weights and searches on both datasets...", flush=True)
    # The two original entry points share the same expensive input validation and simulation.
    final_scores.load_all = make_results.load_all = cache(final_scores.load_all)
    datasets = final_scores.load_all()
    for name, (size, covered, exact) in {"d4j": (206, 206, 206), "kbench": (515, 356, 259)}.items():
        _, bugs, status, rows = datasets[name]
        compare((len(rows), sum(r["in_set"] for r in rows), sum(r["monotone"] for r in rows), status),
                (size, covered, exact, "real"), name)
        print(f"{name} has {len(bugs)} bugs, {covered} in-set and {exact} exact counts", flush=True)

    with (out / "scores.log").open("w") as log, redirect_stdout(log):
        final_scores.main(["--output", str(out / "final_scores")])
        make_results.main(["--output", str(out / "paper/out")])
    for file in (REPORTS / "final_scores").rglob("*"):
        if file.is_file():
            check_file(out / file.relative_to(REPORTS), file)
    print("Verified all score summaries, per-bug results and final tables", flush=True)

    review_tables.SOURCE = out / "review_analyses"
    review_tables.OUT = out / "paper/out"
    replay_reviews(datasets, review_tables.SOURCE)
    if args.full:
        robustness(review_tables.SOURCE)
    review_tables.main()
    for file in (REPORTS / "paper/out").rglob("*"):
        if file.is_file():
            check_file(out / file.relative_to(REPORTS), file)
    replay_heldout(out / "kbench/paper")
    print(f"PASS. Reproduced results in {out}", flush=True)


if __name__ == "__main__":
    main()
