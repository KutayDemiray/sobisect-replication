"""Paid Jev pilot on Live-kBench crashes. Offline unless --run-jev is given.

Selection is label-light and fixed by a seed:

1. Fixed bugs with exactly one ``Fixes:`` tag whose crash commit is in the clone.
2. Label validity checks (declared): the BIC resolves and is an ancestor of the
   crash commit, and no fix commit is already contained in the crash commit.
3. Cost cap, no labels: the top-k stack-function candidate set has between
   ``--min-candidates`` and ``--max-candidates`` commits.
4. A seeded random sample of ``--sample`` bugs.

Every candidate of every sampled bug is scored, including bugs whose BIC is
outside the candidate set: those count as end-to-end failures. Bisection uses an
ancestry oracle (a commit is bad when it contains the BIC). Methods compared on
the same candidates: standard (uniform), recency (1/position), Fonte stack votes,
Fonte uniform votes and Jev.

    python -m jevbisect.kbench_pilot --output-dir reports/kbench/pilot      # offline: prepare + estimate
    python -m jevbisect.kbench_pilot --output-dir reports/kbench/pilot --run-jev --max-cost-usd 2
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import statistics
import sys

from . import kbench, kbench_prepare, kernel_history as kh
from .benchmark import (BYTES_PER_TOKEN_ESTIMATE, BYTES_PER_TOKEN_HIGH, PRICE_PER_MILLION,
                        RESERVED_TOKENS_PER_CALL, OfflineClient, cache_complete, run_budgeted_tasks)
from .bisection import WEIGHTINGS, make_weights, search
from .data import read_json, write_json
from .questions import DEFAULT_MODEL, add_context_arguments, context_policy
from .scoring import requests_for, score_dataset

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("standard", "recency", "fonte_stack", "fonte_uniform", "jev",
           "jev_cubic_recency", "jev_x_stack")
# Pre-registered paired comparisons on monotone bugs: (method, reference).
PRIMARY = (("jev_cubic_recency", "fonte_stack"), ("jev_x_stack", "fonte_stack"))
SECONDARY = (("jev_cubic_recency", "standard"), ("jev_x_stack", "standard"),
             ("jev", "standard"), ("jev", "fonte_stack"), ("jev_cubic_recency", "recency"),
             ("jev_x_stack", "recency"))
SELECTION_KEYS = ("seed", "sample", "top", "min_candidates", "max_candidates", "question_version",
                  "model", "max_request_bytes", "exclude_dirs")
BOOTSTRAP_SEED, BOOTSTRAP_SAMPLES = 0, 10000


def candidate_count(history):
    return len(set().union(*[set(r.get("history") or []) for r in history["records"]]))


def excluded_ids(exclude_dirs):
    """Bug IDs sampled by earlier runs (their selection.json), so samples never overlap."""
    ids = set()
    for directory in exclude_dirs:
        path = ROOT / directory / "selection.json"
        if not path.exists():
            raise SystemExit(f"--exclude-dir {directory}: {path} not found")
        ids.update(read_json(path)["bugs"])
    return ids


def select_bugs(args):
    """Return (chosen bugs, counts at each filter). Labels are used only in step 2."""
    bugs = kbench.select(kbench.load(args.bugs_file))
    counts = {"single_fixes_tag": len(bugs)}
    excluded = excluded_ids(args.exclude_dirs)
    bugs = [bug for bug in bugs if bug["bug_id"] not in excluded]
    counts["after_excluding_earlier_samples"] = len(bugs)
    repo = args.repo
    pool = []
    for bug in bugs:
        anchor = kh.resolve(repo, bug["inputs"]["crash_commit"] or "")
        if anchor:
            pool.append((bug, anchor))
    counts["crash_commit_in_clone"] = len(pool)
    valid = []
    for bug, anchor in pool:
        bic, _ = kh.resolve_fixes_tag(repo, bug["labels"]["fixes"][0])
        if bic and kh.is_ancestor(repo, bic, anchor) and not kh.fix_in_anchor(repo, bug, anchor):
            valid.append(bug)
    counts["label_valid"] = len(valid)
    sized = []
    for number, bug in enumerate(valid, 1):
        history = kh.bug_history(bug, repo, args.top, args.history_cache)
        size = candidate_count(history)
        if args.min_candidates <= size <= args.max_candidates:
            sized.append((bug, size))
        if number % 50 == 0:
            print(f"Sized {number}/{len(valid)} bugs", file=sys.stderr, flush=True)
    counts["within_candidate_cap"] = len(sized)
    sized.sort(key=lambda item: item[0]["bug_id"])  # Deterministic before shuffling.
    random.Random(args.seed).shuffle(sized)
    chosen = sized[:args.sample]
    counts["sampled"] = len(chosen)
    counts["sampled_candidates"] = sum(size for _, size in chosen)
    return [bug for bug, _ in chosen], counts


def prepare(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selection_path = args.output_dir / "selection.json"
    settings = {key: getattr(args, key) for key in SELECTION_KEYS}
    if selection_path.exists():
        saved = read_json(selection_path)
        saved["settings"] = {"exclude_dirs": [], **saved["settings"]}  # Older runs had none.
        if saved["settings"] != settings:
            raise SystemExit(f"{selection_path} was made with {saved['settings']}; "
                             "use the same settings or a new --output-dir")
        by_id = {bug["bug_id"]: bug for bug in kbench.load(args.bugs_file)}
        chosen, counts = [by_id[i] for i in saved["bugs"]], saved["counts"]
    else:
        chosen, counts = select_bugs(args)
        write_json(selection_path, {"created_at": datetime.now(timezone.utc).isoformat(),
                                    "settings": settings, "counts": counts,
                                    "bugs": [bug["bug_id"] for bug in chosen]})
    entries = []
    for number, bug in enumerate(chosen, 1):
        entry = {"bug": bug["bug_id"], "title": bug["inputs"]["title"], "status": "preparing"}
        try:
            dataset = kbench_prepare.prepare(bug, args.repo, args.history_cache, args.top)
            input_path = args.output_dir / "bugs" / bug["bug_id"] / "input.json"
            write_json(input_path, dataset)
            labels = kbench_prepare.labels(bug, dataset, args.repo)
            write_json(kbench_prepare.labels_path(input_path), labels)
            count = cached = truncated = total = uncached = largest = 0
            for _, request, key in requests_for(dataset, args.model,
                                                max_request_bytes=args.max_request_bytes,
                                                question_version=args.question_version):
                size = len(json.dumps(request, ensure_ascii=False).encode("utf-8"))
                hit = cache_complete(args.cache_dir, request, key)
                count, cached = count + 1, cached + hit
                total, largest = total + size, max(largest, size)
                uncached += 0 if hit else size
                truncated += request["state"]["candidate"].get("diff_truncated", False)
            entry.update(status="prepared", input_path=str(input_path), candidates=count,
                         cached=cached, uncached=count - cached, request_bytes=total,
                         uncached_bytes=uncached, largest_request_bytes=largest,
                         truncated_diffs=truncated, issue_bytes=len(
                             dataset["issue"]["description"].encode("utf-8")))
        except Exception as exc:  # Recorded; --run-jev refuses to start if any bug failed.
            entry.update(status="preparation_error", error=f"{type(exc).__name__}: {exc}")
        entries.append(entry)
        if number % 10 == 0 or number == len(chosen):
            print(f"Prepared {number}/{len(chosen)} bugs", file=sys.stderr, flush=True)
    prepared = [e for e in entries if e["status"] == "prepared"]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(), **settings,
        "context_policy": context_policy(args.max_request_bytes),
        "issue_policy": kbench_prepare.ISSUE_POLICY,
        "candidate_policy": f"{kbench_prepare.stacktrace.POLICY}+{kh.POLICY}",
        "oracle": "ancestry (bad = contains the BIC)", "cache_dir": str(args.cache_dir),
        "selection_counts": counts, "entries": entries,
        "prepared_bugs": len(prepared), "total_bugs": len(entries),
        "candidate_requests": sum(e["candidates"] for e in prepared),
        "uncached_requests": sum(e["uncached"] for e in prepared),
        "uncached_request_bytes": sum(e["uncached_bytes"] for e in prepared),
        "largest_request_bytes": max((e["largest_request_bytes"] for e in prepared), default=0),
        "truncated_diffs": sum(e["truncated_diffs"] for e in prepared),
        "price_per_million_input_tokens_usd": PRICE_PER_MILLION,
    }
    write_json(args.output_dir / "manifest.json", manifest)
    return manifest


def estimate(manifest):
    cost = lambda tokens: tokens * PRICE_PER_MILLION / 1e6
    sent = manifest["uncached_request_bytes"]
    return {"typical_usd": round(cost(sent / BYTES_PER_TOKEN_ESTIMATE), 4),
            "high_usd": round(cost(sent / BYTES_PER_TOKEN_HIGH), 4),
            "hard_bound_usd": round(cost(manifest["uncached_requests"] * RESERVED_TOKENS_PER_CALL), 4)}


def run(args, manifest):
    tasks = {}
    for entry in manifest["entries"]:
        dataset = read_json(entry["input_path"])
        for commit, request, key in requests_for(dataset, args.model,
                                                 max_request_bytes=args.max_request_bytes,
                                                 question_version=args.question_version):
            if not cache_complete(args.cache_dir, request, key):
                tasks.setdefault(key, (entry["bug"], {**dataset, "commits": [commit]}))

    def submit(key, dataset, client):
        score_dataset(dataset, args.cache_dir, args.model, client=client,
                      max_request_bytes=args.max_request_bytes,
                      question_version=args.question_version)

    args.max_diff_chars = None
    run_budgeted_tasks(args, tasks, submit)


def method_scores(dataset, jev):
    """Unnormalized weight per candidate for every method (newest first).

    The two combined rules were fixed before the held-out run (see
    reports/kbench_heldout_preregistration.md):
    - jev_cubic_recency: JevBisect's existing ``cubic-recency`` rule, J^3 / position.
    - jev_x_stack: Jev score times the Fonte stack vote.
    """
    shas = [c["sha"] for c in dataset["commits"]]
    source = dataset["source"]
    stack = [source["stack_votes"][s] for s in shas]
    peak = max(jev) or 1.0
    return {"standard": [1.0] * len(shas),
            "recency": [1 / (i + 1) for i in range(len(shas))],
            "fonte_stack": stack,
            "fonte_uniform": [source["stack_votes_uniform"][s] for s in shas],
            "jev": list(jev),
            # Same formula as make_weights(..., weighting="cubic-recency"), kept as
            # scores so ranks use it too; direct normalization of these is identical.
            "jev_cubic_recency": [(j / peak) ** WEIGHTINGS["cubic-recency"][0]
                                  / (i + 1) ** WEIGHTINGS["cubic-recency"][1]
                                  for i, j in enumerate(jev)],
            "jev_x_stack": [j * s for j, s in zip(jev, stack)]}


def _rank(scores, index):
    return sum(value >= scores[index] for value in scores)  # Worst rank on ties.


def evaluate_bug(entry, args):
    dataset = read_json(entry["input_path"])
    labels = read_json(kbench_prepare.labels_path(entry["input_path"]))
    shas = [c["sha"] for c in dataset["commits"]]
    row = {"bug": entry["bug"], "title": entry["title"], "candidates": len(shas),
           "bic_in_candidates": labels["bic_in_candidates"], "monotone": labels["monotone"],
           "bic_index": labels["bic_index"]}
    # Check the cache first: score_dataset would record a failed entry for each miss.
    missing = sum(not cache_complete(args.cache_dir, request, key)
                  for _, request, key in requests_for(dataset, args.model,
                                                      max_request_bytes=args.max_request_bytes,
                                                      question_version=args.question_version))
    if missing:
        row.update(status="incomplete", missing_scores=missing)
        return row
    artifact = score_dataset(dataset, args.cache_dir, args.model, client=OfflineClient(),
                             max_request_bytes=args.max_request_bytes,
                             question_version=args.question_version)
    write_json(Path(entry["input_path"]).with_name("jev_scores.json"), artifact)
    raw = method_scores(dataset, [c["score"] for c in artifact["commits"]])
    row["jev_tokens"] = sum(c["usage"].get("input_tokens") or 0 for c in artifact["commits"])
    row["jev_zero_scores"] = sum(v == 0 for v in raw["jev"])
    index = labels["bic_index"]
    bad = dict(zip(shas, labels["bad"]))
    for name in METHODS:
        top = max(raw[name])
        if top <= 0:
            row[f"error_{name}"] = "all scores zero"
            continue
        weights = make_weights([v / top for v in raw[name]])
        if index is None:
            row[f"found_{name}"] = False  # The BIC is not a candidate: end-to-end failure.
            continue
        result = search(shas, weights, lambda sha: bad[sha])
        row[f"tests_{name}"] = result["test_count"]
        row[f"found_{name}"] = result["found_commit"] == labels["bic"]
        if name != "standard":
            row[f"rank_{name}"] = _rank(raw[name], index)
    row["status"] = "complete"
    return row


def sign_test(wins, losses):
    """Two-sided exact sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(rows, method, reference):
    """Tests saved by ``method`` over ``reference``: mean, 95% bootstrap CI, W/T/L, sign test."""
    diffs = [r[f"tests_{reference}"] - r[f"tests_{method}"] for r in rows
             if f"tests_{method}" in r and f"tests_{reference}" in r]
    if not diffs:
        return {"n": 0}
    rng = random.Random(BOOTSTRAP_SEED)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs)))
                   for _ in range(BOOTSTRAP_SAMPLES))
    wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    return {"n": len(diffs), "mean_saved": round(statistics.fmean(diffs), 3),
            "ci95": [round(means[int(0.025 * BOOTSTRAP_SAMPLES)], 3),
                     round(means[int(0.975 * BOOTSTRAP_SAMPLES) - 1], 3)],
            "wins": wins, "ties": len(diffs) - wins - losses, "losses": losses,
            "sign_test_p": float(f"{sign_test(wins, losses):.3g}")}


def summarize(rows):
    done = [r for r in rows if r["status"] == "complete"]
    in_set = [r for r in done if r["bic_in_candidates"]]
    mono = [r for r in in_set if r["monotone"]]
    out = {"bugs": len(rows), "complete": len(done), "bic_in_candidates": len(in_set),
           "monotone": len(mono), "methods": {}}
    for name in METHODS:
        stats = {"end_to_end_found": f"{sum(r.get(f'found_{name}', False) for r in done)}/{len(done)}"}
        scored = [r for r in mono if f"tests_{name}" in r]
        if scored:
            stats["mean_tests_monotone"] = round(statistics.mean(r[f"tests_{name}"] for r in scored), 3)
        ranked = [r[f"rank_{name}"] for r in in_set if f"rank_{name}" in r]
        if ranked:
            stats["median_bic_rank"] = statistics.median(ranked)
            stats["bic_rank_1"] = sum(x == 1 for x in ranked)
            stats["bic_rank_le5"] = sum(x <= 5 for x in ranked)
        for other in ("standard", "fonte_stack"):
            if name == other:
                continue
            diffs = [r[f"tests_{other}"] - r[f"tests_{name}"] for r in mono
                     if f"tests_{name}" in r and f"tests_{other}" in r]
            if diffs:
                stats[f"vs_{other}_monotone"] = {
                    "n": len(diffs), "mean_saved": round(statistics.mean(diffs), 3),
                    "wins": sum(d > 0 for d in diffs), "ties": sum(d == 0 for d in diffs),
                    "losses": sum(d < 0 for d in diffs)}
        out["methods"][name] = stats
    out["paired_monotone"] = {f"{a} vs {b}": paired(mono, a, b) for a, b in PRIMARY + SECONDARY}
    out["primary"] = [f"{a} vs {b}" for a, b in PRIMARY]
    tokens = [r["jev_tokens"] for r in done]
    out["jev_input_tokens"] = sum(tokens)
    out["jev_input_cost_usd"] = round(sum(tokens) * PRICE_PER_MILLION / 1e6, 4)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bugs-file", type=Path, default=kbench.DEFAULT_DIR / "bugs.jsonl")
    parser.add_argument("--repo", type=Path, default=kbench_prepare.DEFAULT_REPO)
    parser.add_argument("--history-cache", type=Path, default=kbench_prepare.DEFAULT_CACHE)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "reports/jevbisect/cache")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    add_context_arguments(parser)
    parser.add_argument("--sample", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261220)
    parser.add_argument("--top", type=int, default=5, help="Stack functions per bug")
    parser.add_argument("--min-candidates", type=int, default=2)
    parser.add_argument("--max-candidates", type=int, default=150)
    parser.add_argument("--exclude-dir", dest="exclude_dirs", action="append", default=[],
                        help="Earlier run directory (repo-relative) whose sampled bugs are "
                             "excluded; repeatable")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-jev", action="store_true", help="Send uncached requests (paid)")
    parser.add_argument("--max-cost-usd", type=float, help="Cumulative budget in this output dir")
    args = parser.parse_args(argv)
    if args.max_request_bytes is None:
        parser.error("The pilot requires a request byte budget")
    if args.run_jev and (args.max_cost_usd is None or not math.isfinite(args.max_cost_usd)
                         or args.max_cost_usd <= 0):
        parser.error("--run-jev requires a positive --max-cost-usd")
    args.repo = args.repo.resolve()
    args.exclude_dirs = sorted({Path(d).resolve().relative_to(ROOT).as_posix()
                                for d in args.exclude_dirs})
    manifest = prepare(args)
    print(json.dumps({"selection": manifest["selection_counts"],
                      "prepared": f"{manifest['prepared_bugs']}/{manifest['total_bugs']}",
                      "requests": manifest["candidate_requests"],
                      "uncached": manifest["uncached_requests"],
                      "uncached_bytes": manifest["uncached_request_bytes"],
                      "largest_request_bytes": manifest["largest_request_bytes"],
                      "excerpted_diffs": manifest["truncated_diffs"],
                      "estimate": estimate(manifest)}, indent=2))
    for entry in manifest["entries"]:
        if entry["status"] != "prepared":
            print(f"  {entry['bug']}: {entry['error']}", file=sys.stderr)
    if args.run_jev:
        if manifest["prepared_bugs"] != manifest["total_bugs"]:
            parser.error("Some bugs failed preparation; see manifest.json before paying")
        run(args, manifest)
    rows = [evaluate_bug(e, args) if e["status"] == "prepared" else dict(e)
            for e in manifest["entries"]]
    (args.output_dir / "per_bug.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = summarize(rows)
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
