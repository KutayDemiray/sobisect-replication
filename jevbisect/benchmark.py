"""Dataset-wide Fonte/Jev comparison. Offline unless --run-jev is supplied."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time

import pandas as pd

from .bisection import make_weights, probability
from .comparison import simulate_weights, trace_from_pivots
from .data import prepare_fonte, read_json, read_prepared, write_json
from .git_diff import add_diff_arguments, diff_policy
from .questions import (DEFAULT_MODEL, QUESTION_VERSION, add_context_arguments, context_policy,
                        saved_request_limit)
from .scoring import requests_for, score_dataset

ROOT = Path(__file__).resolve().parents[1]
PRICE_PER_MILLION = 0.042  # Official Jev 1.14 input price, checked 2026-10-29.
RESERVED_TOKENS_PER_CALL = 65536  # Default per-request limit; no long-context header.


def load_fonte(root):
    sys.path.insert(0, str(Path(root) / "lib/SBFL"))
    spec = importlib.util.spec_from_file_location("benchmark_fonte_utils", Path(root) / "lib/experiment_utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cache_complete(cache_dir, request, key):
    path = Path(cache_dir) / f"{key}.json"
    if not path.exists():
        return False
    entry = read_json(path)
    if entry.get("status") != "complete":
        return False
    if entry.get("request_hash") != key or entry.get("request") != request:
        raise ValueError(f"Cache request mismatch: {path}")
    return True


DEFAULT_LABELS = Path("data/Defects4J/BIC_dataset/combined.csv")


def add_labels_argument(parser):
    parser.add_argument("--labels", type=Path,
                        help="BIC label CSV (default: <fonte-root>/data/Defects4J/BIC_dataset/combined.csv, "
                             "the 130 ICSE'23 bugs). BIC_dataset/extension/combined.csv selects 206 bugs; "
                             "a different list requires an explicit --output-dir")


def add_dry_run_argument(parser):
    parser.add_argument("--dry-run", action="store_true",
                        help="Prepare the selected bugs in a temporary directory and print candidates, "
                             "cache coverage, request sizes and an input-cost estimate. Writes no "
                             "output directory and sends no requests (Fonte SBFL caches may be written)")


def labels_path(args):
    labels = getattr(args, "labels", None)
    return Path(labels) if labels is not None else Path(args.fonte_root) / DEFAULT_LABELS


def label_id(path):
    """Stable manifest value: repository-relative when possible."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def check_labels(parser, args, output_dir_given):
    """Keep each output directory tied to one label list; old manifests used the default."""
    requested = label_id(labels_path(args))
    default = label_id(Path(args.fonte_root) / DEFAULT_LABELS)
    if requested != default and not output_dir_given:
        parser.error("A non-default --labels list requires an explicit --output-dir")
    path = args.output_dir / "manifest.json"
    if path.exists():
        saved = read_json(path).get("labels", default)
        if saved != requested:
            parser.error(f"{args.output_dir} was prepared from {saved}, not {requested}. "
                         "Choose a separate --output-dir or pass the original --labels.")


def check_diff_policy(parser, args):
    """Keep separate benchmark directories for different patch sources and questions."""
    path = args.output_dir / "manifest.json"
    if not path.exists():
        return
    manifest = read_json(path)
    if manifest.get("diff_policy") != diff_policy(args.diff_source):
        parser.error(f"{args.output_dir} uses a different diff source. Choose a separate --output-dir "
                     "or use the original --diff-source for this run.")
    if manifest.get("question_version", QUESTION_VERSION) != args.question_version:
        parser.error(f"{args.output_dir} uses a different question. Choose a separate --output-dir "
                     "or use the original --question-version for this run.")


def prepare(args):
    """Create reviewable inputs, request previews, and native Fonte baselines."""
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fonte = load_fonte(args.fonte_root)
    labels = pd.read_csv(labels_path(args), dtype=str)
    labels["bug"] = labels.pid + "-" + labels.vid + "b"
    if args.bugs:
        unknown = set(args.bugs) - set(labels.bug)
        if unknown:
            raise ValueError(f"Unknown bugs: {sorted(unknown)}")
        labels = labels[labels.bug.isin(args.bugs)]
    entries = []
    for number, label in enumerate(labels.itertuples(index=False), 1):
        entry = {"bug": label.bug, "project": label.pid, "status": "preparing"}
        try:
            dataset = prepare_fonte(args.fonte_root, label.bug, diff_source=args.diff_source,
                                    repos_dir=args.repos_dir, legacy_repos_dir=args.legacy_repos_dir)
            commits = [row["sha"] for row in dataset["commits"]]
            matches = [sha for sha in commits if sha.startswith(label.commit[:7])]
            if len(matches) != 1:
                raise ValueError("The labeled BIC is missing or ambiguous in Fonte's candidate set")
            bic = matches[0]
            fault_dir = args.fonte_root / "data/Defects4J/core" / label.bug
            excluded = fonte.get_style_change_commits(str(fault_dir), "git", with_Rewrite=True)
            votes = fonte.vote_for_commits(str(fault_dir), "git", "Ochiai", .1,
                                          lambda row: 1 / row.max_rank,
                                          excluded=excluded, adjust_depth=True)
            expected = {str(sha) for sha in votes.index if sha not in excluded}
            if expected != {sha[:7] for sha in commits}:
                raise ValueError("Prepared candidate set differs from Fonte's voting candidate set")
            scores = [float(votes.loc[sha[:7], "vote"]) for sha in commits]
            if any(not math.isfinite(value) or value <= 0 for value in scores):
                raise ValueError("Native Fonte would remove nonpositive scores; fixed-set comparison unavailable")
            standard_n, standard_p = fonte.standard_bisection(commits, bic, return_pivots=True)
            fonte_n, fonte_p = fonte.weighted_bisection(commits, scores, bic, return_pivots=True)
            bic_index = commits.index(bic)
            rank = sum(value >= scores[bic_index] for value in scores)  # worst rank for ties
            bug_dir = args.output_dir / "bugs" / label.bug
            write_json(bug_dir / "input.json", dataset)
            write_json(bug_dir / "fonte.json", {
                "bic": bic, "commits": commits, "votes": scores,
                "standard": trace_from_pivots(commits, bic, standard_p),
                "fonte": trace_from_pivots(commits, bic, fonte_p),
            })
            count = cached = truncated = total_bytes = largest_bytes = uncached_bytes = 0
            with (bug_dir / "requests.jsonl").open("w", encoding="utf-8") as stream:
                for commit, request, key in requests_for(dataset, args.model, args.max_diff_chars,
                                                         max_request_bytes=args.max_request_bytes,
                                                         question_version=args.question_version):
                    encoded = json.dumps(request, ensure_ascii=False)
                    size = len(encoded.encode("utf-8"))
                    stream.write(json.dumps({"sha": commit["sha"], "request_hash": key,
                                             "request": request}, ensure_ascii=False) + "\n")
                    count += 1
                    hit = cache_complete(args.cache_dir, request, key)
                    cached += hit
                    truncated += request["state"]["candidate"].get("diff_truncated", False)
                    total_bytes += size
                    uncached_bytes += 0 if hit else size
                    largest_bytes = max(largest_bytes, size)
            entry.update(status="prepared", candidate_count=count, cached_requests=cached,
                         uncached_requests=count - cached, request_bytes=total_bytes,
                         uncached_request_bytes=uncached_bytes,
                         largest_request_bytes=largest_bytes, truncated_diffs=truncated,
                         standard_tests=standard_n, fonte_tests=fonte_n, fonte_rank=rank,
                         history_count=dataset["source"]["history_count"], bic=bic,
                         input_path=str(bug_dir / "input.json"))
        except Exception as exc:
            entry.update(status="preparation_error", error=f"{type(exc).__name__}: {exc}")
        entries.append(entry)
        if number % 10 == 0 or number == len(labels):
            print(f"Prepared {number}/{len(labels)} bugs", flush=True)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "question_version": args.question_version, "uniform_mix": args.uniform_mix,
        "max_diff_chars": args.max_diff_chars, "fonte_filtering": True,
        "labels": label_id(labels_path(args)),
        "context_policy": context_policy(args.max_request_bytes),
        "diff_policy": diff_policy(args.diff_source),
        "fonte": {"tool": "git", "formula": "Ochiai", "voting": "max-0", "decay": .1, "stage2": True},
        "cache_dir": str(args.cache_dir), "entries": entries,
        "total_bugs": len(entries),
        "prepared_bugs": sum(e["status"] == "prepared" for e in entries),
        "candidate_requests": sum(e.get("candidate_count", 0) for e in entries),
        "cached_requests": sum(e.get("cached_requests", 0) for e in entries),
        "uncached_requests": sum(e.get("uncached_requests", 0) for e in entries),
        "total_request_bytes": sum(e.get("request_bytes", 0) for e in entries),
        "truncated_diffs": sum(e.get("truncated_diffs", 0) for e in entries),
        "largest_request_bytes": max(e.get("largest_request_bytes", 0) for e in entries),
        "price_per_million_input_tokens_usd": PRICE_PER_MILLION,
        "price_source": "https://docs.typesafe.ai/models",
        "issue_policy": "Stored reports verbatim; potentially contain hindsight/fix information",
    }
    write_json(args.output_dir / "manifest.json", manifest)
    pd.DataFrame(entries).to_csv(args.output_dir / "preflight.csv", index=False)
    return manifest


# Serialized request bytes per billed Jev input token, measured on 2,972 completed cache
# entries (2026-12-19): median 3.06, min 2.02, p95 3.59. Billing includes provider overhead.
BYTES_PER_TOKEN_ESTIMATE = 3
BYTES_PER_TOKEN_HIGH = 2


def dry_run(args, price_per_million=PRICE_PER_MILLION):
    """Prepare in a temporary directory and print what a run would send; no requests or outputs."""
    with tempfile.TemporaryDirectory(prefix="jevbisect-dry-run-") as tmp:
        args.output_dir = Path(tmp)
        manifest = prepare(args)
    print(format_dry_run(manifest, price_per_million), flush=True)
    return manifest


def format_dry_run(manifest, price_per_million=None):
    columns = ["bug", "status", "history_count", "candidate_count", "cached_requests",
               "uncached_requests", "uncached_request_bytes", "largest_request_bytes",
               "truncated_diffs", "standard_tests", "fonte_tests", "fonte_rank"]
    frame = pd.DataFrame(manifest["entries"]).reindex(columns=columns)
    frame = frame.rename(columns={
        "history_count": "history", "candidate_count": "candidates", "cached_requests": "cached",
        "uncached_requests": "uncached", "uncached_request_bytes": "uncached_bytes",
        "largest_request_bytes": "largest_bytes", "truncated_diffs": "excerpted",
        "standard_tests": "standard", "fonte_tests": "fonte"})
    numeric = frame.columns.drop(["bug", "status"])
    frame[numeric] = frame[numeric].astype("Int64")
    lines = [f"DRY RUN: nothing written to the output directory; no model requests sent.",
             f"Labels: {manifest['labels']} | model {manifest['model']} | question "
             f"{manifest['question_version']} | diffs {manifest.get('diff_policy') or 'stored'} | "
             f"context {manifest.get('context_policy')}",
             frame.to_string(index=False)]
    errors = [e for e in manifest["entries"] if e["status"] != "prepared"]
    lines += [f"  {e['bug']}: {e.get('error')}" for e in errors]
    uncached_bytes = sum(e.get("uncached_request_bytes", 0) for e in manifest["entries"])
    lines.append(f"Total: {manifest['prepared_bugs']}/{manifest['total_bugs']} bugs prepared; "
                 f"{manifest['candidate_requests']} requests, {manifest['cached_requests']} cached, "
                 f"{manifest['uncached_requests']} to send ({uncached_bytes:,} bytes)")
    if price_per_million is not None and manifest["uncached_requests"]:
        cost = lambda tokens: tokens * price_per_million / 1e6
        typical = cost(uncached_bytes / BYTES_PER_TOKEN_ESTIMATE)
        high = cost(uncached_bytes / BYTES_PER_TOKEN_HIGH)
        bound = cost(manifest["uncached_requests"] * RESERVED_TOKENS_PER_CALL)
        lines.append(f"Estimated input cost at ${price_per_million}/M tokens: ~${typical:.4f} "
                     f"({BYTES_PER_TOKEN_ESTIMATE} bytes/token), high ${high:.4f} "
                     f"({BYTES_PER_TOKEN_HIGH} bytes/token); hard bound ${bound:.4f} "
                     f"({RESERVED_TOKENS_PER_CALL} tokens/call)")
    return "\n".join(lines)


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Reserve the default context limit before calls; conservatively account errors.

    The ledger is cumulative across resumed runs in this output directory. A failed
    request reserves its full allowance because its billed usage is not reported.
    SDK retries are disabled so one reservation corresponds to one HTTP attempt.
    """
    def __init__(self, path, max_cost_usd):
        if not math.isfinite(max_cost_usd) or max_cost_usd <= 0:
            raise ValueError("--max-cost-usd must be positive and finite")
        self.path = Path(path)
        self.limit = int(max_cost_usd / PRICE_PER_MILLION * 1_000_000)
        self.lock = threading.Lock()
        self.reserved = 0
        self.used = self.success_tokens = self.successes = self.failures = 0
        self.stopped = threading.Event()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                self.used += row["accounted_tokens"]
                if row["status"] == "complete":
                    self.successes += 1
                    self.success_tokens += row["input_tokens"]
                else:
                    self.failures += 1

    def reserve(self):
        with self.lock:
            if self.stopped.is_set() or self.used + self.reserved + RESERVED_TOKENS_PER_CALL > self.limit:
                self.stopped.set()
                raise BudgetExceeded("Local experiment budget exhausted; cached results are retained")
            self.reserved += RESERVED_TOKENS_PER_CALL

    def finish(self, bug, key, response=None, error=None):
        with self.lock:
            self.reserved -= RESERVED_TOKENS_PER_CALL
            usage = response.model_dump(mode="json").get("usage", {}) if response is not None else {}
            tokens = usage.get("input_tokens")
            known = isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0
            accounted = tokens if known else RESERVED_TOKENS_PER_CALL
            self.used += accounted
            if response is not None and known:
                self.successes += 1
                self.success_tokens += tokens
            else:
                self.failures += 1
            row = {"time": datetime.now(timezone.utc).isoformat(), "bug": bug,
                   "request_hash": key, "status": "complete" if response is not None and known else "error",
                   "input_tokens": tokens if known else None, "accounted_tokens": accounted,
                   "error_type": type(error).__name__ if error else None}
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")

    def summary(self):
        with self.lock:
            return {"successful_api_calls": self.successes, "failed_or_unknown_usage_calls": self.failures,
                    "successful_input_tokens": self.success_tokens, "accounted_tokens": self.used,
                    "estimated_success_cost_usd": self.success_tokens * PRICE_PER_MILLION / 1_000_000,
                    "conservative_accounted_cost_usd": self.used * PRICE_PER_MILLION / 1_000_000,
                    "budget_exhausted": self.stopped.is_set()}


def run_requests(args, manifest):
    """Score unique uncached requests concurrently, preserving every original payload."""
    limit = saved_request_limit(manifest)
    version = manifest.get("question_version", QUESTION_VERSION)
    tasks = {}
    for entry in manifest["entries"]:
        if entry["status"] != "prepared":
            continue
        dataset = read_prepared(entry["input_path"], manifest)
        for commit, request, key in requests_for(dataset, args.model, args.max_diff_chars,
                                                 max_request_bytes=limit, question_version=version):
            if not cache_complete(args.cache_dir, request, key):
                tasks.setdefault(key, (entry["bug"], {**dataset, "commits": [commit]}))

    def submit(key, dataset, client):
        score_dataset(dataset, args.cache_dir, args.model, args.max_diff_chars,
                      client=client, max_request_bytes=limit, question_version=version)

    run_budgeted_tasks(args, tasks, submit)


def run_budgeted_tasks(args, tasks, submit):
    """Run each unique key's (bug, payload) with a budgeted client, including retries."""
    from typesafe_sdk import RetryPolicy, TypeSafeClient

    budget = Budget(args.output_dir / "usage_ledger.jsonl", args.max_cost_usd)
    failures = []
    local = threading.local()
    clients, clients_lock = [], threading.Lock()

    class Client:
        def __init__(self, bug, key):
            self.bug, self.key = bug, key

        def system_one(self, **kwargs):
            if not hasattr(local, "client"):
                local.client = TypeSafeClient(model=args.model, retry=RetryPolicy(max_retries=0), timeout=60)
                with clients_lock:
                    clients.append(local.client)
            # A few explicit retries on transient HTTP failures, each separately budgeted.
            for attempt in range(4):
                budget.reserve()
                try:
                    response = local.client.system_one(**kwargs)
                except Exception as exc:
                    budget.finish(self.bug, self.key, error=exc)
                    status = getattr(exc, "status", None)
                    if status in {429, 500, 502, 503, 504, 529} and attempt < 3:
                        retry_ms = getattr(exc, "retry_after_ms", None) or 0
                        time.sleep(max(2 ** (attempt + 1), retry_ms / 1000))
                        continue
                    raise
                budget.finish(self.bug, self.key, response=response)
                return response

    def score(key, bug, payload):
        if budget.stopped.is_set():
            return {"bug": bug, "request_hash": key, "status": "budget_deferred"}
        try:
            submit(key, payload, Client(bug, key))
            return None
        except Exception as exc:
            return {"bug": bug, "request_hash": key, "status": "scoring_error", "error": str(exc)}

    started = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(score, key, bug, payload) for key, (bug, payload) in tasks.items()]
            for done, future in enumerate(as_completed(futures), 1):
                failure = future.result()
                if failure:
                    failures.append(failure)
                if done % 50 == 0 or done == len(futures):
                    progress = {"completed_tasks": done, "total_tasks": len(futures),
                                "errors_or_deferred": len(failures), "elapsed_seconds": time.monotonic() - started,
                                **budget.summary()}
                    write_json(args.output_dir / "progress.json", progress)
                    print(f"Scoring {done}/{len(futures)}; errors/deferred {len(failures)}; "
                          f"accounted ${progress['conservative_accounted_cost_usd']:.3f}; "
                          f"{progress['elapsed_seconds']:.0f}s", flush=True)
    finally:
        for client in clients:
            client.close()
        write_json(args.output_dir / "run_usage.json", budget.summary())
        write_json(args.output_dir / "request_failures.json", failures)


class OfflineClient:
    def system_one(self, **kwargs):
        raise RuntimeError("Missing cached answer; offline summary must not call the API")


def is_context_error(error):
    """Recognize both TypeSafe and Ollama context and request-size rejections."""
    return any(message in error.lower() for message in (
        "max_tokens_exceeded", "http 413", "text and schema must not exceed",
        "exceeds the available context size", "prompt is longer than the context length",
    ))


def collect_results(args, manifest):
    limit = saved_request_limit(manifest)
    version = manifest.get("question_version", QUESTION_VERSION)
    rows = []
    for entry in manifest["entries"]:
        row = dict(entry)
        if row["status"] != "prepared":
            rows.append(row)
            continue
        dataset = read_prepared(row["input_path"], manifest)
        missing = []
        errors = []
        for commit, request, key in requests_for(dataset, args.model, args.max_diff_chars,
                                                 max_request_bytes=limit, question_version=version):
            if not cache_complete(args.cache_dir, request, key):
                missing.append(commit["sha"])
                path = args.cache_dir / f"{key}.json"
                if path.exists():
                    cached = read_json(path)
                    if cached.get("status") == "error":
                        errors.append(cached.get("error", "unknown error"))
        row["missing_scores"] = len(missing)
        row["context_limit_errors"] = sum(is_context_error(error) for error in errors)
        if missing:
            row.update(status="incomplete", error=f"{len(missing)} missing scores; {len(errors)} cached errors")
            rows.append(row)
            continue
        try:
            if manifest.get("backend") == "ollama":
                from .ollama_scoring import score_dataset_ollama
                artifact = score_dataset_ollama(dataset, args.cache_dir, args.model, args.max_diff_chars,
                                                max_request_bytes=limit, question_version=version)
            else:
                artifact = score_dataset(dataset, args.cache_dir, args.model, args.max_diff_chars,
                                         client=OfflineClient(), max_request_bytes=limit, question_version=version)
            bug_dir = args.output_dir / "bugs" / row["bug"]
            write_json(bug_dir / "jev_scores.json", artifact)
            source = read_json(bug_dir / "fonte.json")
            commits, bic = source["commits"], source["bic"]
            scores = [c["score"] for c in artifact["commits"]]
            token_counts = [c["usage"].get("input_tokens") for c in artifact["commits"]]
            input_tokens = (sum(token_counts) if all(isinstance(value, (int, float))
                            and math.isfinite(value) and value >= 0 for value in token_counts) else None)
            result = simulate_weights(commits, make_weights(scores, args.uniform_mix), bic)
            index = commits.index(bic)
            write_json(bug_dir / "jev_simulation.json", result)
            row.update(status="complete", jev_tests=result["test_count"],
                       jev_rank=sum(value >= scores[index] for value in scores),
                       jev_input_tokens=input_tokens,
                       jev_scoring_seconds=sum(c["elapsed_seconds"] for c in artifact["commits"]),
                       jev_zero_scores=sum(value == 0 for value in scores),
                       tests_saved_vs_fonte=row["fonte_tests"] - result["test_count"],
                       tests_saved_vs_standard=row["standard_tests"] - result["test_count"])
        except Exception as exc:
            row.update(status="evaluation_error", error=str(exc))
        rows.append(row)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonte-root", type=Path, default=ROOT / "fonte")
    parser.add_argument("--output-dir", type=Path,
                        help="Benchmark output (default: reports/jevbisect/benchmark_<diff-source>)")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "reports/jevbisect/cache")
    parser.add_argument("--bugs", nargs="+")
    add_labels_argument(parser)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--uniform-mix", type=float, default=0.0,
                        help="Optional sensitivity variant; default 0 uses the main method's direct score normalization")
    parser.add_argument("--max-diff-chars", type=int)
    add_context_arguments(parser)
    add_diff_arguments(parser)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run-jev", action="store_true", help="Send uncached requests to TypeSafe")
    parser.add_argument("--reuse-prepared", action="store_true",
                        help="Reuse this output directory's manifest and prepared Fonte inputs")
    parser.add_argument("--max-cost-usd", type=float, help="Cumulative local budget in this output directory")
    add_dry_run_argument(parser)
    args = parser.parse_args(argv)
    probability(args.uniform_mix)
    if args.workers < 1 or (args.max_diff_chars is not None and args.max_diff_chars < 128):
        parser.error("workers must be positive; max-diff-chars must be at least 128")
    if args.dry_run:
        if args.run_jev or args.reuse_prepared:
            parser.error("--dry-run cannot be combined with --run-jev or --reuse-prepared")
        dry_run(args)
        return
    output_dir_given = args.output_dir is not None
    if args.output_dir is None:
        suffix = "" if args.question_version == QUESTION_VERSION else "_v2"
        args.output_dir = ROOT / "reports/jevbisect" / f"benchmark_{args.diff_source}{suffix}"
    check_labels(parser, args, output_dir_given)
    check_diff_policy(parser, args)
    if args.run_jev and (args.max_cost_usd is None or not math.isfinite(args.max_cost_usd) or args.max_cost_usd <= 0):
        parser.error("--run-jev requires a positive --max-cost-usd")
    if args.reuse_prepared:
        manifest = read_json(args.output_dir / "manifest.json")
        if (manifest["model"] != args.model or manifest["question_version"] != args.question_version
                or manifest.get("context_policy") != context_policy(args.max_request_bytes)
                or manifest["max_diff_chars"] != args.max_diff_chars or args.bugs):
            parser.error("Prepared model/question/diff/context settings must match; rebuild without --reuse-prepared")
        manifest["uniform_mix"] = args.uniform_mix
        write_json(args.output_dir / "manifest.json", manifest)
    else:
        manifest = prepare(args)
    print(f"Ready: {manifest['prepared_bugs']}/{manifest['total_bugs']} bugs; "
          f"{manifest['candidate_requests']} requests; {manifest['cached_requests']} cached", flush=True)
    if args.run_jev:
        if manifest["prepared_bugs"] != manifest["total_bugs"]:
            parser.error("Some requested bugs failed preflight. Check preflight.csv before scoring.")
        run_requests(args, manifest)
    from .benchmark_report import write_report
    write_report(args.output_dir, manifest, collect_results(args, manifest))
    print(f"Report: {args.output_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
