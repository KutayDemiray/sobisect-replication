"""Dataset-wide Fonte/JevBisect comparison scored by a local Ollama System One endpoint.

Same preparation, offline evaluation and report as ``python -m jevbisect.benchmark``;
only the scoring transport differs (no API key, no cost budget). Offline unless
``--run-ollama`` is supplied. Example::

    python -m jevbisect.ollama_benchmark --run-ollama \\
        --host 127.0.0.1 --port 11434 --model nimble --workers 2

Each model gets its own folders, named by ``ollama_scoring.model_slug``:
``reports/jevbisect/benchmark_ollama_git/<model>/`` and ``reports/jevbisect/cache_ollama/<model>/``.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from pathlib import Path
import time

from .benchmark import (add_dry_run_argument, add_labels_argument, cache_complete, check_diff_policy,
                        check_labels, collect_results, dry_run, prepare)
from .bisection import probability
from .data import read_json, read_prepared, write_json
from .git_diff import add_diff_arguments
from .ollama_scoring import (add_endpoint_arguments, client_from_args, default_cache_dir, model_slug,
                             score_request)
from .questions import QUESTION_VERSION, add_context_arguments, context_policy, saved_request_limit
from .scoring import requests_for

ROOT = Path(__file__).resolve().parents[1]


def default_output_dir(model, diff_source="git"):
    return ROOT / "reports/jevbisect" / f"benchmark_ollama_{diff_source}" / model_slug(model)


def run_requests(args, manifest, client):
    """Score unique uncached requests concurrently; failures are recorded, never zero scores."""
    tasks = {}
    limit = saved_request_limit(manifest)
    for entry in manifest["entries"]:
        if entry["status"] != "prepared":
            continue
        dataset = read_prepared(entry["input_path"], manifest)
        for _commit, request, key in requests_for(dataset, args.model, args.max_diff_chars,
                                                  max_request_bytes=limit,
                                                  question_version=manifest["question_version"]):
            if not cache_complete(args.cache_dir, request, key):
                tasks.setdefault(key, (entry["bug"], request))
    print(f"Uncached unique requests: {len(tasks)}; endpoint {client.url}", flush=True)

    def score(key, bug, request):
        try:
            score_request(client, request, key, args.cache_dir, question_version=manifest["question_version"])
            return None
        except Exception as exc:
            return {"bug": bug, "request_hash": key, "status": "scoring_error",
                    "error": f"{type(exc).__name__}: {exc}"}

    failures, started = [], time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(score, key, bug, request) for key, (bug, request) in tasks.items()]
            for done, future in enumerate(as_completed(futures), 1):
                failure = future.result()
                if failure:
                    failures.append(failure)
                if done % 25 == 0 or done == len(futures):
                    progress = {"completed_tasks": done, "total_tasks": len(futures),
                                "errors": len(failures), "elapsed_seconds": time.monotonic() - started,
                                "endpoint": client.url, "model": args.model}
                    write_json(args.output_dir / "progress.json", progress)
                    print(f"Scoring {done}/{len(futures)}; errors {len(failures)}; "
                          f"{progress['elapsed_seconds']:.0f}s", flush=True)
    finally:
        write_json(args.output_dir / "request_failures.json", failures)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fonte-root", type=Path, default=ROOT / "fonte")
    parser.add_argument("--output-dir", type=Path,
                        help="Benchmark output (default: reports/jevbisect/benchmark_ollama_<diff-source>/<model>)")
    parser.add_argument("--cache-dir", type=Path,
                        help="Ollama answer cache (default: reports/jevbisect/cache_ollama/<model>)")
    parser.add_argument("--bugs", nargs="+")
    add_labels_argument(parser)
    parser.add_argument("--uniform-mix", type=float, default=0.0)
    parser.add_argument("--max-diff-chars", type=int)
    add_context_arguments(parser)
    add_diff_arguments(parser)
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent requests to the local server (default: 1)")
    parser.add_argument("--run-ollama", action="store_true", help="Send uncached requests to the Ollama endpoint")
    parser.add_argument("--reuse-prepared", action="store_true",
                        help="Reuse this output directory's manifest and prepared Fonte inputs")
    add_endpoint_arguments(parser)
    add_dry_run_argument(parser)
    args = parser.parse_args(argv)
    try:
        probability(args.uniform_mix)
    except ValueError as exc:
        parser.error(f"--uniform-mix: {exc}")
    if args.workers < 1 or (args.max_diff_chars is not None and args.max_diff_chars < 128):
        parser.error("workers must be positive; max-diff-chars must be at least 128")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive")
    client = client_from_args(args)  # validates host/port before any preparation work
    output_dir_given = args.output_dir is not None
    if args.output_dir is None:
        args.output_dir = default_output_dir(args.model, args.diff_source)
        if args.question_version != QUESTION_VERSION:
            args.output_dir = args.output_dir / "v2"
    if args.cache_dir is None:
        args.cache_dir = default_cache_dir(args.model)
    if args.dry_run:
        if args.run_ollama or args.reuse_prepared:
            parser.error("--dry-run cannot be combined with --run-ollama or --reuse-prepared")
        dry_run(args, price_per_million=None)  # local inference has no per-token price
        return
    check_labels(parser, args, output_dir_given)
    check_diff_policy(parser, args)
    existing = args.output_dir / "manifest.json"
    if existing.exists() and read_json(existing).get("model") != args.model:
        parser.error(f"{args.output_dir} holds results for model {read_json(existing).get('model')!r}; "
                     "use another --output-dir or omit it for the per-model default")
    print(f"Model {args.model}: output {args.output_dir}; cache {args.cache_dir}", flush=True)
    if args.reuse_prepared:
        manifest = read_json(args.output_dir / "manifest.json")
        if (manifest["model"] != args.model or manifest["question_version"] != args.question_version
                or manifest.get("context_policy") != context_policy(args.max_request_bytes)
                or manifest["max_diff_chars"] != args.max_diff_chars or args.bugs):
            parser.error("Prepared model/question/diff/context settings must match; rebuild without --reuse-prepared")
        manifest["uniform_mix"] = args.uniform_mix
    else:
        manifest = prepare(args)
        for key in ("price_per_million_input_tokens_usd", "price_source"):
            manifest.pop(key, None)  # cloud pricing does not apply to a local server
    manifest.update(backend="ollama", endpoint=client.url)
    write_json(args.output_dir / "manifest.json", manifest)
    print(f"Ready: {manifest['prepared_bugs']}/{manifest['total_bugs']} bugs; "
          f"{manifest['candidate_requests']} requests; {manifest['cached_requests']} cached", flush=True)
    if args.run_ollama:
        if manifest["prepared_bugs"] != manifest["total_bugs"]:
            parser.error("Some requested bugs failed preflight. Check preflight.csv before scoring.")
        run_requests(args, manifest, client)
    from .benchmark_report import write_report
    write_report(args.output_dir, manifest, collect_results(args, manifest))
    print(f"Report: {args.output_dir / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
