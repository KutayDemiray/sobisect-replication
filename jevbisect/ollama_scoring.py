"""Score issue/commit pairs with a local Ollama System One endpoint instead of TypeSafe cloud.

Run from the project root, for example::

    python -m jevbisect.ollama_scoring jevbisect/examples/input.json \\
        --host 127.0.0.1 --port 11434 --model nimble \\
        --output reports/jevbisect/demo_ollama_scores.json

Requests are built by the same ``questions.make_request`` used by the cloud path.
Cache entries share the cloud cache format (keyed by ``scoring.request_key``) so
``python -m jevbisect simulate`` and the benchmark report can read the results,
but they default to a separate directory and are tagged with ``backend: ollama``.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

from .bisection import probability
from .context import DEFAULT_REQUEST_BYTES
from .data import load_dataset, read_json, validate_dataset, write_json
from .ollama_client import (DEFAULT_HOST, DEFAULT_OLLAMA_MODEL, DEFAULT_PATH, DEFAULT_PORT,
                            DEFAULT_TIMEOUT, OllamaSystemOneClient, extract_noul)
from .questions import QUESTION_ID, QUESTION_VERSION, add_context_arguments, context_policy
from .scoring import requests_for

BACKEND = "ollama"  # Default tag; llama.cpp answers are tagged "llamacpp" and cached apart.
ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / "reports" / "jevbisect" / "cache_ollama"
LLAMACPP_CACHE_ROOT = ROOT / "reports" / "jevbisect" / "cache_llamacpp"


def model_slug(model):
    """Folder name for a model: e.g. ``clef-flash:9b-q8_0`` -> ``clef-flash_9b-q8_0``.

    Every per-model Ollama artifact (cache, benchmark, scores) uses this name.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a nonempty string")
    return re.sub(r"[^A-Za-z0-9._-]", "_", model.strip())


def default_cache_dir(model, backend=BACKEND):
    return (LLAMACPP_CACHE_ROOT if backend == "llamacpp" else CACHE_ROOT) / model_slug(model)


def default_scores_path(input_path, model):
    return Path(input_path).parent / "ollama" / model_slug(model) / "scores.json"


def normalize_response(response, request):
    """Ensure the fields read by downstream tools exist: model, usage, answers[qid].noul."""
    value = probability(extract_noul(response, QUESTION_ID))
    normalized = dict(response)
    answers = dict(normalized["answers"])
    answer = answers[QUESTION_ID]
    answers[QUESTION_ID] = {**answer, "noul": value} if isinstance(answer, dict) \
        else {"type": "noul", "noul": value}
    normalized["answers"] = answers
    if not isinstance(normalized.get("model"), str) or not normalized["model"]:
        normalized["model"] = request["model"]
    if not isinstance(normalized.get("usage"), dict):
        normalized["usage"] = {}
    return normalized, value


def score_request(client, request, key, cache_dir, *, question_version=QUESTION_VERSION,
                  backend=BACKEND):
    """Score one request with caching. Returns (response, score, elapsed, cache_hit, called).

    Failures are recorded in the cache entry and raised; they never become scores.
    """
    path = Path(cache_dir) / f"{key}.json"
    cached = read_json(path) if path.exists() else None
    if cached is not None and cached.get("status") == "complete":
        if cached.get("request") != request or cached.get("request_hash") != key:
            raise ValueError(f"cache request mismatch: {path}")
        if cached.get("backend") != backend:
            raise ValueError(f"cache entry {path} was not produced by the {backend} backend; "
                             "use a separate --cache-dir for each backend")
        response = cached["response"]
        score = probability(response["answers"][QUESTION_ID]["noul"])
        return response, score, cached["elapsed_seconds"], True, False
    if client is None:
        raise RuntimeError(f"missing cached answer {path} and no client available")
    entry = {
        "status": "pending", "request_hash": key, "question_version": question_version,
        "request": request, "backend": backend, "endpoint": client.url,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(path, entry)
    started = time.monotonic()
    try:
        raw = client.system_one(request)
        response, score = normalize_response(raw, request)
    except Exception as exc:
        entry.update(status="error", error_type=type(exc).__name__, error=str(exc))
        write_json(path, entry)
        raise
    elapsed = time.monotonic() - started
    entry.update(status="complete", response=response, elapsed_seconds=elapsed)
    write_json(path, entry)
    return response, score, elapsed, False, True


def score_dataset_ollama(dataset, cache_dir=None, model=DEFAULT_OLLAMA_MODEL,
                         max_diff_chars=None, client=None, progress=None, *,
                         max_request_bytes=DEFAULT_REQUEST_BYTES, question_version=QUESTION_VERSION,
                         backend=BACKEND):
    """Score in input order against the local endpoint; same artifact shape as ``score_dataset``."""
    dataset = validate_dataset(dataset)
    cache_dir = default_cache_dir(model, backend) if cache_dir is None else Path(cache_dir)
    rows, api_calls, cache_hits = [], 0, 0
    for commit, request, key in requests_for(dataset, model, max_diff_chars,
                                             max_request_bytes=max_request_bytes, question_version=question_version):
        try:
            response, score, elapsed, hit, called = score_request(
                client, request, key, cache_dir, question_version=question_version, backend=backend)
        except Exception as exc:
            raise RuntimeError(
                f"Scoring failed for {commit['sha']}: {exc}. The request is recorded in "
                f"{Path(cache_dir) / (key + '.json')}; rerun to reuse completed scores."
            ) from exc
        api_calls += called
        cache_hits += hit
        row = {
            "sha": commit["sha"], "message": commit["message"], "score": score,
            "request_hash": key, "model": response["model"],
            "usage": response.get("usage", {}), "elapsed_seconds": elapsed,
            "cache_hit": hit,
            "diff_truncated": request["state"]["candidate"].get("diff_truncated", False),
        }
        rows.append(row)
        if progress is not None:
            progress(len(rows), len(dataset["commits"]), row)
    return {
        "schema_version": 1, "order": "newest_first", "score_source": backend,
        "model_requested": model, "question_version": question_version,
        "context_policy": context_policy(max_request_bytes),
        "endpoint": client.url if client is not None else None,
        "issue": dataset["issue"], "source": dataset["source"], "commits": rows,
        "summary": {"candidate_count": len(rows), "api_calls": api_calls, "cache_hits": cache_hits},
    }


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def port_number(value):
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("must be in [1, 65535]")
    return number


def add_endpoint_arguments(parser):
    """Shared flags for the Ollama endpoint and model."""
    group = parser.add_argument_group("Ollama endpoint")
    group.add_argument("--host", "--ip", dest="host", default=DEFAULT_HOST,
                       help=f"Host name or IP of the Ollama server (default: {DEFAULT_HOST})")
    group.add_argument("--port", type=port_number, default=DEFAULT_PORT,
                       help=f"Port of the Ollama server (default: {DEFAULT_PORT})")
    group.add_argument("--scheme", choices=["http", "https"], default="http")
    group.add_argument("--path", default=DEFAULT_PATH, help=f"Endpoint path (default: {DEFAULT_PATH})")
    group.add_argument("--model", default=DEFAULT_OLLAMA_MODEL,
                       help=f"System One model served by Ollama (default: {DEFAULT_OLLAMA_MODEL})")
    group.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT,
                       help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT:g})")
    group.add_argument("--retries", type=nonnegative_int, default=3,
                       help="Retries for connection errors and HTTP 429/5xx (default: 3)")
    return group


def client_from_args(args):
    return OllamaSystemOneClient(host=args.host, port=args.port, path=args.path, scheme=args.scheme,
                                 timeout=args.timeout, max_retries=args.retries)


def parser():
    cli = argparse.ArgumentParser(description="Score a prepared input with a local Ollama System One endpoint.")
    cli.add_argument("input", type=Path, help="Prepared input JSON (see python -m jevbisect prepare)")
    cli.add_argument("--output", type=Path,
                     help="Score artifact JSON (default: <input dir>/ollama/<model>/scores.json)")
    add_context_arguments(cli)
    cli.add_argument("--max-diff-chars", type=positive_int,
                     help="Optional additional head/tail limit for the diff")
    cli.add_argument("--cache-dir", type=Path,
                     help=f"Ollama answer cache (default: {CACHE_ROOT}/<model>)")
    add_endpoint_arguments(cli)
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.output is None:
            args.output = default_scores_path(args.input, args.model)
        if args.cache_dir is None:
            args.cache_dir = default_cache_dir(args.model)
        if args.input.resolve() == args.output.resolve():
            raise ValueError("input and output must be different files")
        if args.max_diff_chars is not None and args.max_diff_chars < 128:
            raise ValueError("max_diff_chars must be at least 128")
        dataset = load_dataset(args.input)
        client = client_from_args(args)

        def progress(done, total, row):
            origin = "cache" if row["cache_hit"] else "ollama"
            print(f"[{done}/{total}] {row['sha'][:12]} score={row['score']:.4f} ({origin})",
                  file=sys.stderr, flush=True)

        print(f"Scoring with {args.model} at {client.url}", file=sys.stderr, flush=True)
        scores = score_dataset_ollama(dataset, args.cache_dir, args.model, args.max_diff_chars,
                                      client=client, progress=progress, max_request_bytes=args.max_request_bytes,
                                      question_version=args.question_version)
        write_json(args.output, scores)
        print(f"Saved scores to {args.output}: {json.dumps(scores['summary'])}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        cli.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
