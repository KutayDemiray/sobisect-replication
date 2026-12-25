"""One issue/commit judgment per request, with content-addressed caching."""

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from .bisection import probability
from .context import DEFAULT_REQUEST_BYTES
from .data import read_json, validate_dataset, write_json
from .questions import DEFAULT_MODEL, QUESTION_ID, QUESTION_VERSION, context_policy, make_request


def request_key(request, *, question_version=QUESTION_VERSION):
    value = {"question_version": question_version, "request": request}
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def requests_for(dataset, model=DEFAULT_MODEL, max_diff_chars=None, *,
                 max_request_bytes=DEFAULT_REQUEST_BYTES, question_version=QUESTION_VERSION):
    dataset = validate_dataset(dataset)
    source = dataset["source"]
    filtering = source.get("fonte_filtering") if isinstance(source, dict) else None
    details = filtering.get("commits", {}) if isinstance(filtering, dict) else {}
    for commit in dataset["commits"]:
        request = make_request(dataset["issue"], commit, model, max_diff_chars,
                               max_request_bytes=max_request_bytes, question_version=question_version,
                               methods_by_path=details.get(commit["sha"], {}).get("methods_by_path"))
        yield commit, request, request_key(request, question_version=question_version)


def score_dataset(dataset, cache_dir, model=DEFAULT_MODEL, max_diff_chars=None,
                  client=None, progress=None, *, max_request_bytes=DEFAULT_REQUEST_BYTES,
                  question_version=QUESTION_VERSION):
    """Score in input order. Failures raise; only completed answers are reused.

    An injected SDK client is useful for offline transport tests. Otherwise the
    client is opened lazily, so a fully cached run needs no API key or network.
    """
    dataset = validate_dataset(dataset)
    cache_dir = Path(cache_dir)
    rows, api_calls, cache_hits = [], 0, 0
    with ExitStack() as stack:
        active_client = client
        for commit, request, key in requests_for(dataset, model, max_diff_chars,
                                                 max_request_bytes=max_request_bytes, question_version=question_version):
            path = cache_dir / f"{key}.json"
            cached = read_json(path) if path.exists() else None
            hit = cached is not None and cached.get("status") == "complete"
            if hit:
                if cached.get("request") != request or cached.get("request_hash") != key:
                    raise ValueError(f"cache request mismatch: {path}")
                response = cached["response"]
                score = probability(response["answers"][QUESTION_ID]["noul"])
                elapsed = cached["elapsed_seconds"]
                cache_hits += 1
            else:
                entry = {
                    "status": "pending", "request_hash": key,
                    "question_version": question_version, "request": request,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                write_json(path, entry)
                started = time.monotonic()
                try:
                    from typesafe_sdk import Noul, TypeSafeClient

                    if active_client is None:
                        active_client = stack.enter_context(TypeSafeClient(model=model))
                    answer = active_client.system_one(
                        model=request["model"],
                        state=request["state"],
                        questions={QUESTION_ID: Noul(**request["questions"][QUESTION_ID])},
                    )
                    score = probability(answer.nouls[QUESTION_ID].noul)
                    response = answer.model_dump(mode="json")
                    elapsed = time.monotonic() - started
                    entry.update(status="complete", response=response, elapsed_seconds=elapsed)
                    write_json(path, entry)
                    api_calls += 1
                except Exception as exc:
                    entry.update(status="error", error_type=type(exc).__name__, error=str(exc))
                    write_json(path, entry)
                    raise RuntimeError(
                        f"Scoring failed for {commit['sha']}: {exc}. "
                        f"The request is recorded in {path}; rerun to reuse completed scores."
                    ) from exc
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
        "schema_version": 1, "order": "newest_first", "score_source": "jev",
        "model_requested": model, "question_version": question_version,
        "context_policy": context_policy(max_request_bytes),
        "issue": dataset["issue"], "source": dataset["source"], "commits": rows,
        "summary": {"candidate_count": len(rows), "api_calls": api_calls, "cache_hits": cache_hits},
    }
