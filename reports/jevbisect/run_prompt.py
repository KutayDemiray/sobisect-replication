"""Run the proposed symptom question against the exact Git benchmark states.

Offline by default. The optional live run reuses responses across identical
payloads and the usage ledger across retries and restarts.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from jevbisect.benchmark import PRICE_PER_MILLION, cache_complete, run_budgeted_tasks
from jevbisect.bisection import probability
from jevbisect.context import MODEL_BYTES, json_bytes
from jevbisect.data import read_json, write_json
from jevbisect.questions import (DEFAULT_MODEL, QUESTION, QUESTION_ID, QUESTION_VERSION,
                                 SYMPTOM_QUESTION as SYMPTOM, SYMPTOM_VERSION as VERSION,
                                 saved_request_limit)
from jevbisect.scoring import request_key

HERE = Path(__file__).resolve().parent
BASE = HERE / "benchmark_git"
OUT = HERE / "prompt_comparison"
CACHE = HERE / "cache"


def matched_requests(bug, limit):
    """Change only the question. Keep even near-limit excerpts exactly as shown for v1."""
    folder = BASE / "bugs" / bug
    native = read_json(folder / "fonte.json")
    scores = read_json(folder / "jev_scores.json")
    if (scores["question_version"] != QUESTION_VERSION or scores["model_requested"] != DEFAULT_MODEL
            or scores["order"] != "newest_first" or scores["score_source"] != "jev"):
        raise ValueError(f"Unexpected reference scores for {bug}")
    with (folder / "requests.jsonl").open() as stream:
        for sha, saved, preview in zip(native["commits"], scores["commits"], map(json.loads, stream), strict=True):
            original = preview["request"]
            old_key = request_key(original)
            if not (sha == saved["sha"] == preview["sha"]
                    and original["model"] == DEFAULT_MODEL
                    and original["questions"] == {QUESTION_ID: QUESTION}
                    and original["state"]["issue"] == scores["issue"]
                    and old_key == saved["request_hash"] == preview["request_hash"]):
                raise ValueError(f"Reference mismatch for {bug} {sha}")
            req = dict(original, questions={QUESTION_ID: SYMPTOM})
            if json_bytes(req) + max(0, MODEL_BYTES - json_bytes(req["model"])) > limit:
                raise ValueError(f"Revised question exceeds the frozen budget for {bug} {sha}")
            key = request_key(req, question_version=VERSION)
            yield sha, saved, original, key, req


def answer(key, request):
    cached = read_json(CACHE / f"{key}.json")
    if (cached["status"] != "complete" or cached["request_hash"] != key or cached["request"] != request
            or cached["response"]["model"] != DEFAULT_MODEL):
        raise ValueError(f"Cache mismatch for {key}")
    response = cached["response"]
    return probability(response["answers"][QUESTION_ID]["noul"]), response["usage"]["input_tokens"]


def prepare():
    manifest = read_json(BASE / "manifest.json")
    if (manifest["question_version"] != QUESTION_VERSION or manifest["model"] != DEFAULT_MODEL
            or manifest["diff_policy"] != "git-parent-renames-v1" or manifest["uniform_mix"] != 0):
        raise ValueError("Unexpected Git baseline")
    limit = saved_request_limit(manifest)
    tasks, seen = {}, set()
    pairs = tokens = shortened = 0
    for entry in manifest["entries"]:
        bug = entry["bug"]
        for sha, saved, original, key, req in matched_requests(bug, limit):
            pairs += 1
            shortened += saved["diff_truncated"]
            if key in seen:
                continue
            seen.add(key)
            old_score, old_tokens = answer(saved["request_hash"], original)
            if old_score != saved["score"] or old_tokens != saved["usage"]["input_tokens"]:
                raise ValueError(f"Invalid baseline for {bug} {sha}")
            if cache_complete(CACHE, req, key):
                answer(key, req)
            else:
                tokens += old_tokens
                tasks[key] = (bug, req)
    if (len(manifest["entries"]), pairs, len(seen), shortened) != (130, 13612, 12853, 1087):
        raise ValueError("Incomplete matched benchmark")
    settings = dict(source=BASE.name, model=DEFAULT_MODEL, question_version=VERSION, question=SYMPTOM,
                    reference_version=QUESTION_VERSION, context_policy=manifest["context_policy"],
                    diff_policy=manifest["diff_policy"], frozen_states=True, total_bugs=len(manifest["entries"]),
                    candidate_requests=pairs, unique_requests=len(seen), truncated_diffs=shortened,
                    price_per_million_input_tokens_usd=PRICE_PER_MILLION)
    path = OUT / "manifest.json"
    if path.exists() and read_json(path) != settings:
        raise ValueError("Prompt experiment settings changed. Please select a new directory.")
    write_json(path, settings)
    print(f"{pairs} pairs, {len(seen)} unique, {len(tasks)} uncached. "
          f"Estimated remaining cost at prior token counts: ${tokens * PRICE_PER_MILLION / 1e6:.4f}", flush=True)
    return tasks


def submit(key, request, client):
    from typesafe_sdk import Noul

    start = time.monotonic()
    response = client.system_one(model=request["model"], state=request["state"],
                                 questions={QUESTION_ID: Noul(**request["questions"][QUESTION_ID])})
    elapsed = time.monotonic() - start
    data = response.model_dump(mode="json")
    if data["model"] != DEFAULT_MODEL:
        raise ValueError(f"Unexpected model {data['model']}")
    probability(data["answers"][QUESTION_ID]["noul"])
    write_json(CACHE / f"{key}.json",
               dict(status="complete", request_hash=key, request=request, question_version=VERSION,
                    created_at=datetime.now(timezone.utc).isoformat(), response=data, elapsed_seconds=elapsed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-jev", action="store_true")
    parser.add_argument("--max-cost-usd", type=float)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", action="store_true", help="Score just the diagnostic examples")
    args = parser.parse_args()
    if args.run_jev and (not args.max_cost_usd or args.workers < 1):
        parser.error("Live scoring requires --max-cost-usd and positive workers")
    args.output_dir, args.model = OUT, DEFAULT_MODEL
    tasks = prepare()
    if args.run_jev and tasks:
        if args.pilot:
            bugs = ("Cli-29b", "Closure-59b", "Closure-61b", "Math-28b", "Jsoup-4b")
            pilot = set()
            for bug in bugs:
                native = read_json(BASE / "bugs" / bug / "fonte.json")
                for sha, _, _, key, _ in matched_requests(bug, saved_request_limit(read_json(OUT / "manifest.json"))):
                    if sha in (native["bic"], native["commits"][0], native["commits"][-1]):
                        pilot.add(key)
            tasks = {key: target for key, target in tasks.items() if key in pilot}
        if tasks:
            run_budgeted_tasks(args, tasks, submit)
            if read_json(OUT / "request_failures.json"):
                raise SystemExit("Incomplete requests. See request_failures.json before resuming.")


if __name__ == "__main__":
    main()
