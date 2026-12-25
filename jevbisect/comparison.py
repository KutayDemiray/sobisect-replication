"""Alignment and trace helpers for compare_fonte.ipynb (no API calls)."""

import math

from .bisection import make_weights, probability, search
from .context import DEFAULT_REQUEST_BYTES
from .questions import DEFAULT_MODEL, QUESTION_VERSION
from .scoring import requests_for


def align_jev_scores(artifact, dataset, model=DEFAULT_MODEL, max_diff_chars=None,
                     score_sources=("jev",), *, max_request_bytes=DEFAULT_REQUEST_BYTES,
                     question_version=QUESTION_VERSION):
    """Require a real scoring artifact with matching evidence for every candidate.

    A broader artifact is allowed. Its rows are explicitly aligned by full SHA;
    absent scores never become zeros and never shrink the comparison set.
    """
    if artifact.get("schema_version") != 1 or artifact.get("order") != "newest_first":
        raise ValueError("Jev scores must have schema_version=1 and order=newest_first")
    if artifact.get("score_source") not in score_sources:
        raise ValueError("Saved score source does not match the selected scoring backend")
    if artifact.get("model_requested") != model:
        raise ValueError("Saved model differs from MODEL in the notebook")
    if artifact.get("question_version") != question_version:
        raise ValueError("Saved question version differs from the current question")
    if artifact.get("issue") != dataset["issue"]:
        raise ValueError("Saved issue text differs from the notebook issue")
    rows = artifact.get("commits", [])
    by_sha = {}
    for row in rows:
        if row["sha"] in by_sha:
            raise ValueError(f"Duplicate SHA in Jev scores: {row['sha']}")
        by_sha[row["sha"]] = row
    aligned, missing, mismatched = [], [], []
    for commit, request, key in requests_for(dataset, model, max_diff_chars,
                                             max_request_bytes=max_request_bytes, question_version=question_version):
        row = by_sha.get(commit["sha"])
        if row is None:
            missing.append(commit["sha"])
            continue
        if row.get("request_hash") != key:
            mismatched.append(commit["sha"])
            continue
        aligned.append(dict(row, score=probability(row["score"])))
    if missing or mismatched:
        raise ValueError(
            f"Jev artifact is incompatible: {len(missing)} missing candidates, "
            f"{len(mismatched)} changed requests. Check the input, question, "
            "USE_FONTE_FILTERING, MAX_DIFF_CHARS and the request byte budget."
        )
    return aligned


def smoothed_fonte_weights(votes, uniform_mix=0.0):
    """Fonte votes are not bounded by one; normalize before the shared smoother."""
    votes = [float(value) for value in votes]
    if not votes or any(not math.isfinite(value) or value < 0 for value in votes):
        raise ValueError("Fonte votes must be a nonempty list of finite nonnegative values")
    total = math.fsum(votes)
    if total <= 0 or not math.isfinite(total):
        raise ValueError("Fonte votes must have a positive finite sum")
    return make_weights([value / total for value in votes], uniform_mix)


def simulate_weights(commits, weights, bic):
    target = commits.index(bic)
    positions = {sha: index for index, sha in enumerate(commits)}
    return search(commits, weights, lambda sha: positions[sha] <= target)


def trace_from_pivots(commits, bic, pivots):
    """Translate Fonte's returned pivots without rerunning its search policy."""
    target = commits.index(bic)
    result = {
        "found_commit": bic,
        "test_count": len(pivots),
        "trace": [
            {"index": index, "sha": commits[index],
             "outcome": "bad" if index <= target else "good"}
            for index in pivots
        ],
    }
    replay_trace(commits, result)
    return result


def replay_trace(commits, result):
    """Add interval sizes and bounds for plots; reject inconsistent traces."""
    bad, good = 0, len(commits)
    rows = []
    for step, entry in enumerate(result["trace"], start=1):
        pivot = entry["index"]
        if not bad < pivot < good or commits[pivot] != entry["sha"]:
            raise ValueError("Trace pivot does not belong to the active interval")
        before = (bad, good)
        if entry["outcome"] == "bad":
            bad = pivot
        elif entry["outcome"] == "good":
            good = pivot
        else:
            raise ValueError("Trace outcome must be good or bad")
        rows.append({
            "step": step, **entry, "bad_before": before[0], "good_before": before[1],
            "bad_after": bad, "good_after": good,
            "remaining_before": before[1] - before[0], "remaining_after": good - bad,
        })
    if good - bad != 1 or commits[bad] != result["found_commit"]:
        raise ValueError("Trace does not isolate its reported inducing commit")
    if len(rows) != result["test_count"]:
        raise ValueError("Trace length and test count disagree")
    return rows
