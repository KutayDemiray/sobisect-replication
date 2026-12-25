"""The complete scoring question and request construction live here."""

from copy import deepcopy

from .context import DEFAULT_REQUEST_BYTES, MODEL_BYTES, POLICY_VERSION, json_bytes, select_diff

DEFAULT_MODEL = "jev-1.14.0"
QUESTION_VERSION = "issue-commit-v1"
QUESTION_ID = "introduces_failure"
QUESTION = {
    "type": "noul",
    "instructions": (
        "Does the change in `candidate.diff` plausibly introduce the incorrect "
        "behavior described in `issue`?"
    ),
    "criteria": {
        "true": "The change introduces behavior consistent with the reported failure.",
        "false": (
            "The change affects unrelated behavior, preserves the relevant behavior, "
            "or corrects the reported failure."
        ),
    },
}

SYMPTOM_VERSION = "issue-commit-v2"
SYMPTOM_QUESTION = {
    "type": "noul",
    "instructions": (
        "Does the edit in `candidate.diff` change behavior in a way that explains "
        "the specific symptom in `issue`?"
    ),
    "criteria": {
        "true": "The edit creates a path to the reported outcome, even as a side effect of a fix.",
        "false": "The edit only shares the topic, preserves this behavior, or prevents that outcome.",
    },
}

QUESTIONS = {QUESTION_VERSION: QUESTION, SYMPTOM_VERSION: SYMPTOM_QUESTION}


def context_policy(max_request_bytes):
    if max_request_bytes is None:
        return None
    return {"version": POLICY_VERSION, "max_request_bytes": max_request_bytes,
            "reserved_model_bytes": MODEL_BYTES}


def saved_request_limit(manifest):
    """Absence denotes an original, unbounded benchmark or score file."""
    policy = manifest.get("context_policy")
    limit = policy["max_request_bytes"] if policy else None
    if policy != context_policy(limit):
        raise ValueError(f"Unknown saved context policy: {policy}")
    return limit


def add_context_arguments(parser):
    def byte_limit(value):
        number = int(value)
        if number <= 0:
            raise ValueError("Request byte budget must be positive")
        return number

    parser.add_argument("--question-version", choices=QUESTIONS, default=QUESTION_VERSION,
                        help="Select the original question (default) or the v2 symptom question.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--max-request-bytes", type=byte_limit, default=DEFAULT_REQUEST_BYTES,
                       help=f"Budget for the whole UTF-8 JSON body (default: {DEFAULT_REQUEST_BYTES}).")
    group.add_argument("--no-context-filter", dest="max_request_bytes", action="store_const",
                       const=None, help="Reproduce legacy requests without a size check.")


def make_request(issue, commit, model=DEFAULT_MODEL, max_diff_chars=None, *,
                 max_request_bytes=DEFAULT_REQUEST_BYTES, methods_by_path=None,
                 question_version=QUESTION_VERSION):
    """Build the exact API body, with no labels or other dataset metadata."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a nonempty string")
    if max_diff_chars is not None and max_diff_chars < 128:
        raise ValueError("max_diff_chars must be at least 128")
    if question_version not in QUESTIONS:
        raise ValueError(f"Unknown question version: {question_version!r}")
    question = QUESTIONS[question_version]
    diff = commit["diff"]
    candidate = {"message": commit["message"], "diff": diff}
    if max_diff_chars is not None and len(diff) > max_diff_chars:
        marker = "\n[DIFF TRUNCATED: middle omitted]\n"
        remaining = max_diff_chars - len(marker)
        head = (remaining + 1) // 2
        tail = remaining // 2
        candidate["diff"] = diff[:head] + marker + diff[-tail:]
        candidate["diff_truncated"] = True
    request = {
        "model": model,
        "state": {
            "issue": {"title": issue["title"], "description": issue["description"]},
            "candidate": candidate,
        },
        "questions": {QUESTION_ID: deepcopy(question)},
    }
    if max_request_bytes is None:
        return request
    if type(max_request_bytes) is not int or max_request_bytes <= 0:
        raise ValueError("max_request_bytes must be a positive integer")
    padding = max(0, MODEL_BYTES - (json_bytes(model) - 2))
    # The matched v2 run kept v1's excerpts. Reserve the original question's
    # footprint so the slightly shorter v2 wording cannot change a window cutoff.
    padding += max(0, json_bytes(QUESTION) - json_bytes(question))
    if json_bytes(request) + padding > max_request_bytes:
        candidate.update(diff="", diff_truncated=True)
        remaining = max_request_bytes - padding - json_bytes(request)
        if remaining < 128 or not diff.strip():
            raise ValueError("Request budget too small for issue, commit message, question and diff")
        if max_diff_chars is not None:
            remaining = min(remaining, max_diff_chars)
        candidate["diff"] = select_diff(diff, request["state"]["issue"], methods_by_path or {}, remaining)
        if json_bytes(request) + padding > max_request_bytes:
            raise ValueError("Selected excerpts exceed the request byte budget")
    return request
