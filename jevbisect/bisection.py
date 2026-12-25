"""Search policy; Jev and the ground-truth label are absent from this layer."""

import math

WEIGHTINGS = {"direct": (1, 0), "squared-recency": (2, 0.5), "cubic-recency": (3, 1)}


def probability(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("scores must be numbers in [0, 1]")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("scores must be finite numbers in [0, 1]")
    return float(value)


def make_weights(scores, uniform_mix=0.0, *, weighting="direct"):
    """Normalize scores in their original newest-first order.

    Optional recency rules use score**power / position**decay. Positions start
    at one and stay fixed when the search interval shrinks.
    Positive uniform_mix selects an optional sensitivity-analysis variant.
    An all-zero score vector cannot be normalized by the main method; the
    explicit positive-mixing variant retains its uniform fallback.
    """
    uniform_mix = probability(uniform_mix)
    scores = [probability(score) for score in scores]
    if not scores:
        raise ValueError("at least one score is required")
    if weighting not in WEIGHTINGS:
        raise ValueError(f"Unknown weighting {weighting!r}")
    if weighting != "direct" and any(scores):
        power, decay = WEIGHTINGS[weighting]
        # Scaling cancels on normalization and avoids underflow for tiny inputs.
        peak = max(scores)
        scores = [(score / peak) ** power / position ** decay
                  for position, score in enumerate(scores, start=1)]
    total, count = math.fsum(scores), len(scores)
    if total == 0:
        if uniform_mix == 0:
            raise ValueError("Cannot normalize all-zero scores with uniform_mix=0; "
                             "choose a positive uniform_mix for uniform weights")
        return [1.0 / count] * count
    return [uniform_mix / count + (1 - uniform_mix) * (score / total) for score in scores]


def select_pivot(weights, bad=0, good=None):
    """Balance nonnegative weight; use a count midpoint in a zero-mass interval."""
    good = len(weights) if good is None else good
    if not 0 <= bad < good <= len(weights) or good - bad < 2:
        raise ValueError("pivot requires at least two candidates in [bad, good)")
    active = weights[bad:good]
    if any(not math.isfinite(w) or w < 0 for w in active):
        raise ValueError("weights must be finite and nonnegative")
    total = math.fsum(active)
    if not math.isfinite(total):
        raise ValueError("total weight must be finite")
    if total == 0 or all(w == active[0] for w in active):
        # Uniform intervals use the earlier midpoint. Prefix-sum roundoff can
        # otherwise break the tie on long odd intervals. Retain zero scores.
        return (bad + good) // 2
    # The best split is next to the commit where the running weight reaches half:
    # just before it or just after it. Splits farther away on the same side are
    # never better, so they need no comparison. (Comparing them with a tolerance
    # made the search step commit by commit when one weight dwarfed the others.)
    left, middle = 0.0, good - 1
    for index in range(bad, good):
        left += weights[index]
        if 2 * left >= total:
            middle = index
            break
    if middle == bad:
        return bad + 1
    before = middle
    while before - 1 > bad and weights[before - 1] == 0:
        before -= 1  # Zero weights do not change the split; choose the earlier one.
    if middle == good - 1:
        return before
    # Splitting before `middle` is better exactly when at least as much weight lies
    # on its newer side as on its older side. Summing each side separately keeps
    # small weights; roundoff counts as a tie, which takes the earlier split.
    newer, older = math.fsum(weights[bad:middle]), math.fsum(weights[middle + 1:good])
    if newer >= older or math.isclose(newer, older, rel_tol=1e-12):
        return before
    return middle + 1


def search(commits, weights, is_bad):
    """Search a monotone candidate sequence using a real or simulated oracle.

    Assumes commits[0] is bad, an older good boundary exists beyond the list,
    and the introducing commit is in the candidates. Endpoint tests are excluded.
    is_bad(sha) must return a bool; errors and unknown outcomes must raise.
    Zero-weight candidates remain searchable; an all-zero active interval uses
    ordinary midpoint search without modifying weights.
    """
    if not commits or len(commits) != len(weights) or len(set(commits)) != len(commits):
        raise ValueError("commits must be nonempty, unique, and aligned with weights")
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("weights must be finite and nonnegative")
    bad, good, trace = 0, len(commits), []
    while good - bad > 1:
        pivot = select_pivot(weights, bad, good)
        outcome = is_bad(commits[pivot])
        if type(outcome) is not bool:
            raise ValueError("test outcome must be bool; do not treat unknown outcomes as passing")
        trace.append({"index": pivot, "sha": commits[pivot],
                      "outcome": "bad" if outcome else "good"})
        if outcome:
            bad = pivot
        else:
            good = pivot
    return {"found_commit": commits[bad], "test_count": len(trace), "trace": trace}


def resolve_commit(commits, identifier):
    if identifier in commits:
        return identifier
    matches = [sha for sha in commits if identifier and sha.startswith(identifier)]
    if len(matches) != 1:
        raise ValueError(f"BIC {identifier!r} is missing or ambiguous in the candidate set")
    return matches[0]


def simulate(commits, scores, bic, uniform_mix=0.0, *, weighting="direct"):
    """Keep the known answer inside this evaluation-only oracle."""
    bic = resolve_commit(commits, bic)
    index = {sha: i for i, sha in enumerate(commits)}
    target = index[bic]

    def is_bad(sha):
        return index[sha] <= target

    weighted = search(commits, make_weights(scores, uniform_mix, weighting=weighting), is_bad)
    standard = search(commits, [1.0] * len(commits), is_bad)
    return {
        "mode": "simulation",
        "candidate_count": len(commits),
        "bic": bic,
        "weighting": weighting,
        "uniform_mix": uniform_mix,
        "weighted": weighted,
        "standard": standard,
        "tests_saved": standard["test_count"] - weighted["test_count"],
        "assumptions": "Single monotone transition; BIC in candidates; endpoint tests excluded.",
    }
