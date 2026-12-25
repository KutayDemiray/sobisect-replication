"""Local, issue-conditioned excerpt selection for oversized System One requests."""

from collections import Counter
import json
import math
from pathlib import PurePosixPath
import re
from typing import NamedTuple

from .fonte_filter import file_sections

# A common envelope for the benchmark models, measured on the entire JSON body.
# Reserve the same model field width so the provider name cannot move a cutoff.
DEFAULT_REQUEST_BYTES = 18 * 1024
MODEL_BYTES = 64
POLICY_VERSION = "change-windows-v1"
GAP = "[... omitted ...]\n"
_WORD = re.compile(r"[A-Za-z][a-zA-Z0-9]*")
_CAMEL = re.compile(r"(?<![A-Z])[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+|[0-9]+")
_STOP = set("the and for with from are this that when which does not was has but can "
            "java org com public private static final void return new class import".split())


def json_bytes(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def _cost(text):
    # Payload of a JSON string, excluding its two surrounding quotes. Additive.
    return json_bytes(text) - 2


def _terms(text):
    for word in _WORD.findall(text):
        parts = _CAMEL.findall(word)
        if len(parts) > 1:
            parts.append(word)
        for part in parts:
            term = part.lower()
            if len(term) >= 3 and term not in _STOP:
                yield term


def _windows(lines):
    """Merge edits with two lines of context on each side, then split long runs."""
    spans = []
    for i, line in enumerate(lines):
        if not line.startswith(("+", "-")):
            continue
        start, end = max(0, i - 2), min(len(lines), i + 3)
        if spans and spans[-1][1] >= start:
            spans[-1][1] = end
        else:
            spans.append([start, end])
    for start, end in spans or [(0, len(lines))]:
        # A whole-file addition can itself be thousands of lines.
        while start < end:
            stop = min(start + 24, end)
            if stop < end:
                # Prefer a nearby blank line over cutting a method in two.
                for i in range(stop, start + 11, -1):
                    if not lines[i - 1].lstrip("+-").strip():
                        stop = i
                        break
            yield start, stop, "".join(lines[start:stop])
            start = stop


class _Window(NamedTuple):
    section: int
    start: int
    stop: int
    text: str
    frequencies: Counter
    length: int
    method_hit: bool


def _rank(sections, issue, methods):
    """BM25 over windows within this patch. No labels, corpus training or model calls."""
    query = set(_terms(issue["description"]))
    title = set(_terms(issue["title"]))
    query.update(title)
    windows, df = [], Counter()
    for index, (paths, _, body) in enumerate(sections):
        names = {name for path in paths for name in methods.get(path, ())}
        stems = " ".join(sorted({PurePosixPath(p).stem for p in paths}))
        for start, stop, text in _windows(body.splitlines(keepends=True)):
            terms = list(_terms(stems + "\n" + text))
            tf = Counter(term for term in terms if term in query)
            df.update(tf.keys())
            # A method name is a hint only in its own historical file. Include calls
            # as well as definitions, since a change can be at either site.
            method_hit = any(name in names for name in re.findall(r"\b(\w+)\s*\(", text))
            windows.append(_Window(index, start, stop, text, tf, len(terms), method_hit))

    n = len(windows)
    avg = max(1, sum(w.length for w in windows) / max(1, n))
    idf = {term: math.log(1 + (n - freq + .5) / (freq + .5)) for term, freq in df.items()}

    def score(window):
        # BM25 with k1=1.2, b=.75. A method hit is worth roughly one rare term.
        norm = 1.2 * (.25 + .75 * window.length / avg)
        relevance = sum(idf[t] * (2 if t in title else 1) * (2.2 * count) / (count + norm)
                        for t, count in window.frequencies.items())
        return relevance + (math.log1p(n) if window.method_hit else 0)

    # Stable sort breaks ties in original patch order.
    return sorted(windows, key=score, reverse=True)


def _prefix(text, budget):
    """Longest Unicode prefix fitting a JSON string payload."""
    lo, hi = 0, min(len(text), budget)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _cost(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def select_diff(diff, issue, methods, budget):
    """Pack ranked excerpts, charge each header once, then restore source order."""
    try:
        sections = list(file_sections(diff))
    except ValueError:
        # Custom JSON inputs may contain plain patch text without file headers.
        sections = [(set(), "", diff)]
    ranked = _rank(sections, issue, methods)
    chosen = {}
    remaining = budget
    gap_cost = _cost(GAP)
    for window in ranked:
        # Reserve a gap even if another window ultimately sits next to it.
        cost = _cost(window.text) + gap_cost
        if window.section not in chosen:
            cost += _cost(sections[window.section][1])
        if cost <= remaining:
            chosen.setdefault(window.section, []).append(window)
            remaining -= cost

    if not chosen:
        # Even a single generated line can be larger than the entire allowance.
        text = ranked[0].text if ranked else diff
        header = sections[ranked[0].section][1] if ranked else ""
        room = budget - _cost(header + "\n" + GAP)
        if room < 1:
            raise ValueError("Request budget cannot fit a diff excerpt and its file header")
        excerpt = _prefix(text, room)
        if not excerpt.strip():
            raise ValueError("Request budget cannot fit a nonempty diff excerpt")
        return header + excerpt + "\n" + GAP

    parts = []
    for index, picks in sorted(chosen.items()):
        parts.append(sections[index][1])
        previous = 0
        for window in sorted(picks, key=lambda w: w.start):
            if previous != window.start:
                parts.append(GAP)
            parts.append(window.text)
            previous = window.stop
    return "".join(parts)
