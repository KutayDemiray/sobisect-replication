"""Weighting rules shared by the review 2 analyses.

A rule is a product of factors, written as a tuple (scores, power, recency, title, other):
  scores ** power  *  (1/r if recency)  *  (1 + BM25 if title)  *  other scores
`power` may be "ln" (ln N), "rms" (N ** (x / RMS(x))) or "odds" (x / (1 - x)).
The conventions for zeros and one-candidate histories are those of final_scores.
"""

import math

import numpy as np

# name: (score source, power, recency, title match, second source)
RULES = {
    "standard": (None, 1, 0, 0, None), "recency": (None, 1, 1, 0, None),
    "bm25": (None, 1, 0, 1, None), "bm25_r": (None, 1, 1, 1, None),
    "fonte": ("fonte", 1, 0, 0, None), "fonte2": ("fonte", 2, 0, 0, None),
    "fonte3": ("fonte", 3, 0, 0, None), "fonte_r": ("fonte", 1, 1, 0, None),
    "fonte_cubic": ("fonte", 3, 1, 0, None), "fonte_ln": ("fonte", "ln", 1, 0, None),
    "fonte_rms": ("fonte", "rms", 1, 0, None), "fonte_t": ("fonte", 1, 0, 1, None),
    "fonte_bm25": ("fonte", 3, 1, 1, None), "control": ("fonte", 1, 1, 1, None),
    "jev": ("jev", 1, 0, 0, None), "jev2": ("jev", 2, 0, 0, None),
    "jev3": ("jev", 3, 0, 0, None), "jev_r": ("jev", 1, 1, 0, None),
    "jev_cubic": ("jev", 3, 1, 0, None), "jev_ln": ("jev", "ln", 1, 0, None),
    "jev_rms": ("jev", "rms", 1, 0, None), "jev_bm25": ("jev", 3, 1, 1, None),
    "jev_x_fonte": ("jev", 1, 0, 0, "fonte"),
    "jev_t": ("jev", 1, 0, 1, None), "jev_t_r": ("jev", 1, 1, 1, None),
    "jev_odds": ("jev", "odds", 0, 0, None), "jev_odds_r": ("jev", "odds", 1, 0, None),
}
for _r in ("", "_cubic", "_ln", "_rms", "_bm25", "_x_fonte", "_odds", "_odds_r"):
    RULES["clef" + _r] = ("clef", *RULES["jev" + _r][1:])
for _s in ("irfl", "bug2commit", "fblbert"):  # The shaping that Jev and Fonte get.
    RULES |= {_s: (_s, 1, 0, 0, None), f"{_s}_cubic": (_s, 3, 1, 0, None),
              f"{_s}_ln": (_s, "ln", 1, 0, None), f"{_s}_rms": (_s, "rms", 1, 0, None),
              f"{_s}_bm25": (_s, 3, 1, 1, None), f"{_s}_control": (_s, 1, 1, 1, None),
              f"{_s}_x_fonte": (_s, 1, 0, 0, "fonte"), f"jev_x_{_s}": ("jev", 1, 0, 0, _s)}
KERNEL_RULES = tuple(n for n in RULES if not any(
    s in n for s in ("irfl", "bug2commit", "fblbert")))


def log_power(x, power, n):
    with np.errstate(divide="ignore"):
        if power == "odds":
            x = np.clip(x, 0, 1 - 1e-6)
            return np.log(x) - np.log1p(-x)
        if power == "rms":
            scale = math.sqrt(float(np.mean(x ** 2)))
            return math.log(n) * (x / scale if scale > 0 else 0 * x)
        return (math.log(n) if power == "ln" else power) * np.log(x)


def weight(name, bug, rule=None):
    """Normalized weights. bug holds commits, scores, votes and match (final_scores)."""
    source, power, recency, title, other = rule or RULES[name]
    n = len(bug["commits"])
    if n == 1:
        return [1.0]
    values = lambda s: np.array(bug["votes"] if s == "fonte" else bug["scores"][s], float)
    lw = np.zeros(n)
    if source:
        lw = lw + log_power(values(source), power, n)
    if other:
        lw = lw + log_power(values(other), 1, n)
    if recency:
        lw = lw - np.log(np.arange(1, n + 1))
    if title:
        lw = lw + np.log1p(np.array(bug["match"], float))
    finite = np.isfinite(lw)
    if not finite.any():
        return [1.0 / n] * n
    w = np.where(finite, np.exp(np.where(finite, lw, 0) - lw[finite].max()), 0.0)
    return (w / w.sum()).tolist()
