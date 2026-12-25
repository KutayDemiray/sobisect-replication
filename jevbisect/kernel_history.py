"""Candidate commits from the histories of stack-trace functions (Fonte analog).

Fonte takes the methods covered by the failing test and collects every commit
that touched them. Here the "covered" functions are the suspicious functions
from the crash report (see ``stacktrace``). For each one we find its line range
at the crash commit, using the reported line, and run ``git log -L`` over that
range. Nothing here reads the fix or the BIC label.

Scores follow Fonte's voting: score(c) = sum over functions f touched by c of
vote(f) * (1 - decay) ** depth(c, f), with depth 0 for the newest commit in f's
history. vote(f) is the stack score, or 1 for every function (Fonte alpha = 0).
"""

import json
from pathlib import Path
import re
import subprocess
import time

from . import stacktrace
from .data import write_json
from .git_diff import _git

# v2: match names at column 0 (v1 missed kernel-style headers).
# v3: no merge commits; function end by brace matching; no guessed range when the
#     reported line is not inside a matching definition.
POLICY = "stackfunc-v3"
DEFAULT_TOP = 20
DEFAULT_DECAY = 0.1
HEX40 = re.compile(r"^[0-9a-f]{40}$")
FUNC_END = re.compile(r"^}\s*(?:/[/*].*)?$")  # A lone column-0 brace; not "};" initializers.


def resolve(repo, rev):
    """Full commit ID, or None when the object is missing locally."""
    try:
        out = _git(repo, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}")
    except ValueError:
        return None
    sha = out.decode().strip()
    return sha if HEX40.match(sha) else None


def resolve_fixes_tag(repo, tag):
    """Resolve a ``Fixes:`` prefix. Use the quoted subject to break ambiguity."""
    sha = resolve(repo, tag["sha_prefix"])
    if sha:
        return sha, "prefix"
    try:
        out = _git(repo, "rev-parse", f"--disambiguate={tag['sha_prefix']}").decode().split()
    except ValueError:
        out = []
    commits = [c for c in out if _git(repo, "cat-file", "-t", c).strip() == b"commit"]
    if tag.get("subject"):
        matches = [c for c in commits if subject(repo, c) == tag["subject"]]
        if len(matches) == 1:
            return matches[0], "subject"
    return None, f"unresolved ({len(commits)} commit matches)"


def subject(repo, sha):
    return _git(repo, "log", "-1", "--format=%s", sha).decode(errors="replace").strip()


def _run(repo, *args, timeout=None):
    """Like git_diff._git (same Git dir pinning), but returns the exit code."""
    git_dir = ".git" if (Path(repo) / ".git").exists() else "."
    proc = subprocess.run(["git", "--no-replace-objects", "-C", str(repo), "--git-dir", git_dir,
                           "-c", "core.quotePath=false", *args],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr.decode(errors="replace").strip()


def is_ancestor(repo, ancestor, descendant):
    code, _, err = _run(repo, "merge-base", "--is-ancestor", ancestor, descendant)
    if code not in (0, 1):
        raise ValueError(f"merge-base failed for {ancestor} {descendant}: {err}")
    return code == 0


def fix_in_anchor(repo, bug, anchor):
    """Label validity: True when a fix commit is already contained in the crash commit."""
    for fix in bug["labels"]["fix_commits"]:
        sha = resolve(repo, fix or "")
        if sha and is_ancestor(repo, sha, anchor):
            return True
    return False


def show_file(repo, commit, path):
    try:
        return _git(repo, "show", f"{commit}:{path}").decode("utf-8", errors="replace")
    except ValueError:
        return None


def _is_definition(lines, index):
    """A header line whose text reaches '{' before ';' (not a prototype or call)."""
    tail = "\n".join(lines[index:index + 12])
    brace, semi = tail.find("{"), tail.find(";")
    return brace >= 0 and (semi < 0 or brace < semi)


def _body_end(lines, start):
    """Index of the line closing the first ``{`` block at or after ``start``, or None.

    Counts braces outside comments and string/char literals. Good enough for C;
    preprocessor branches that unbalance braces can still mislead it.
    """
    depth, opened, in_block = 0, False, False
    for i in range(start, len(lines)):
        text, j, quote = lines[i], 0, None
        while j < len(text):
            pair = text[j:j + 2]
            if in_block:
                if pair == "*/":
                    in_block, j = False, j + 2
                    continue
            elif quote:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == quote:
                    quote = None
            elif pair == "/*":
                in_block, j = True, j + 2
                continue
            elif pair == "//":
                break
            elif text[j] in "\"'":
                quote = text[j]
            elif text[j] == "{":
                depth, opened = depth + 1, True
            elif text[j] == "}":
                depth -= 1
                if opened and depth == 0:
                    return i
            j += 1
    return None


def function_range(text, func, line):
    """1-based inclusive (start, end) of ``func`` containing ``line``, or None.

    Search upward from the reported line for a header naming ``func`` (name at
    column 0, or after a return type that starts at column 0), then match its
    braces. When the line is known, the range must contain it; otherwise return
    None rather than guess. Only an unknown line (-1, or outside the file) falls
    back to the first definition in the file.
    """
    lines = text.splitlines()
    header = re.compile(r"^(?:[A-Za-z_].*[\s*(])?" + re.escape(func) + r"\s*\(")
    known = 1 <= line <= len(lines)
    if known:
        for i in range(line - 1, -1, -1):
            if header.match(lines[i]) and _is_definition(lines, i):
                end = _body_end(lines, i)
                return (i + 1, end + 1) if end is not None and end >= line - 1 else None
            if i < line - 1 and FUNC_END.match(lines[i]):
                return None  # Left the enclosing function without finding its header.
        return None
    start = next((i for i, text_line in enumerate(lines)
                  if header.match(text_line) and _is_definition(lines, i)), None)
    end = _body_end(lines, start) if start is not None else None
    return (start + 1, end + 1) if end is not None else None


def function_history(repo, anchor, path, start, end, timeout=300):
    """Non-merge commits touching lines start..end of path at anchor, newest first.

    Merges are excluded: their first-parent diff repeats a whole branch,
    including the BIC's own change.
    """
    code, out, err = _run(repo, "log", "--no-merges", "--format=%H", "--no-patch",
                          f"-L{start},{end}:{path}", anchor, timeout=timeout)
    if code:
        raise ValueError(err[:300])
    return [x for x in out.decode().split() if HEX40.match(x)]


def file_history(repo, anchor, path, limit=None):
    args = ["log", "--format=%H"] + ([f"-n{limit}"] if limit else []) + [anchor, "--", path]
    return [x for x in _git(repo, *args).decode().split() if HEX40.match(x)]


def collect(repo, anchor, functions, top=DEFAULT_TOP, timeout=300):
    """Histories for the ``top`` highest-scored stack functions at ``anchor``."""
    records, files = [], {}
    for item in functions[:top]:
        record = dict(item, range=None, history=None, error=None, seconds=None)
        began = time.monotonic()
        text = files.get(item["file"])
        if item["file"] not in files:
            text = files[item["file"]] = show_file(repo, anchor, item["file"])
        if text is None:
            record["error"] = "file missing at anchor"
        else:
            span = function_range(text, item["func"], item["line"])
            if span is None:
                record["error"] = "function not found"
            else:
                record["range"] = list(span)
                try:
                    record["history"] = function_history(repo, anchor, item["file"], *span,
                                                         timeout=timeout)
                except (ValueError, subprocess.TimeoutExpired) as exc:
                    record["error"] = f"git log -L failed: {exc}"[:300]
                    record["transient"] = True  # Retried on the next run; never cached.
        record["seconds"] = round(time.monotonic() - began, 3)
        records.append(record)
    return records


def bug_history(bug, repo, top=DEFAULT_TOP, cache_dir=None, refresh=False):
    """Label-free: anchor, ranked stack functions and their histories (cached as JSON).

    A cache built with a larger ``top`` serves smaller ones (the first records
    are the same). Results with transient git errors are not cached.
    """
    path = Path(cache_dir) / f"{bug['bug_id']}.json" if cache_dir else None
    policy = [stacktrace.POLICY, POLICY]
    if path and path.exists() and not refresh:
        try:
            cached = json.loads(path.read_text())
        except json.JSONDecodeError:
            cached = {}
        if cached.get("policy") == policy and cached.get("top", -1) >= top:
            return dict(cached, top=top, records=cached["records"][:top])
    anchor = resolve(repo, bug["inputs"]["crash_commit"] or "")
    ranked = stacktrace.suspicious_functions(bug["inputs"]["crash_report"])
    records = collect(repo, anchor, ranked["functions"], top=top) if anchor else []
    result = {"policy": policy, "top": top, "bug_id": bug["bug_id"], "anchor": anchor,
              "functions_found": len(ranked["functions"]),
              "frame_count": ranked["frame_count"], "records": records}
    if path and not any(r.get("transient") for r in records):
        write_json(path, result)
    return result


def fonte_scores(records, decay=DEFAULT_DECAY, uniform_votes=False):
    """Fonte-style votes per commit from per-function histories."""
    scores = {}
    for record in records:
        vote = 1.0 if uniform_votes else record["score"]
        for depth, sha in enumerate(record.get("history") or []):
            scores[sha] = scores.get(sha, 0.0) + vote * (1 - decay) ** depth
    return scores


def order_newest_first(repo, commits):
    """Order a commit set by committer date, newest first (ties by ID)."""
    if not commits:
        return []
    out = _git(repo, "show", "-s", "--format=%H %ct", *sorted(commits)).decode().split("\n")
    dated = [line.split() for line in out if line.strip()]
    return [sha for sha, _ in sorted(dated, key=lambda item: (-int(item[1]), item[0]))]


def descendants_of(repo, ancestor, anchor):
    """Commits on ancestry paths ancestor..anchor (all are descendants of ancestor)."""
    out = _git(repo, "rev-list", "--ancestry-path", f"{ancestor}..{anchor}").decode().split()
    return set(out) | {ancestor}
