"""Reuse Fonte's collected history and AST validation without reading BIC labels."""

import ast
import csv
from pathlib import Path
import re
import shlex


def load_selection(fault_dir, history, tool="git", stage2=True):
    """Return historical paths, style-only commits and file-local method hints."""
    if tool not in {"git", "shovel"}:
        raise ValueError("fonte_tool must be git or shovel")
    import pandas as pd

    directory = Path(fault_dir) / tool
    frame = pd.read_pickle(directory / "commits.pkl")
    required = {"commit_hash", "before_src_path", "after_src_path"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Fonte commits.pkl needs columns: {sorted(required)}")
    resolved = {}

    def resolve(value):
        identifier = str(value)
        if identifier not in resolved:
            matches = [sha for sha in history if sha.startswith(identifier)]
            if not identifier or len(matches) != 1:
                raise ValueError(f"Missing or ambiguous Fonte commit identifier: {identifier!r}")
            resolved[identifier] = matches[0]
        return resolved[identifier]

    paths, methods = {}, {}
    for row in frame.itertuples(index=False):
        sha = resolve(row.commit_hash)
        associated = paths.setdefault(sha, set())
        method = getattr(row, "method_name", None)
        for path in (row.before_src_path, row.after_src_path):
            if isinstance(path, str) and path and path != "/dev/null":
                associated.add(path)
                # Line numbers describe the failing revision, not necessarily this patch.
                if isinstance(method, str) and method.isidentifier():
                    methods.setdefault(sha, {}).setdefault(path, set()).add(method)
    if not paths or any(not value for value in paths.values()):
        raise ValueError("Fonte history has no associated file paths for a candidate")

    unchanged = {}
    if stage2:
        with (directory / "validation.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                if len(row) != 3 or row[2] not in {"C", "U", "N", "E"}:
                    raise ValueError(f"Invalid Fonte AST validation row: {row!r}")
                sha = resolve(row[0])
                # Match Fonte: exclude only when every reported file is U.
                unchanged[sha] = unchanged.get(sha, True) and row[2] == "U"
    excluded = {sha for sha, same in unchanged.items() if same}
    return paths, excluded, methods


def _unquote(value):
    if value.startswith('"'):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            raise ValueError(f"Invalid quoted diff path: {value!r}") from None
    return value


def _path(header):
    value = _unquote(header.split("\t", 1)[0])
    if value == "/dev/null":
        return None
    if not isinstance(value, str) or not value.startswith(("a/", "b/")):
        raise ValueError(f"Expected a/ or b/ in diff path: {value!r}")
    return value[2:]


_HEADERS = re.compile(r'^--- ([^\r\n]+)\r?\n\+\+\+ ([^\r\n]+)(?:\r?\n|$)', re.MULTILINE)
_GIT = re.compile(r'^diff --git .+$', re.MULTILINE)
_RENAME = re.compile(r'^rename from (.+)\nrename to (.+)$', re.MULTILINE)
_SAME_PATH = re.compile(r'^diff --git a/(.+) b/\1$')


def file_sections(diff):
    """Yield paths, patch header and body, even when @@ coordinates are absent."""
    git_headers = list(_GIT.finditer(diff))
    starts = git_headers or list(_HEADERS.finditer(diff))
    if not starts or diff[:starts[0].start()].strip():
        raise ValueError("Cannot identify file sections in the diff")
    for index, start in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(diff)
        section = diff[start.start():end]
        headers = _HEADERS.search(section)
        if headers:
            names = {_path(headers.group(1)), _path(headers.group(2))}
        elif move := _RENAME.search(section):
            # Exact moves have no ---/+++ headers. Git leaves spaces unquoted.
            names = {_unquote(path) for path in move.groups()}
        elif same := _SAME_PATH.match(start.group()):
            names = {same.group(1)}
        else:
            # Git rename-only and binary sections need not have ---/+++ headers.
            tokens = shlex.split(start.group())
            if len(tokens) != 4:
                raise ValueError(f"Cannot parse diff file header: {start.group()!r}")
            names = {_path(tokens[2]), _path(tokens[3])}
        names.discard(None)
        split = headers.end() if headers else len(section)
        yield names, section[:split], section[split:]


def filter_diff(diff, associated_paths):
    """Keep complete associated file sections, matching both sides of renames."""
    kept, matched = [], set()
    count = 0
    for names, header, body in file_sections(diff):
        count += 1
        if names & associated_paths:
            kept.append(header + body)
            matched.update(names & associated_paths)
    if not kept:
        raise ValueError("No diff sections match this commit's Fonte-associated files")
    # Preserve identical evidence (and its existing cache key) when nothing is removed.
    filtered = diff if len(kept) == count else "".join(kept)
    return filtered, {
        "original_characters": len(diff), "filtered_characters": len(filtered),
        "original_file_sections": count, "kept_file_sections": len(kept),
        "associated_paths": sorted(associated_paths), "matched_paths": sorted(matched),
    }
