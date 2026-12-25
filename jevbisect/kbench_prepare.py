"""Build JevBisect inputs (schema_version 1) for Live-kBench crashes.

The issue is the syzbot crash title and report. Candidates are the commits in
the ``git log -L`` histories of the top stack-trace functions at the crash
commit, newest first by committer date. Each diff keeps only the file sections
of the stack files that commit touched (the Fonte file filter analog).

No fix information enters the input: not the fix message, its files, the
``Fixes:`` label or syzbot's cause bisection. Labels go to a separate
``<input>.labels.json`` that only the evaluation reads.

    python -m jevbisect.kbench_prepare --bug <bug_id> --output reports/kbench/<id>/input.json
"""

import argparse
from functools import lru_cache
from pathlib import Path
import re
import sys

from . import kbench, kernel_history as kh, stacktrace
from .data import validate_dataset, write_json
from .fonte_filter import filter_diff
from .git_diff import _git, parent_diff

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = ROOT / "project_repos" / "linux.git"
DEFAULT_CACHE = ROOT / "project_repos" / "kbench" / "history"
# v2: description capped at ISSUE_MAX_BYTES so the diff keeps most of the request budget.
ISSUE_POLICY = "syzbot-crash-v2"
ISSUE_MAX_BYTES = 6000
TRUNCATION_MARK = "[... rest of crash report omitted ...]"
# Treewide commits can carry 10+ KB messages (e.g. full Coccinelle scripts). With a
# 6 KB issue that leaves no room for the diff, so long messages keep their start.
MESSAGE_MAX_BYTES = 4000
MESSAGE_MARK = "[... rest of commit message omitted ...]"

# Machine state that carries no meaning for a reader: registers, code bytes,
# hardware and taint lines, hex dumps and userspace RIP lines.
_DROP = re.compile(
    r"^\s*(?:R[A-Z0-9]{1,3}: [0-9a-f]{4}|RSP: |RIP: 0033:|Code: |FS: |CS: |CR2: |DR[0-7]: |"
    r"Hardware name:|Modules linked in:|CPU: \d+ UID:|<TASK>|</TASK>|<IRQ>|</IRQ>|"
    r"[0-9a-f]{2}(?: [0-9a-f]{2}){7,}|hex dump)"
)


def issue_from_crash(title, report, max_bytes=ISSUE_MAX_BYTES):
    """Title without syzbot's repeat counter; report trimmed of machine state.

    The description keeps whole lines up to ``max_bytes`` (UTF-8); the crash
    site and call trace come first, so the cut removes the least useful part.
    """
    lines = []
    for line in report.splitlines():
        if stacktrace.STOP.match(line):
            break
        if not _DROP.match(line):
            lines.append(line.rstrip())
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return {"title": re.sub(r"\s+\(\d+\)$", "", title.strip()),
            "description": cap_lines(text, max_bytes, TRUNCATION_MARK)}


def cap_lines(text, max_bytes, mark):
    """Keep whole leading lines within ``max_bytes`` (UTF-8), then ``mark``."""
    if len(text.encode("utf-8")) <= max_bytes:
        return text
    kept, size = [], len(mark.encode("utf-8")) + 1
    for line in text.split("\n"):
        size += len(line.encode("utf-8")) + 1
        if size > max_bytes:
            break
        kept.append(line)
    return "\n".join(kept + [mark])


def candidates(history):
    """Union of function histories; per commit, the stack files and functions it touched."""
    touched = {}
    for record in history["records"]:
        for sha in record.get("history") or []:
            touched.setdefault(sha, {}).setdefault(record["file"], set()).add(record["func"])
    return touched


_PLUS_PATH = re.compile(r"^\+\+\+ b/(.+)$", re.M)


@lru_cache(maxsize=1024)
def _line_log_paths(repo, anchor, path, start, end):
    """{commit: file path at that commit} from the ``git log -L`` patch itself.

    -L follows a range across renames and splits, which --follow can miss.
    """
    out = _git(repo, "log", "--no-merges", "--format=%x00%H", f"-L{start},{end}:{path}",
               anchor).decode("utf-8", errors="replace")
    paths = {}
    for block in out.split("\0")[1:]:
        sha, _, patch = block.partition("\n")
        found = _PLUS_PATH.findall(patch)
        if found:
            paths[sha.strip()] = found[0]
    return paths


def _filter_followed(repo, history, sha, diff, paths):
    """Filter by the file's old name when the function moved across a rename.

    Never fall back to the whole patch: the initial import (1da177e4c3f4)
    touches every file, which would mean a 200 MB request.
    """
    old = set()
    for record in history["records"]:
        if record["file"] in paths and sha in (record.get("history") or []):
            old.add(_line_log_paths(repo, history["anchor"], record["file"],
                                    *record["range"]).get(sha))
    old.discard(None)
    if not old:
        raise ValueError(f"{sha}: no diff section matches stack files {sorted(paths)}")
    diff, info = filter_diff(diff, old)
    info.update(filter_fallback="line-log path", stack_paths=sorted(paths))
    return diff, info


def message(repo, sha):
    return _git(repo, "log", "-1", "--format=%B", sha).decode("utf-8", errors="replace").strip()


def prepare(bug, repo=DEFAULT_REPO, cache_dir=DEFAULT_CACHE, top=kh.DEFAULT_TOP, limit=None):
    history = kh.bug_history(bug, repo, top, cache_dir)
    if not history["anchor"]:
        raise ValueError(f"crash commit {bug['inputs']['crash_commit']} is not in {repo}")
    touched = candidates(history)
    if not touched:
        raise ValueError("no stack function produced a history")
    order = kh.order_newest_first(repo, touched)
    selected = order if limit is None else order[:limit]
    commits, details, parents = [], {}, {}
    for sha in selected:
        parents[sha], diff = parent_diff(repo, sha)
        paths = set(touched[sha])
        try:
            diff, info = filter_diff(diff, paths)
        except ValueError:
            # git log -L follows a function across renames, so the old path can differ.
            diff, info = _filter_followed(repo, history, sha, diff, paths)
        info["methods_by_path"] = {p: sorted(f) for p, f in sorted(touched[sha].items())}
        details[sha] = info
        text = message(repo, sha)
        capped = cap_lines(text, MESSAGE_MAX_BYTES, MESSAGE_MARK)
        if capped != text:
            info["message_capped_from_bytes"] = len(text.encode("utf-8"))
        commits.append({"sha": sha, "message": capped, "diff": diff})
    dataset = {
        "schema_version": 1,
        "order": "newest_first",
        "issue": issue_from_crash(bug["inputs"]["title"], bug["inputs"]["crash_report"]),
        "commits": commits,
        "source": {
            "kind": "kbench_syzbot",
            "bug": bug["bug_id"],
            "issue_policy": ISSUE_POLICY,
            "message_max_bytes": MESSAGE_MAX_BYTES,
            "candidate_policy": f"{stacktrace.POLICY}+{kh.POLICY}",
            "top_functions": top,
            "anchor": history["anchor"],
            "crash_tree": bug["inputs"]["crash_tree"],
            "order_policy": "committer-date-newest-first",
            "diff_policy": "git-parent-renames-v1",
            "git_parents": parents,
            "candidate_count": len(order),
            "omitted_by_limit": len(order) - len(selected),
            "stack_functions": [{k: r[k] for k in ("func", "file", "score", "section", "tier",
                                                   "range", "error")}
                                for r in history["records"]],
            "fonte_filtering": {"enabled": True, "scope": "stack_function_files",
                                "commits": details},
            "stack_votes": kh.fonte_scores(history["records"]),
            "stack_votes_uniform": kh.fonte_scores(history["records"], uniform_votes=True),
        },
    }
    return validate_dataset(dataset)


def labels(bug, dataset, repo=DEFAULT_REPO):
    """Evaluation-only. Never sent to the model.

    ``bad`` lists the candidates that contain the BIC (the ancestry oracle for
    merge-heavy history). ``valid`` is False when the BIC is missing, not an
    ancestor of the crash commit, or the fix is already in the crash commit.
    """
    anchor = dataset["source"]["anchor"]
    bic, how = kh.resolve_fixes_tag(repo, bug["labels"]["fixes"][0])
    shas = [c["sha"] for c in dataset["commits"]]
    result = {"bug": bug["bug_id"], "bic": bic, "bic_resolution": how,
              "fixes_tag": bug["labels"]["fixes"][0], "syzbot_cause": bug["labels"]["syzbot_cause"],
              "fix_commits": bug["labels"]["fix_commits"],
              "fix_in_anchor": kh.fix_in_anchor(repo, bug, anchor)}
    ancestral = bool(bic) and kh.is_ancestor(repo, bic, anchor)
    descendants = kh.descendants_of(repo, bic, anchor) if ancestral else set()
    bad = [sha in descendants for sha in shas]
    index = shas.index(bic) if bic in shas else None
    result.update(bic_ancestor_of_anchor=ancestral, bic_in_candidates=index is not None,
                  bic_index=index, bad=bad,
                  monotone=index is not None and all(bad[:index + 1]) and not any(bad[index + 1:]),
                  valid=ancestral and not result["fix_in_anchor"])
    return result


def labels_path(input_path):
    """``input.json`` -> ``input.labels.json``, so several bugs can share a directory."""
    input_path = Path(input_path)
    return input_path.with_name(input_path.stem + ".labels.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bug", required=True, help="syzbot bug ID (Live-kBench bugId)")
    parser.add_argument("--bugs-file", type=Path, default=kbench.DEFAULT_DIR / "bugs.jsonl")
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--top", type=int, default=kh.DEFAULT_TOP)
    parser.add_argument("--limit", type=int, help="Newest N candidates only (can drop the BIC)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    bugs = {bug["bug_id"]: bug for bug in kbench.load(args.bugs_file)}
    if args.bug not in bugs:
        parser.error(f"unknown bug {args.bug}")
    dataset = prepare(bugs[args.bug], args.repo.resolve(), args.cache_dir, args.top, args.limit)
    write_json(args.output, dataset)
    write_json(labels_path(args.output), labels(bugs[args.bug], dataset, args.repo.resolve()))
    print(f"wrote {len(dataset['commits'])} candidates to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
