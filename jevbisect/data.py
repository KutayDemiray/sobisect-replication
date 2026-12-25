"""Plain JSON input and an adapter for the local Fonte commit-text dataset."""

import json
import os
from pathlib import Path
import re
import tempfile

from .git_diff import DEFAULT_REPOS, diff_policy, parent_diff, repository


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    """Replace a JSON artifact atomically so interrupted runs stay readable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_issue(issue):
    if not isinstance(issue, dict):
        raise ValueError("issue must be an object with title and description")
    result = {key: issue.get(key, "") for key in ("title", "description")}
    if any(not isinstance(value, str) for value in result.values()):
        raise ValueError("issue title and description must be strings")
    if not any(value.strip() for value in result.values()):
        raise ValueError("issue title or description must contain text")
    return result


def validate_dataset(dataset):
    if not isinstance(dataset, dict) or dataset.get("schema_version") != 1:
        raise ValueError("input must have schema_version: 1")
    if dataset.get("order") != "newest_first":
        raise ValueError("input commits must explicitly declare order: newest_first")
    issue = validate_issue(dataset.get("issue"))
    commits = dataset.get("commits")
    if not isinstance(commits, list) or not commits:
        raise ValueError("input needs a nonempty commits list")
    cleaned, seen = [], set()
    for commit in commits:
        if not isinstance(commit, dict):
            raise ValueError("each commit must be an object")
        for key in ("sha", "message", "diff"):
            if not isinstance(commit.get(key), str):
                raise ValueError(f"each commit needs a string {key}")
        sha = commit["sha"]
        if not sha or any(char.isspace() for char in sha) or sha in seen:
            raise ValueError(f"empty, duplicate, or invalid commit identifier: {sha!r}")
        seen.add(sha)
        cleaned.append({key: commit[key] for key in ("sha", "message", "diff")})
    return {
        "schema_version": 1,
        "order": "newest_first",
        "issue": issue,
        "commits": cleaned,
        "source": dataset.get("source", {}),
    }


def load_dataset(path):
    return validate_dataset(read_json(path))


def read_prepared(path, manifest):
    """Reject a stale input file before a benchmark can score it or replay its results."""
    dataset = read_json(path)
    if dataset.get("source", {}).get("diff_policy") != manifest.get("diff_policy"):
        raise ValueError(f"{path} and benchmark manifest have different diff policies")
    return dataset


def prepare_fonte(fonte_root, bug, issue=None, limit=None, *, fonte_filter=True,
                  fonte_tool="git", fonte_stage2=True, diff_source="git",
                  repos_dir=DEFAULT_REPOS, legacy_repos_dir=None):
    """Use Fonte's candidate order, report and messages, with Git parent patches by default.

    File filtering and the diff source are independent. Set diff_source="stored"
    to reproduce the original inputs without local Git repositories.
    """
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*-[0-9]+b", bug):
        raise ValueError("bug must look like Math-87b")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    policy_id = diff_policy(diff_source)
    repo = repository(bug.split("-")[0], repos_dir, legacy_repos_dir) if policy_id else None
    root = Path(fonte_root) / "data" / "Defects4J"
    baseline = root / "baseline" / bug
    history = (root / "core" / bug / "commits.log").read_text().splitlines()
    history = [sha.strip() for sha in history if sha.strip()]
    if not history or len(history) != len(set(history)):
        raise ValueError("commits.log must contain a nonempty, unique history")
    issue_source = "override" if issue is not None else "stored_fonte_report"
    if issue is None:
        issue = {
            "title": (baseline / "br_short.txt").read_text(encoding="utf-8").strip(),
            "description": (baseline / "br_long.txt").read_text(encoding="utf-8").strip(),
        }

    # Stored files can be fragments of the same commit; one candidate per SHA.
    by_sha = {}
    for path in sorted((baseline / "commits").glob("*.json")):
        record = read_json(path)
        sha, message = record["sha"], record["log"]
        if not isinstance(sha, str) or not isinstance(message, str):
            raise ValueError(f"invalid commit-text record: {path}")
        if sha not in by_sha:
            by_sha[sha] = {"sha": sha, "message": message, "diffs": []}
        if message != by_sha[sha]["message"]:
            raise ValueError(f"conflicting messages for commit {sha}")
        if repo is None:
            diff = record.get("commit")
            if not isinstance(diff, str):
                raise ValueError(f"invalid stored patch: {path}")
            if diff not in by_sha[sha]["diffs"]:
                by_sha[sha]["diffs"].append(diff)
    available = [sha for sha in history if sha in by_sha]
    filtering = {"enabled": fonte_filter}
    pool = available
    policy = "all_available_diffs"
    if fonte_filter:
        from .fonte_filter import filter_diff, load_selection

        paths, excluded, methods = load_selection(root / "core" / bug, history, fonte_tool, fonte_stage2)
        pool = [sha for sha in history if sha in paths and sha not in excluded]
        missing = [sha for sha in pool if sha not in by_sha]
        if missing:
            field = "stored diffs" if repo is None else "stored commit messages"
            raise ValueError(f"{len(missing)} Fonte candidates lack {field}: {missing}. "
                             "Cannot silently remove them from the filtered candidate set.")
        policy = "Fonte C_BIC" if fonte_stage2 else "Fonte C_susp"
        filtering.update(tool=fonte_tool, stage2=fonte_stage2, scope="associated_files",
                         suspicious_count=len(paths), candidate_count=len(pool),
                         excluded_style_commits=[sha for sha in history if sha in paths and sha in excluded],
                         commits={})
    selected = pool if limit is None else pool[:limit]
    commits = []
    parents = {}
    for sha in selected:
        if repo is None:
            diff = "\n\n".join(by_sha[sha]["diffs"])
        else:
            # The same SHA can have different associated paths for different bugs.
            parents[sha], diff = parent_diff(repo, sha)
        if fonte_filter:
            try:
                diff, details = filter_diff(diff, paths[sha])
            except ValueError as exc:
                raise ValueError(f"Fonte diff filtering failed for {sha}: {exc}") from exc
            if sha in methods:
                details["methods_by_path"] = {
                    path: sorted(names) for path, names in sorted(methods[sha].items())
                }
            filtering["commits"][sha] = details
        commits.append({"sha": sha, "message": by_sha[sha]["message"], "diff": diff})
    return validate_dataset({
        "schema_version": 1,
        "order": "newest_first",
        "issue": issue,
        "commits": commits,
        "source": {
            "kind": "fonte_commit_text",
            **({"diff_policy": policy_id, "git_parents": parents} if repo is not None else {}),
            "bug": bug,
            "issue_source": issue_source,
            "history_count": len(history),
            "available_diff_count": len(available),
            "missing_diff_commits": [sha for sha in history if sha not in by_sha],
            "candidate_policy": policy,
            "fonte_filtering": filtering,
            "omitted_by_limit": len(pool) - len(selected),
        },
    })
