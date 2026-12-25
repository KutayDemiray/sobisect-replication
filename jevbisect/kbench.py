"""Read Live-kBench syzbot bugs and their developer-given BIC labels.

Each bug has a crash report (the failure) and, once fixed, the fix commit
message. Linux fixes name the bug-inducing commit with a ``Fixes:`` tag, which
becomes the label. Model inputs and labels are kept in separate fields:
``inputs`` holds only what exists before the fix; ``labels`` is for the
evaluation oracle and audits only.

Source: https://huggingface.co/datasets/live-kbench/live-kbench
"""

import argparse
import json
from pathlib import Path
import re
import sys

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "project_repos" / "kbench"
FIXES = re.compile(r"^[ \t]*Fixes:[ \t]*([0-9a-fA-F]{7,40})\b[ \t]*(?:\(\"(.*)\"\))?", re.M)


def tree_name(url):
    """Map syzbot tree URLs to ``owner/repo`` (e.g. ``torvalds/linux``, ``next/linux-next``)."""
    match = re.search(r"/git/([\w.\-]+/[\w.\-]+?)(?:\.git)?(?:/|$)", url or "")
    return match.group(1) if match else (url or None)


def parse_fixes(message):
    """Return ``[{"sha_prefix", "subject"}]`` for each Fixes: tag, in order, without repeats."""
    tags, seen = [], set()
    for prefix, subject in FIXES.findall(message or ""):
        prefix = prefix.lower()
        if prefix not in seen:
            seen.add(prefix)
            tags.append({"sha_prefix": prefix, "subject": subject or ""})
    return tags


def _rows_from_parquet(path):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise SystemExit("Reading parquet needs pyarrow. Export once with an environment that "
                         "has it: python -m jevbisect.kbench export") from exc
    files = sorted(Path(path).glob("bugs/*.parquet")) if Path(path).is_dir() else [Path(path)]
    if not files:
        raise ValueError(f"No bugs/*.parquet files under {path}")
    for file in files:
        yield from pq.read_table(file).to_pylist()


def slim(row, lkbench_ids=frozenset()):
    """Keep the fields we use. Drops reproducers and kernel configs."""
    data = json.loads(row["syzbotData"]) if isinstance(row.get("syzbotData"), str) else {}
    crashes = data.get("crashes") or []
    cause = data.get("causeCommit") or None
    fixes = data.get("fixCommits") or []
    return {
        "bug_id": row["bugId"],
        "inputs": {
            "title": row.get("title") or data.get("title") or "",
            "crash_report": row.get("syzbotCrashReport") or "",
            "crash_commit": crashes[0].get("kernelSourceCommit") if crashes else None,
            "crash_tree": tree_name(crashes[0].get("kernelSourceGit")) if crashes else None,
            "crash_commits": [{"tree": c.get("kernelSourceGit"),
                               "commit": c.get("kernelSourceCommit")} for c in crashes],
            "subsystems": data.get("subsystems") or [],
            "reported_time": row.get("reportedTime"),
        },
        "labels": {
            "fixes": parse_fixes(data.get("patchMessage")),
            "fix_commits": [c.get("hashValue") for c in fixes],
            "fix_titles": [c.get("title") for c in fixes],
            "parent_of_fix": data.get("parentOfFixCommit"),
            "fix_message": data.get("patchMessage") or "",
            "patch_files": data.get("patchModifiedFiles") or [],
            "patch_functions": data.get("patchModifiedFunctions") or [],
            "syzbot_cause": (cause.get("hashValue") or cause.get("hash")) if cause else None,
            "syzbot_cause_title": cause.get("title") if cause else None,
        },
        "status": row.get("status"),
        "lkbench_2512": row["bugId"] in lkbench_ids,
    }


def export(parquet_dir, output):
    """Write one slim JSON object per bug. Needs pyarrow, only once."""
    import pyarrow.parquet as pq
    ids = set()
    for file in Path(parquet_dir).glob("datasets/*.parquet"):
        for entry in pq.read_table(file).to_pylist():
            if entry.get("datasetName") == "lkbench-2512":
                ids = set(json.loads(entry["bugIds"]))
    count = 0
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for row in _rows_from_parquet(parquet_dir):
            stream.write(json.dumps(slim(row, frozenset(ids)), ensure_ascii=False) + "\n")
            count += 1
    return count


def load(path=DEFAULT_DIR / "bugs.jsonl"):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def select(bugs, *, single_fixes=True):
    """Fixed bugs with a crash report and Fixes: tags (exactly one by default)."""
    chosen = []
    for bug in bugs:
        tags = bug["labels"]["fixes"]
        if bug["status"] != "fixed" or not bug["inputs"]["crash_report"] or not tags:
            continue
        if single_fixes and len(tags) != 1:
            continue
        chosen.append(bug)
    return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="Convert the parquet download to slim JSONL (needs pyarrow)")
    exp.add_argument("--parquet-dir", type=Path, default=DEFAULT_DIR)
    exp.add_argument("--output", type=Path, default=DEFAULT_DIR / "bugs.jsonl")
    summ = sub.add_parser("summary", help="Count bugs and labels in the JSONL export")
    summ.add_argument("--input", type=Path, default=DEFAULT_DIR / "bugs.jsonl")
    args = parser.parse_args(argv)
    if args.command == "export":
        print(f"wrote {export(args.parquet_dir, args.output)} bugs to {args.output}")
        return 0
    bugs = load(args.input)
    fixed = [b for b in bugs if b["status"] == "fixed"]
    tagged = select(bugs, single_fixes=False)
    single = select(bugs)
    trees = {}
    for bug in single:
        trees[bug["inputs"]["crash_tree"]] = trees.get(bug["inputs"]["crash_tree"], 0) + 1
    cause = [b for b in single if b["labels"]["syzbot_cause"]]
    agree = [b for b in cause if b["labels"]["syzbot_cause"].startswith(
        b["labels"]["fixes"][0]["sha_prefix"])]
    json.dump({"bugs": len(bugs), "fixed": len(fixed), "with_fixes_tag": len(tagged),
               "single_fixes_tag": len(single),
               "single_by_crash_tree": dict(sorted(trees.items(), key=lambda kv: -kv[1])),
               "single_with_syzbot_cause": len(cause), "syzbot_cause_agrees": len(agree),
               "single_in_lkbench_2512": sum(b["lkbench_2512"] for b in single)},
              sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
