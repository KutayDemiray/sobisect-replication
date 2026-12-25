"""Run from the project root with: python -m jevbisect --help."""

import argparse
import json
from pathlib import Path
import sys

from .bisection import WEIGHTINGS, simulate
from .data import load_dataset, prepare_fonte, read_json, write_json
from .git_diff import add_diff_arguments
from .questions import DEFAULT_MODEL, add_context_arguments
from .scoring import requests_for, score_dataset


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parser():
    cli = argparse.ArgumentParser(description="Score issue/commit pairs with Jev and simulate bisection.")
    commands = cli.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Import issue and commit text from local Fonte data")
    prepare.add_argument("--bug", required=True, help="For example Math-87b")
    prepare.add_argument("--fonte-root", type=Path, default=Path(__file__).resolve().parents[1] / "fonte")
    prepare.add_argument("--issue", type=Path, help="Override report with a JSON object: title, description")
    prepare.add_argument("--limit", type=positive_int, help="Keep only the N newest available commits")
    prepare.add_argument("--fonte-filter", action=argparse.BooleanOptionalAction, default=True,
                         help="Use Fonte candidates, style exclusions, and associated file diffs (default: on)")
    prepare.add_argument("--fonte-tool", choices=["git", "shovel"], default="git",
                         help="Fonte history/validation data to use (default: git)")
    add_diff_arguments(prepare)
    prepare.add_argument("--output", type=Path, required=True)
    for name, help_text in [
        ("preview", "Write exact API requests as JSONL without calling Jev"),
        ("score", "Call Jev for uncached commits and save scores in history order"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("input", type=Path, help="Prepared input JSON")
        command.add_argument("--model", default=DEFAULT_MODEL)
        add_context_arguments(command)
        command.add_argument("--max-diff-chars", type=positive_int,
                             help="Optional additional head/tail limit for the diff")
        command.add_argument("--output", type=Path, required=True)
        if name == "score":
            command.add_argument("--cache-dir", type=Path,
                                 default=Path(__file__).resolve().parents[1] / "reports" / "jevbisect" / "cache")
    simulation = commands.add_parser("simulate", help="Compare weighted and standard bisection using a known BIC")
    simulation.add_argument("scores", type=Path)
    simulation.add_argument("--bic", required=True, help="Known inducing SHA or a unique prefix; evaluation only")
    simulation.add_argument("--weighting", choices=WEIGHTINGS, default="direct",
                            help="Use raw scores, squared scores / sqrt(position), or cubed scores / position")
    simulation.add_argument("--uniform-mix", type=float, default=0.0,
                            help="Uniform fraction in [0,1] applied after weighting (default: 0)")
    simulation.add_argument("--output", type=Path, help="Optional simulation report JSON")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.command == "prepare":
            issue = read_json(args.issue) if args.issue else None
            dataset = prepare_fonte(args.fonte_root, args.bug, issue, args.limit,
                                    fonte_filter=args.fonte_filter, fonte_tool=args.fonte_tool,
                                    diff_source=args.diff_source, repos_dir=args.repos_dir,
                                    legacy_repos_dir=args.legacy_repos_dir)
            write_json(args.output, dataset)
            source = dataset["source"]
            print(f"Prepared {len(dataset['commits'])} commits in {args.output}")
            print(f"History: {source['history_count']}; available diffs: {source['available_diff_count']}; "
                  f"missing diffs: {len(source['missing_diff_commits'])}; omitted by limit: {source['omitted_by_limit']}")
            print(f"Candidates: {source['candidate_policy']}; Fonte filtering: {args.fonte_filter}")
            print(f"Diff source: {source.get('diff_policy', 'stored')}")
            if args.fonte_filter:
                details = source["fonte_filtering"]["commits"].values()
                original = sum(row["original_characters"] for row in details)
                filtered = sum(row["filtered_characters"] for row in details)
                print(f"Diff characters: {original:,} original -> {filtered:,} associated files")
            if issue is None:
                print("Using the stored report verbatim. It may disclose the culprit or fix; "
                      "use --issue for a reviewed symptom-only description.", file=sys.stderr)
        elif args.command in {"preview", "score"}:
            if args.input.resolve() == args.output.resolve():
                raise ValueError("input and output must be different files")
            dataset = load_dataset(args.input)
            if args.command == "preview":
                args.output.parent.mkdir(parents=True, exist_ok=True)
                count = truncated = max_bytes = 0
                with args.output.open("w", encoding="utf-8") as stream:
                    for commit, request, key in requests_for(dataset, args.model, args.max_diff_chars,
                                                             max_request_bytes=args.max_request_bytes,
                                                             question_version=args.question_version):
                        record = {"sha": commit["sha"], "request_hash": key, "request": request}
                        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                        count += 1
                        truncated += request["state"]["candidate"].get("diff_truncated", False)
                        max_bytes = max(max_bytes, len(json.dumps(request, ensure_ascii=False).encode("utf-8")))
                print(f"Prepared {count} requests in {args.output}; no API calls made.")
                print(f"Truncated diffs: {truncated}; largest request: {max_bytes:,} UTF-8 bytes "
                      "(byte size is not a token count).")
            else:
                def progress(done, total, row):
                    origin = "cache" if row["cache_hit"] else "Jev"
                    print(f"[{done}/{total}] {row['sha'][:12]} score={row['score']:.4f} ({origin})",
                          file=sys.stderr, flush=True)

                scores = score_dataset(dataset, args.cache_dir, args.model, args.max_diff_chars,
                                       progress=progress, max_request_bytes=args.max_request_bytes,
                                       question_version=args.question_version)
                write_json(args.output, scores)
                print(f"Saved scores to {args.output}: {json.dumps(scores['summary'])}")
        else:
            artifact = read_json(args.scores)
            if artifact.get("schema_version") != 1 or artifact.get("order") != "newest_first":
                raise ValueError("scores need schema_version: 1 and order: newest_first")
            rows = artifact["commits"]
            report = simulate([row["sha"] for row in rows], [row["score"] for row in rows],
                              args.bic, args.uniform_mix, weighting=args.weighting)
            report["score_source"] = artifact.get("score_source", "unspecified")
            if args.output:
                if args.scores.resolve() == args.output.resolve():
                    raise ValueError("scores and output must be different files")
                write_json(args.output, report)
            print(json.dumps(report, indent=2))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        cli.exit(1, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
