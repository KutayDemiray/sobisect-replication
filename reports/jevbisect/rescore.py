"""Two checks that need new Jev answers (review 2, items 33 and 37). Offline unless --run-jev.

repeat    Score every candidate of 40 seeded Defects4J bugs three more times with the same
          request, then compare the scores and the simulated test counts.
no_bonus  Rebuild the shortened Defects4J diffs without the bonus for method names that
          come from coverage, score the requests that change, and replay all 206 bugs.

    python -m reports.jevbisect.rescore                              # size and cost only
    python -m reports.jevbisect.rescore --run-jev --max-cost-usd 2   # paid
"""

import argparse
import json
import random
from pathlib import Path
import statistics as st

from jevbisect.benchmark import run_budgeted_tasks
from jevbisect.bisection import search
from jevbisect.data import read_json, write_json
from jevbisect.kbench_pilot import paired
from jevbisect.questions import QUESTION_ID, make_request
from jevbisect.scoring import request_key
from reports.jevbisect.final_scores import D4J, MAX_REQUEST_BYTES, ROOT, VERSION, load_d4j
from reports.jevbisect.review_rules import weight

OUT = ROOT / "reports/review_analyses/rescore"
SEED, BUGS, REPEATS, PRICE = 20261222, 40, 3, .042
RULES = ("jev", "jev_cubic", "jev_bm25", "jev_x_fonte")


def plan():
    """{task key: (bug, (output path, request))} and the no-bonus request hash per candidate."""
    names = sorted(p.name for p in (D4J / "bugs").iterdir())
    sample = sorted(random.Random(SEED).sample(names, BUGS))
    tasks, changed = {}, {}
    for bug in names:
        folder = D4J / "bugs" / bug
        saved = [json.loads(line) for line in (folder / "requests.jsonl").open()]
        if bug in sample:
            for row in saved:
                for n in range(REPEATS):
                    path = OUT / f"repeat{n}" / f"{row['request_hash']}.json"
                    tasks[f"repeat{n}/{row['request_hash']}"] = bug, (path, row["request"])
        dataset = json.loads((folder / "input.json").read_text())
        for commit, row in zip(dataset["commits"], saved, strict=True):
            if not row["request"]["state"]["candidate"].get("diff_truncated"):
                continue
            request = make_request(dataset["issue"], commit, max_request_bytes=MAX_REQUEST_BYTES,
                                   question_version=VERSION, methods_by_path=None)
            key = request_key(request, question_version=VERSION)
            if key != row["request_hash"]:
                changed[bug, commit["sha"]] = key
                tasks[f"no_bonus/{key}"] = bug, (OUT / "no_bonus" / f"{key}.json", request)
    return sample, tasks, changed


def submit(key, payload, client):
    from typesafe_sdk import Noul
    path, request = payload
    answer = client.system_one(model=request["model"], state=request["state"],
                               questions={QUESTION_ID: Noul(**request["questions"][QUESTION_ID])})
    write_json(path, {"score": answer.nouls[QUESTION_ID].noul, "request": request})


def summarize(sample, changed):
    bugs = {b["bug"]: b for b in load_d4j()[0]}
    hashes = {name: [c["request_hash"] for c in json.loads(
        (D4J / "bugs" / name / "jev_scores.json").read_text())["commits"]] for name in bugs}

    def tests(bug, scores, rule):
        b = dict(bug, scores={"jev": scores})
        bad = dict(zip(b["commits"], b["bad"]))
        return search(b["commits"], weight(rule, b), lambda sha: bad[sha])["test_count"]

    spread, rows = [], []
    for name in sample:
        bug = bugs[name]
        runs = [bug["scores"]["jev"]] + [[read_json(OUT / f"repeat{n}" / f"{h}.json")["score"]
                                          for h in hashes[name]] for n in range(REPEATS)]
        spread += [max(v) - min(v) for v in zip(*runs)]
        rows.append({rule: [tests(bug, run, rule) for run in runs] for rule in RULES})
    repeat = {"bugs": len(rows), "candidates": len(spread), "runs": REPEATS + 1,
              "identical_share": sum(s == 0 for s in spread) / len(spread),
              "mean_range": st.fmean(spread), "max_range": max(spread),
              "tests": {rule: {"totals": [sum(r[rule][i] for r in rows) for i in range(REPEATS + 1)],
                               "bugs_that_change": sum(len(set(r[rule])) > 1 for r in rows)}
                        for rule in RULES}}
    rows, delta = [], []
    for name, bug in bugs.items():
        scores = list(bug["scores"]["jev"])
        for i, sha in enumerate(bug["commits"]):
            if (name, sha) in changed:
                new = read_json(OUT / "no_bonus" / f"{changed[name, sha]}.json")["score"]
                delta.append(abs(new - scores[i]))
                scores[i] = new
        row = {}
        for rule in RULES:
            row[f"tests_{rule}"] = tests(bug, bug["scores"]["jev"], rule)
            row[f"tests_{rule}_no_bonus"] = tests(bug, scores, rule)
        rows.append(row)
    no_bonus = {"rescored": len(delta), "mean_abs_change": st.fmean(delta), "max_change": max(delta),
                "tests": {rule: {"with": sum(r[f"tests_{rule}"] for r in rows),
                                 "without": sum(r[f"tests_{rule}_no_bonus"] for r in rows),
                                 "paired": paired(rows, rule, f"{rule}_no_bonus")} for rule in RULES}}
    write_json(OUT / "summary.json", {"repeat": repeat, "no_bonus": no_bonus})
    print(json.dumps({"repeat": repeat, "no_bonus": no_bonus}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-jev", action="store_true")
    parser.add_argument("--max-cost-usd", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output_dir, args.model = Path(OUT), "jev-1.14.0"
    sample, tasks, changed = plan()
    size = lambda prefix: sum(len(json.dumps(r, ensure_ascii=False).encode())
                              for k, (_, (_, r)) in tasks.items() if k.startswith(prefix))
    for prefix in ("repeat", "no_bonus"):
        # 2.4 bytes per token is a cautious ratio; the kernel runs measured 2.57.
        print(f"{prefix}: {sum(k.startswith(prefix) for k in tasks)} requests, about "
              f"${size(prefix) / 2.4 * PRICE / 1e6:.2f}")
    todo = {k: v for k, v in tasks.items() if not v[1][0].exists()}
    if args.run_jev and todo:
        OUT.mkdir(parents=True, exist_ok=True)
        run_budgeted_tasks(args, todo, submit)
        todo = {k: v for k, v in tasks.items() if not v[1][0].exists()}
    if todo:
        print(f"{len(todo)} answers missing; no summary written")
    else:
        summarize(sample, changed)


if __name__ == "__main__":
    main()
