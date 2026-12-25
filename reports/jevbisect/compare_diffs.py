"""Replay matched 130-bug benchmarks offline, changing only the patch source."""

import argparse
import json
from pathlib import Path

import pandas as pd

from jevbisect.bisection import make_weights
from jevbisect.comparison import simulate_weights
from jevbisect.data import read_json, read_prepared
from jevbisect.fonte_filter import file_sections
from jevbisect.git_diff import GIT_POLICY
from jevbisect.ollama_scoring import model_slug
from jevbisect.paper import paired_effects
from jevbisect.questions import QUESTION_ID
from jevbisect.scoring import request_key
from .diff_explorer import write_explorer
from .evaluate import check, power_weights, replay
from .score_local import GIT_OUTPUT, MODELS, OUTPUT

HERE = Path(__file__).resolve().parent
OUT = HERE / "diff_comparison"
RUNS = {"stored": HERE / "benchmark_context", "git": HERE / "benchmark_git"}
RULES = {"direct": "direct", "squared": "squared-recency", "cubic": "cubic-recency"}


def settings():
    runs = {k: read_json(d / "manifest.json") for k, d in RUNS.items()}
    old, new = runs["stored"], runs["git"]
    check(old.get("diff_policy") is None and new["diff_policy"] == GIT_POLICY, "Unexpected patch policies")
    for field in ("model", "question_version", "uniform_mix", "max_diff_chars", "context_policy",
                  "fonte", "fonte_filtering", "issue_policy"):
        check(old[field] == new[field], f"Different {field} between runs")
    check(old["uniform_mix"] == 0 and old["context_policy"] is not None, "Expected matched excerpt policy")
    for m in runs.values():
        check(m["prepared_bugs"] == m["total_bugs"] == len(m["entries"]) == 130
              and m["candidate_requests"] == 13612, "Expected all 130 bugs")
    return runs


def local_results(name, kinds):
    original = read_json(OUTPUT / model_slug(name) / "model.json")
    scores = {}
    contexts = set()
    for kind in kinds:
        folder = (OUTPUT if kind == "stored" else GIT_OUTPUT) / model_slug(name)
        config = read_json(folder / "model.json")
        check(config["model"] == name and all(config[k] == original[k] for k in ("digest", "ollama", "workers")),
              f"Different local model or server for {kind}")
        runs = [json.loads(line)["loaded"] for line in (folder / "runs.jsonl").read_text().splitlines()]
        check(runs and all(r["digest"] == config["digest"] and r["name"] == name for r in runs),
              f"{kind} model digest mismatch")
        contexts.update(r["context_length"] for r in runs)
        records = {}
        with (folder / "scores.jsonl").open() as stream:
            for row in map(json.loads, stream):
                check(row["model"] == name and row["jev_hash"] not in records and row["tokens"] > 0,
                      f"{kind} invalid local score")
                records[row["jev_hash"]] = row
        check(len(records) == config["unique"], f"{kind} incomplete local run, {len(records)} scores")
        scores[kind] = records
    check(len(contexts) == 1, "Different context lengths across local runs")
    return scores


def visible_body(diff):
    """Compare file paths and shown code line by line, ignoring patch and hunk headers."""
    return [(paths, [s for s in text.splitlines() if not s.startswith(("@@ ", "\\ No newline"))])
            for paths, _, text in file_sections(diff)]


def observations(kind, manifest, bug, dataset, scored, local):
    """Match every score to its exact preview and recorded response, including shared requests."""
    folder = RUNS[kind] / "bugs" / bug
    commits = dataset["commits"]
    rows = [None] * len(commits)
    if scored and local is None:
        artifact = read_json(folder / "jev_scores.json")
        check(artifact["score_source"] == "jev" and artifact["model_requested"] == manifest["model"]
              and artifact["issue"] == dataset["issue"] and artifact["context_policy"] == manifest["context_policy"]
              and artifact["question_version"] == manifest["question_version"], f"{bug} score settings")
        rows = artifact["commits"]
    with (folder / "requests.jsonl").open() as stream:
        for commit, row, preview in zip(commits, rows, map(json.loads, stream), strict=True):
            req, key = preview["request"], preview["request_hash"]
            state = req["state"]
            shortened = state["candidate"].get("diff_truncated", False)
            check(key == request_key(req) and req["model"] == manifest["model"]
                  and preview["sha"] == commit["sha"] and state["issue"] == dataset["issue"]
                  and state["candidate"]["message"] == commit["message"]
                  and (shortened or state["candidate"]["diff"] == commit["diff"]), f"{bug} preview {key}")
            fields = {"key": key, "shortened": shortened, "bytes": len(json.dumps(req, ensure_ascii=False).encode())}
            if local is not None:
                record = local[key]
                actual = dict(req, model=record["model"])
                check(request_key(actual) == record["request_hash"], f"{bug} local request {key}")
                fields.update(score=record["score"], tokens=record["tokens"], seconds=record["elapsed"],
                              model_key=record["request_hash"], bytes=len(json.dumps(actual, ensure_ascii=False).encode()))
            elif scored:
                cached = read_json(HERE / "cache" / f"{key}.json")
                check(cached["status"] == "complete" and cached["request_hash"] == row["request_hash"] == key
                      and cached["request"] == req and row["sha"] == commit["sha"]
                      and row["diff_truncated"] == shortened, f"{bug} cache {key}")
                answer = cached["response"]
                check(answer["model"] == row["model"] == manifest["model"]
                      and row["score"] == answer["answers"][QUESTION_ID]["noul"]
                      and row["usage"]["input_tokens"] == answer["usage"]["input_tokens"],
                      f"{bug} response {key}")
                fields.update(score=row["score"], tokens=row["usage"]["input_tokens"],
                              seconds=cached["elapsed_seconds"], model_key=key)
            yield fields, req["questions"], state["candidate"]["diff"]


def analyze(preflight=False, local_model=None):
    manifests = settings()
    scored = ["stored"] if preflight else list(RUNS)
    folder = OUT / (model_slug(local_model) if local_model else "jev")
    local = local_results(local_model, scored) if local_model else {}
    frames = {}
    if not local_model:
        for kind in scored:
            frame = pd.read_csv(RUNS[kind] / "per_bug.csv").set_index("bug")
            check(frame.index.is_unique and frame.status.eq("complete").all(), f"Incomplete {kind} Jev run")
            frames[kind] = frame
    results, pairs, traces, sensitivity = [], [], [], []
    for old, new in zip(manifests["stored"]["entries"], manifests["git"]["entries"], strict=True):
        bug = old["bug"]
        for field in ("bug", "project", "bic", "candidate_count", "fonte_tests", "standard_tests"):
            check(old[field] == new[field], f"{bug} inconsistent {field}")
        folders = {k: d / "bugs" / bug for k, d in RUNS.items()}
        ds = {k: read_prepared(d / "input.json", manifests[k]) for k, d in folders.items()}
        native = read_json(folders["stored"] / "fonte.json")
        check(native == read_json(folders["git"] / "fonte.json"), f"{bug} different Fonte controls")
        check(ds["stored"]["issue"] == ds["git"]["issue"], f"{bug} different issue")
        commits, bic = native["commits"], native["bic"]
        case = dict(bug=bug, commits=commits, bic=bic, bic_index=commits.index(bic))
        check(bic == old["bic"] and len(commits) == old["candidate_count"], f"{bug} different target")
        for baseline in ("standard", "fonte"):
            check(native[baseline]["found_commit"] == bic and native[baseline]["test_count"] == old[baseline + "_tests"],
                  f"{bug} incorrect {baseline} baseline")
        control = replay(case, "Fonte with recency", power_weights(native["votes"], 1, .5))
        result = dict(bug=bug, project=old["project"], candidates=len(commits), bic=bic, position=case["bic_index"] + 1,
                      standard=old["standard_tests"], fonte=old["fonte_tests"], fonte_recency=control["checks"])
        data = [observations(k, manifests[k], bug, ds[k], k in scored, local.get(k)) for k in RUNS]
        group = []
        for sha, a, b, (x, qx, dx), (y, qy, dy) in zip(
                commits, ds["stored"]["commits"], ds["git"]["commits"], *data, strict=True):
            check(a["sha"] == b["sha"] == sha and a["message"] == b["message"] and qx == qy,
                  f"{bug} {sha} candidate or question changed")
            paths = [d["source"]["fonte_filtering"]["commits"][sha] for d in ds.values()]
            check(all(paths[0].get(field) == paths[1].get(field) for field in ("associated_paths", "methods_by_path")),
                  f"{bug} {sha} scope changed")
            group.append(dict(bug=bug, sha=sha, culprit=sha == bic, rename="\nrename from " in b["diff"],
                              same_visible_body=visible_body(dx) == visible_body(dy),
                              **{"stored_" + k: v for k, v in x.items()}, **{"git_" + k: v for k, v in y.items()}))
        pairs.extend(group)
        result["renames"] = sum(p["rename"] for p in group)
        result["culprit_rename"] = group[case["bic_index"]]["rename"]
        for kind in RUNS:
            result[f"{kind}_shortened"] = sum(p[f"{kind}_shortened"] for p in group)
            result[f"{kind}_bytes"] = sum(p[f"{kind}_bytes"] for p in group)
        for kind in scored:
            scores = [p[f"{kind}_score"] for p in group]
            result[f"{kind}_culprit_score"] = scores[case["bic_index"]]
            for rule, weighting in RULES.items():
                name = f"{kind}_{rule}"
                obs = replay(case, name, make_weights(scores, weighting=weighting))
                traces.append(dict(bug=bug, project=old["project"], source=kind, rule=rule, **obs))
                result[name] = obs["checks"]
                result[f"{name}_rank"] = obs["rank"]
            if not local_model:
                saved = read_json(folders[kind] / "jev_simulation.json")
                check(saved["found_commit"] == bic and saved["test_count"] == result[f"{kind}_direct"]
                      == frames[kind].at[bug, "jev_tests"], f"{bug} {kind} replay mismatch")
        if not preflight:
            # Isolate the effect of changing scores only for candidates that include a rename.
            # This is a replay of two sets of real scores, separate from both complete runs.
            rename_scores = [p["git_score"] if p["rename"] else p["stored_score"] for p in group]
            for rule, weighting in RULES.items():
                result[f"delta_{rule}"] = result[f"git_{rule}"] - result[f"stored_{rule}"]
                counterfactual = simulate_weights(commits, make_weights(rename_scores, weighting=weighting), bic)
                sensitivity.append(dict(bug=bug, rule=rule, renames=result["renames"],
                                        stored=result[f"stored_{rule}"], only_renames=counterfactual["test_count"],
                                        git=result[f"git_{rule}"]))
        results.append(result)
    bugs, pairs = pd.DataFrame(results), pd.DataFrame(pairs)
    check(bugs.bug.nunique() == 130 and len(pairs) == 13612 and not pairs.duplicated(["bug", "sha"]).any(),
          "Incomplete or duplicate benchmark rows")
    for kind in local:
        check(set(pairs[kind + "_key"]) == local[kind].keys(), f"{kind} local scores differ from previews")
    folder.mkdir(parents=True, exist_ok=True)
    if preflight:
        bugs.to_csv(folder / "preflight.csv", index=False)
        print(bugs[["standard", "fonte", "fonte_recency", "stored_direct", "stored_squared", "stored_cubic"]].sum())
        print("Distinct Git requests", pairs.git_key.nunique(), "matched pairs", len(pairs))
        return
    pairs["score_delta"] = pairs.git_score - pairs.stored_score
    pairs.to_csv(folder / "candidates.csv", index=False)
    bugs.to_csv(folder / "per_bug.csv", index=False)
    pd.DataFrame(traces).to_csv(folder / "traces.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(folder / "rename_sensitivity.csv", index=False)
    summarize(bugs, pairs, folder)
    write_explorer(folder, local_model or manifests["stored"]["model"], results, traces)


def summarize(bugs, pairs, folder):
    cohorts = {"All": bugs, "Under 100": bugs[bugs.candidates < 100], "100+": bugs[bugs.candidates >= 100],
               "Any rename": bugs[bugs.renames > 0], "No rename": bugs[bugs.renames == 0],
               "Culprit renamed a file": bugs[bugs.culprit_rename]}
    groups = []
    for cohort, frame in [*cohorts.items(), *bugs.groupby("project")]:
        for rule in RULES:
            old, new = frame[f"stored_{rule}"], frame[f"git_{rule}"]
            row = dict(cohort=cohort, bugs=len(frame), rule=rule, standard=frame.standard.sum(),
                       fonte=frame.fonte.sum(), fonte_recency=frame.fonte_recency.sum(),
                       stored=old.sum(), git=new.sum(), delta=(new-old).sum(), wins=(new<old).sum(),
                       ties=(new==old).sum(), losses=(new>old).sum())
            for k in RUNS:
                ranks = frame[f"{k}_{rule}_rank"]
                row.update({k + "_mrr": (1/ranks).mean(), k + "_top1": (ranks == 1).sum(),
                            k + "_top5": (ranks <= 5).sum()})
            groups.append(row)
    table = pd.DataFrame(groups)
    table.to_csv(folder / "summary.csv", index=False)
    comparisons = [(f"stored_{rule}", f"git_{rule}") for rule in RULES]
    comparisons += [("fonte", "git_direct"), ("fonte_recency", "git_cubic")]
    paired_effects(bugs, methods={c: c for c in bugs}, comparisons=comparisons).to_csv(folder / "effects.csv", index=False)
    usage = []
    # Price a selective replay by unique model requests, accounting for shared inputs across bugs.
    existing = set(pairs.stored_model_key)
    fields = ("model_key", "tokens", "seconds", "bytes", "shortened")
    streams = {k: pd.DataFrame({field: pairs[f"{k}_{field}"] for field in fields}) for k in RUNS}
    streams["only_renames"] = streams["git"].where(pairs["rename"], streams["stored"], axis=0)
    for source, rows in streams.items():
        once = rows.drop_duplicates("model_key")
        usage.append(dict(source=source, pairs=len(rows), unique=len(once),
                          new_vs_stored=len(set(once.model_key) - existing), tokens=once.tokens.sum(),
                          seconds=once.seconds.sum(), bytes=once.bytes.sum(),
                          maximum_tokens=once.tokens.max(), shortened=rows.shortened.sum()))
    pd.DataFrame(usage).to_csv(folder / "usage.csv", index=False)
    print(table.iloc[:9].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Verify input alignment and replay only stored scores")
    parser.add_argument("--local-model", choices=MODELS, help="Replay local scores instead of Jev")
    args = parser.parse_args()
    analyze(args.preflight, args.local_model)
