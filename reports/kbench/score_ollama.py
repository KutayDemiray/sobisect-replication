"""Score a prepared kBench run with a local System One model (e.g. Clef Flash).

Two servers are supported. Both take the same request at /v1/systemone:
  --backend ollama    (default) Ollama on port 11434
  --backend llamacpp  `llama serve` on port 8080

The kBench counterpart of ``python -m jevbisect.ollama_benchmark``. It needs only
the prepared run folder (manifest.json and bugs/<id>/input.json); no Linux clone,
history cache or API key. Requests are built by the same ``requests_for`` as the
Jev run, with the same byte budget and question, so only the model field differs.

Offline unless --run is given (--run-ollama still works). Resumable: stop with Ctrl-C and rerun the same command. Completed answers are cached per
request (default reports/jevbisect/cache_{ollama,llamacpp}/<model>/) and never sent twice.
Failures are recorded, never turned into scores.

    # check inputs and count requests (no calls)
    python -m reports.kbench.score_ollama --model clef-flash:9b-q8_0
    # score
    python -m reports.kbench.score_ollama --model clef-flash:9b-q8_0 --run --workers 4
    # the same, with Ollama on another machine
    python -m reports.kbench.score_ollama --host 192.168.1.50 --model clef-flash:9b-q8_0 --run --workers 4

llama.cpp. Clef reads the whole prompt in one batch, so --ubatch-size must hold the longest
prompt, and --ctx-size is shared by the --parallel slots. --alias must equal --model here:

    llama serve -hf ggml-org/Clef-Flash-GGUF:Q4_K_M --no-mmproj --alias clef-flash:9b-q4_K_M \\
        --port 8080 --parallel 1 --ctx-size 16384 --batch-size 16384 --ubatch-size 16384
    python -m reports.kbench.score_ollama --backend llamacpp --model clef-flash:9b-q4_K_M \\
        --compare-ollama 100     # same Defects4J requests, against the saved Q8 Ollama scores
    python -m reports.kbench.score_ollama --backend llamacpp --model clef-flash:9b-q4_K_M --run

The quantization in --model must match the file that the server loaded. The Defects4J scores
in the paper are Q8_0 (reports/jevbisect/cache_ollama_v2/clef-flash_9b-q8_0).

Outputs (default reports/kbench/{ollama,llamacpp}/<model>/):
  bugs/<id>/scores.json   per-bug artifact, same shape as jev_scores.json
  progress.json, request_failures.json, summary.json
  runs.jsonl              one line per invocation: server version, model digest, timing
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time
import urllib.parse
import urllib.request

from jevbisect.benchmark import cache_complete
from jevbisect.data import read_json, validate_dataset, write_json
from jevbisect.ollama_scoring import (add_endpoint_arguments, client_from_args, default_cache_dir,
                                      model_slug, score_dataset_ollama, score_request)
from jevbisect.scoring import request_key, requests_for

ROOT = Path(__file__).resolve().parents[2]
PORTS = {"ollama": 11434, "llamacpp": 8080}
OLLAMA_D4J = ROOT / "reports/jevbisect/cache_ollama_v2/clef-flash_9b-q8_0"
QUANT = re.compile(r"(?<![A-Za-z0-9])(I?Q\d+(?:_[A-Z0-9]+)*|BF16|F16|F32)(?![A-Za-z0-9])", re.I)
MAX_CONSECUTIVE_FAILURES = 20  # Then stop: the server is down or misconfigured.


def now():
    return datetime.now(timezone.utc).isoformat()


def server_info(client, model):
    """Ollama version and model digest. Stops when the server or the model is missing."""
    base = client.url.rsplit("/v1/", 1)[0]

    def get(path):
        try:
            with urllib.request.urlopen(base + path, timeout=10) as reply:
                return json.load(reply)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"cannot reach Ollama at {base}: {exc}. Check --host and --port, and "
                             "that the server was started with OLLAMA_HOST=0.0.0.0") from exc

    models = {m.get("name"): m.get("digest") for m in get("/api/tags").get("models", [])}
    if model not in models:
        raise SystemExit(f"{base} has no model {model!r}; it has {sorted(models)}")
    return {"endpoint": client.url, "version": get("/api/version").get("version"),
            "digest": models[model]}


@contextmanager
def cancel_on_error(pool):
    """Drop queued requests on Ctrl-C or an error, instead of sending all of them first."""
    try:
        yield
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise


def quant(name):
    found = QUANT.findall(name or "")
    return found[-1].upper() if found else None


def llamacpp_info(client, model):
    """Provenance of a `llama serve` server. Stops unless it serves exactly ``model``."""
    base = client.url.rsplit("/v1/", 1)[0]

    def get(path):
        try:
            with urllib.request.urlopen(base + path, timeout=10) as reply:
                return json.load(reply)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"cannot read {base + path}: {exc}. Is `llama serve` running and "
                             "the model loaded?") from exc

    served = {m["id"]: m for m in get("/v1/models").get("data", [])}
    if model not in served:
        raise SystemExit(f"the server offers {sorted(served)}, not {model!r}; start it with "
                         f"--alias {model}")
    outputs = (served[model].get("architecture") or {}).get("output_modalities")
    if outputs is not None and "decisions" not in outputs:
        raise SystemExit(f"{model} is not a decision model on this server ({outputs})")
    # A router answers for itself unless the model is named; a single-model server ignores it.
    props = get("/props?" + urllib.parse.urlencode({"model": model}))
    path = props.get("model_path")
    # Without a file name there is nothing to compare; the server then vouches for its own id.
    if quant(model) is None or quant(path) not in (None, quant(model)):
        raise SystemExit(f"--model says {quant(model)} but the server loaded {path}; scores of "
                         "different quantizations must not share a name")
    return {"endpoint": client.url, "version": props.get("build_info"), "model_path": path,
            "slots": props.get("total_slots"), "meta": served[model].get("meta"),
            "n_ctx": (props.get("default_generation_settings") or {}).get("n_ctx")}


def compare_with_ollama(client, model, cache, count):
    """Send saved Defects4J requests to this server and compare with the Ollama scores."""
    names = sorted(p.name for p in OLLAMA_D4J.glob("*.json"))
    names = random.Random(0).sample(names, min(count, len(names)))
    pairs, seconds = [], []
    for name in names:
        saved = read_json(OLLAMA_D4J / name)
        request, version = dict(saved["request"], model=model), saved["question_version"]
        key = request_key(request, question_version=version)
        _, score, elapsed, _, _ = score_request(client, request, key, cache,
                                                question_version=version, backend="llamacpp")
        pairs.append((saved["response"]["answers"]["introduces_failure"]["noul"], score))
        seconds.append(elapsed)

    def ranks(values):
        order = sorted(values)
        return [order.index(v) + (order.count(v) - 1) / 2 for v in values]
    gaps = [abs(a - b) for a, b in pairs]
    result = {"requests": len(pairs), "mean_abs_difference": statistics.fmean(gaps),
              "max_abs_difference": max(gaps),
              "mean_ollama_q8": statistics.fmean(a for a, _ in pairs),
              "mean_this_server": statistics.fmean(b for _, b in pairs),
              "rank_correlation": statistics.correlation(*map(ranks, zip(*pairs))),
              "median_seconds": statistics.median(seconds)}
    return result


def load_run(run_dir, bugs=None, limit=None):
    manifest = read_json(run_dir / "manifest.json")
    entries = [e for e in manifest["entries"] if e["status"] == "prepared"]
    if len(entries) != manifest["total_bugs"]:
        raise SystemExit("the source run has unprepared bugs")
    if bugs:
        entries = [e for e in entries if e["bug"] in set(bugs)]
    entries = entries[:limit] if limit else entries
    datasets = {}
    for e in entries:
        # Resolve inside run_dir: the manifest's absolute paths belong to the source machine.
        dataset = validate_dataset(read_json(run_dir / "bugs" / e["bug"] / "input.json"))
        if len(dataset["commits"]) != e["candidates"]:
            raise SystemExit(f"{e['bug']}: input does not match the manifest")
        datasets[e["bug"]] = dataset
    return manifest, datasets


def check_against_jev(run_dir, manifest, datasets):
    """Rebuilt Jev requests must hash to the saved Jev scores, proving identical inputs."""
    checked = 0
    for bug, dataset in datasets.items():
        path = run_dir / "bugs" / bug / "jev_scores.json"
        if not path.exists():
            continue
        saved = [c["request_hash"] for c in read_json(path)["commits"]]
        rebuilt = [key for _, _, key in requests_for(
            dataset, manifest["model"], max_request_bytes=manifest["max_request_bytes"],
            question_version=manifest["question_version"])]
        if saved != rebuilt:
            raise SystemExit(f"{bug}: rebuilt Jev requests differ from the scored ones")
        checked += 1
    return checked


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", choices=PORTS, default="ollama")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "reports/kbench/full_top20",
                        help="Prepared kBench run (manifest.json and bugs/<id>/input.json)")
    parser.add_argument("--output-dir", type=Path,
                        help="Default: reports/kbench/<backend>/<model>")
    parser.add_argument("--cache-dir", type=Path,
                        help="Default: reports/jevbisect/cache_<backend>/<model>")
    parser.add_argument("--bugs", nargs="+", help="Only these bug IDs (smoke tests)")
    parser.add_argument("--limit", type=int, help="Only the first N bugs (smoke tests)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Concurrent requests; match OLLAMA_NUM_PARALLEL or llama serve --parallel")
    parser.add_argument("--run", "--run-ollama", dest="run", action="store_true",
                        help="Send uncached requests")
    parser.add_argument("--compare-ollama", type=int, metavar="N",
                        help="llamacpp only: score N saved Defects4J requests, compare, and exit")
    add_endpoint_arguments(parser)
    parser.set_defaults(port=None)
    args = parser.parse_args(argv)
    args.port = args.port or PORTS[args.backend]
    llamacpp = args.backend == "llamacpp"
    if args.compare_ollama is not None and (not llamacpp or args.compare_ollama < 2):
        parser.error("--compare-ollama needs --backend llamacpp and N >= 2")
    if args.workers < 1:
        parser.error("--workers must be positive")
    slug = model_slug(args.model)
    out = args.output_dir or ROOT / "reports/kbench" / args.backend / slug
    cache = args.cache_dir or default_cache_dir(args.model, args.backend)
    if args.run and (out / "PLACEHOLDER.txt").exists():
        raise SystemExit(f"{out} holds placeholder scores; run `python -m "
                         "reports.clef_placeholder --remove` first")
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    client = client_from_args(args)
    if args.compare_ollama:
        info = llamacpp_info(client, args.model)
        result = {**compare_with_ollama(client, args.model, cache, args.compare_ollama), "server": info}
        write_json(out / "compare_ollama.json", result)
        print(json.dumps(result, indent=2))
        return 0

    manifest, datasets = load_run(args.run_dir, args.bugs, args.limit)
    limit, version = manifest["max_request_bytes"], manifest["question_version"]
    checked = check_against_jev(args.run_dir, manifest, datasets)
    tasks, total, largest = {}, 0, 0
    for bug, dataset in datasets.items():
        for _, request, key in requests_for(dataset, args.model, max_request_bytes=limit,
                                            question_version=version):
            total += 1
            largest = max(largest, len(json.dumps(request, ensure_ascii=False).encode()))
            if not cache_complete(cache, request, key):
                tasks.setdefault(key, (bug, request))
    print(f"Model {args.model}; {len(datasets)} bugs; {total} requests; {len(tasks)} unique "
          f"uncached; largest {largest} bytes; Jev inputs verified for {checked} bugs", flush=True)
    print(f"Output {out}; cache {cache}; endpoint {client.url}", flush=True)

    run = {"model": args.model, "source_run": str(args.run_dir), "question_version": version,
           "max_request_bytes": limit, "bugs": len(datasets), "requests": total,
           "uncached_at_start": len(tasks), "workers": args.workers, "backend": args.backend}
    if args.run and tasks:
        identify = llamacpp_info if llamacpp else server_info
        run.update(server=identify(client, args.model), started_at=now())
        failures, started, streak = [], time.monotonic(), 0

        def score(key, bug, request):
            try:
                score_request(client, request, key, cache, question_version=version,
                              backend=args.backend)
                return None
            except Exception as exc:
                return {"bug": bug, "request_hash": key, "error": f"{type(exc).__name__}: {exc}"}

        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool, cancel_on_error(pool):
                futures = [pool.submit(score, k, b, r) for k, (b, r) in tasks.items()]
                for done, future in enumerate(as_completed(futures), 1):
                    failure = future.result()
                    streak = streak + 1 if failure else 0
                    if failure:
                        failures.append(failure)
                    if streak >= MAX_CONSECUTIVE_FAILURES:
                        raise SystemExit(f"stopped after {streak} failures in a row; last: "
                                         f"{failure['error']}. Rerun to resume.")
                    if done % 100 == 0 or done == len(futures):
                        elapsed = time.monotonic() - started
                        rate = done / elapsed if elapsed else 0
                        progress = {"completed": done, "total": len(futures), "errors": len(failures),
                                    "elapsed_seconds": elapsed, "requests_per_second": rate,
                                    "eta_seconds": (len(futures) - done) / rate if rate else None}
                        write_json(out / "progress.json", progress)
                        print(f"Scoring {done}/{len(futures)}; errors {len(failures)}; "
                              f"{elapsed / 60:.0f} min; ETA {progress['eta_seconds'] / 60:.0f} min"
                              if rate else f"Scoring {done}/{len(futures)}", flush=True)
        except KeyboardInterrupt:
            raise SystemExit("Interrupted. Finished answers are saved; rerun to resume.") from None
        finally:
            run.update(ended_at=now(), wall_seconds=time.monotonic() - started,
                       failed=len(failures))
            write_json(out / "request_failures.json", failures)
    with (out / "runs.jsonl").open("a") as log:  # One line per invocation; resumes keep history.
        log.write(json.dumps(dict(run, invoked_at=now())) + "\n")

    # Per-bug artifacts from the cache only; bugs with missing answers are listed, not zero-filled.
    complete, missing, tokens, seconds = 0, {}, [], []
    for bug, dataset in datasets.items():
        need = sum(not cache_complete(cache, r, k) for _, r, k in requests_for(
            dataset, args.model, max_request_bytes=limit, question_version=version))
        if need:
            missing[bug] = need
            continue
        artifact = score_dataset_ollama(dataset, cache, args.model, client=None,
                                        max_request_bytes=limit, question_version=version,
                                        backend=args.backend)
        write_json(out / "bugs" / bug / "scores.json", artifact)
        complete += 1
        for c in artifact["commits"]:
            seconds.append(c["elapsed_seconds"])
            tokens.append((c.get("usage") or {}).get("input_tokens")
                          or (c.get("usage") or {}).get("prompt_tokens"))
    summary = {"model": args.model, "bugs": len(datasets), "complete_bugs": complete,
               "incomplete_bugs": len(missing), "missing_answers": sum(missing.values()),
               "incomplete": missing,
               "scored_pairs": len(seconds),
               "latency_median_s": statistics.median(seconds) if seconds else None,
               "latency_total_s": sum(seconds),
               "input_tokens": sum(t for t in tokens if isinstance(t, (int, float))) or None}
    write_json(out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "incomplete"}, indent=2))
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
