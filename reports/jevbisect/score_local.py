"""Replay the exact Jev inputs against a loopback System One endpoint, once per unique input."""

import argparse
import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.request

from jevbisect.data import read_json, write_json
from jevbisect.git_diff import GIT_POLICY
from jevbisect.ollama_client import OllamaSystemOneClient
from jevbisect.ollama_scoring import model_slug, normalize_response
from jevbisect.scoring import request_key

HERE = Path(__file__).resolve().parent
BENCH = HERE / "benchmark_context"
OUTPUT = HERE / "evaluation"
GIT_OUTPUT = HERE / "diff_comparison" / "local"
MODELS = ("clef-flash:9b-q8_0", "jevbisect-tev1:4b-q8_0-16k", "clef:27b-q4_K_M")


def now():
    return datetime.now(timezone.utc).isoformat()


def energy_meter():
    """Cumulative whole-device energy in mJ for GPU 0, when NVML supports it."""
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        gpu = ctypes.c_void_p()
        if nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(gpu)):
            return lambda: None
    except (OSError, AttributeError):
        return lambda: None

    def read():
        energy = ctypes.c_ulonglong()
        if not nvml.nvmlDeviceGetTotalEnergyConsumption(gpu, ctypes.byref(energy)):
            return energy.value
        return None

    return read


def requests(model, *, git_diffs=False):
    """Check saved Jev previews before changing only the model. Git inputs can be unscored."""
    bench = HERE / "benchmark_git" if git_diffs else BENCH
    manifest = read_json(bench / "manifest.json")
    if manifest.get("diff_policy") != (GIT_POLICY if git_diffs else None):
        raise ValueError(f"Unexpected diff source in {bench}")
    ordered = sorted(manifest["entries"], key=lambda e: e["candidate_count"])
    tasks = {}
    for entry in ordered:
        folder = bench / "bugs" / entry["bug"]
        rows = read_json(folder / ("input.json" if git_diffs else "jev_scores.json"))["commits"]
        with (folder / "requests.jsonl").open() as stream:
            for item, row in zip(map(json.loads, stream), rows, strict=True):
                request = item["request"]
                key = item["request_hash"]
                if not (key == request_key(request) and (git_diffs or key == row["request_hash"])
                        and item["sha"] == row["sha"] and request["model"] == manifest["model"]):
                    raise ValueError(f"Preview mismatch in {folder}")
                request["model"] = model
                size = len(json.dumps(request, ensure_ascii=False).encode()) if git_diffs else row["usage"]["input_tokens"]
                tasks.setdefault(key, (request, request_key(request), size))
    return tasks


def local_info(route):
    with urllib.request.urlopen(f"http://127.0.0.1:11434/api/{route}", timeout=10) as response:
        return json.load(response)


def score(model, limit, *, git_diffs=False):
    tasks = requests(model, git_diffs=git_diffs)
    folder = (GIT_OUTPUT if git_diffs else OUTPUT) / model_slug(model)
    score_tasks(model, tasks, folder, limit, compare_digest=git_diffs)


def score_tasks(model, tasks, folder, limit=None, *, compare_digest=False):
    """Replay a frozen set of request bodies on the local endpoint with a resumable ledger."""
    folder.mkdir(parents=True, exist_ok=True)
    ledger = folder / "scores.jsonl"
    info = next(m for m in local_info("tags")["models"] if m["name"] == model)
    config = {"ollama": local_info("version"), "model": model, "digest": info["digest"],
              "unique": len(tasks), "workers": 1}
    if compare_digest:
        original = read_json(OUTPUT / model_slug(model) / "model.json")
        if any(config[k] != original[k] for k in ("model", "digest", "ollama", "workers")):
            raise ValueError("Local model or Ollama version differs from the stored-patch run")
    manifest = folder / "model.json"
    if manifest.exists() and config != read_json(manifest):
        raise ValueError(f"Unexpected change in configuration of {manifest}")
    write_json(manifest, config)
    done = set()
    if ledger.exists():
        with ledger.open() as stream:
            for row in map(json.loads, stream):
                key = row["jev_hash"]
                if key in done or row["request_hash"] != tasks[key][1] or row["model"] != model:
                    raise ValueError(f"Invalid saved request {key}")
                done.add(key)
    todo = [k for k in tasks if k not in done]
    if not todo:
        print(f"{model} complete", flush=True)
        return
    # Check the upper end of the token range early. Then finish shorter histories first.
    largest = sorted(todo, key=lambda k: -tasks[k][2])[:8] if not done else []
    todo = (largest + [k for k in todo if k not in largest])[:limit]
    client = OllamaSystemOneClient(host="127.0.0.1", max_retries=0)
    meter = energy_meter()
    print(f"{model} queued {len(todo)} of {len(tasks)}, NVML mJ {meter()}", flush=True)
    started = time.monotonic()
    failures = 0
    with ledger.open("a", buffering=1) as stream:
        for i, key in enumerate(todo, 1):
            request, model_key, _ = tasks[key]
            start_time, energy, start = now(), meter(), time.monotonic()
            try:
                raw = client.system_one(request)
                elapsed, end = time.monotonic() - start, meter()
                response, value = normalize_response(raw, request)
                if response["model"] != model:
                    raise ValueError("Ollama returned a different model")
                tokens = response["usage"]["input_tokens"]
            except Exception as exc:
                failures += 1
                with (folder / "failures.jsonl").open("a") as errors:
                    print(json.dumps(dict(jev_hash=key, request_hash=model_key, time=start_time,
                                          elapsed=time.monotonic()-start, error=str(exc))), file=errors)
                print(f"Error for {key}: {exc}", flush=True)
                if failures >= 5:
                    raise
                continue
            row = dict(jev_hash=key, request_hash=model_key, model=model, score=value,
                       tokens=tokens, started=start_time, elapsed=elapsed,
                       gpu_mj=end-energy if energy is not None and end is not None else None)
            print(json.dumps(row, separators=(",", ":")), file=stream)
            done.add(key)
            if i == 1:
                loaded = next(m for m in local_info("ps")["models"] if m["name"] == model)
                if loaded["digest"] != config["digest"]:
                    raise ValueError("Ollama loaded an unexpected model")
                with (folder / "runs.jsonl").open("a") as runs:
                    print(json.dumps(dict(started=start_time, first=key, loaded=loaded)), file=runs)
                print(loaded, flush=True)
            if i <= 3 or i % 250 == 0 or i == len(todo):
                print(f"{model} {len(done)}/{len(tasks)} completed, {failures} errors, "
                      f"{time.monotonic()-started:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS, nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--git-diffs", action="store_true", help="Score the separately prepared Git patch inputs")
    args = parser.parse_args()
    for name in args.model:
        score(name, args.limit, git_diffs=args.git_diffs)
