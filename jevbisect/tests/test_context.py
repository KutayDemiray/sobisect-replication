"""Offline coverage for request sizing, excerpt ranking and score reuse."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx2
from typesafe_sdk import TypeSafeClient

from jevbisect import benchmark, ollama_benchmark
from jevbisect.__main__ import main
from jevbisect.context import DEFAULT_REQUEST_BYTES, GAP, json_bytes
from jevbisect.data import read_json, write_json
from jevbisect.ollama_scoring import score_dataset_ollama
from jevbisect.questions import (DEFAULT_MODEL, QUESTION_ID, QUESTION_VERSION, SYMPTOM_VERSION,
                                 context_policy, make_request, saved_request_limit)
from jevbisect.scoring import request_key, requests_for, score_dataset


ISSUE = {"title": "Incorrect archive checksum", "description": "Wrong checksum on extraction"}
HEADER = "--- a/Archive.java\n+++ b/Archive.java\n"
FILLER = "+  int unused = unrelated(123);\n" * 550
CHANGE = "-  return checksum(value);\n+  return checksum(wrongValue);\n"


def example(diff=HEADER + FILLER + CHANGE + FILLER):
    return {"schema_version": 1, "order": "newest_first", "issue": ISSUE,
            "commits": [{"sha": "not-for-the-model", "message": "Handle archives", "diff": diff}]}


class ContextTests(unittest.TestCase):
    def test_retrieves_middle_without_coordinates_and_keeps_header_and_signs(self):
        ds = example()
        c, body, key = next(requests_for(ds))
        candidate = body["state"]["candidate"]
        self.assertIn(HEADER, candidate["diff"])
        self.assertIn(CHANGE, candidate["diff"])
        self.assertIn(GAP, candidate["diff"])
        self.assertTrue(candidate["diff_truncated"])
        self.assertEqual(body["state"]["issue"], ISSUE)
        self.assertEqual(candidate["message"], c["message"])
        self.assertNotIn(c["sha"], json.dumps(body))
        self.assertLessEqual(json_bytes(body), DEFAULT_REQUEST_BYTES)
        self.assertNotEqual(key, request_key(make_request(ISSUE, c, max_request_bytes=None)))
        self.assertEqual((c, body, key), next(requests_for(ds)))
        self.assertEqual(body["state"], next(requests_for(ds, "clef-flash:9b-q8_0"))[1]["state"])

    def test_small_requests_and_legacy_keys_unchanged(self):
        ds = example(HEADER + CHANGE)
        self.assertEqual(list(requests_for(ds)), list(requests_for(ds, max_request_bytes=None)))
        self.assertIsNone(saved_request_limit({}))
        self.assertEqual(saved_request_limit({"context_policy": context_policy(2048)}), 2048)
        with self.assertRaisesRegex(ValueError, "Unknown saved context policy"):
            saved_request_limit({"context_policy": {"version": "other", "max_request_bytes": 2048}})

    def test_historical_method_hint_is_file_local_and_never_sent(self):
        rename = "--- a/Old.java\n+++ b/New.java\n"
        method = "+    void writeOutput() { }\n"
        ds = example(HEADER + method + FILLER + rename + method + FILLER)
        ds["issue"] = {"title": "failure", "description": ""}
        ds["source"] = {"fonte_filtering": {"commits": {"not-for-the-model": {
            "methods_by_path": {"Old.java": ["writeOutput", "neverSendThis"]}}}}}
        _, req, _ = next(requests_for(ds, max_request_bytes=1600))
        self.assertIn(rename + method, req["state"]["candidate"]["diff"])
        self.assertNotIn("neverSendThis", json.dumps(req))

    def test_large_single_line_keeps_valid_unicode_even_with_json_escapes(self):
        ds = example(HEADER + '+' + '漢字"\\\t😀' * 8000)
        ds["issue"] = dict(ISSUE, description="❄" * 100)
        for model in (DEFAULT_MODEL, "long" * 50):
            _, req, _ = next(requests_for(ds, model, max_request_bytes=1543))
            wire = json.dumps(req, ensure_ascii=False).encode()
            self.assertLessEqual(len(wire), 1543)
            self.assertIn(HEADER + "+漢字", json.loads(wire)["state"]["candidate"]["diff"])
            self.assertIn(GAP, req["state"]["candidate"]["diff"])

    def test_impossible_fixed_fields_fail_before_scoring(self):
        ds = example()
        ds["commits"][0]["message"] = "abc" * DEFAULT_REQUEST_BYTES
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "Request budget too small"):
                score_dataset(ds, root, client=object())
            self.assertEqual(list(Path(root).iterdir()), [])

    def test_custom_plain_diff_and_additional_character_limit(self):
        ds = example("+" + "🌱" * 5000)
        _, req, _ = next(requests_for(ds, max_request_bytes=2000, max_diff_chars=1200))
        self.assertLessEqual(json_bytes(req), 2000)
        candidate = req["state"]["candidate"]
        self.assertLessEqual(len(candidate["diff"]), 1200)
        self.assertTrue(candidate["diff_truncated"])

    def test_v2_preserves_v1_window_boundaries_and_versions_keys(self):
        ds = example(HEADER + "+" + "x" * 4000)
        _, old, old_key = next(requests_for(ds, max_request_bytes=1200))
        _, new, new_key = next(requests_for(ds, max_request_bytes=1200, question_version=SYMPTOM_VERSION))
        self.assertTrue(new["state"]["candidate"]["diff_truncated"])
        self.assertEqual(new["state"], old["state"])
        self.assertIn("specific symptom", new["questions"][QUESTION_ID]["instructions"])
        self.assertNotEqual(old_key, new_key)
        self.assertEqual(new_key, request_key(new, question_version=SYMPTOM_VERSION))
        self.assertLessEqual(json_bytes(new), 1200)
        with self.assertRaisesRegex(ValueError, "Unknown question"):
            list(requests_for(ds, question_version="bad-version"))

    def test_benchmark_rejects_accidentally_replacing_v1_with_v2(self):
        with tempfile.TemporaryDirectory() as d:
            write_json(Path(d) / "manifest.json", {"question_version": QUESTION_VERSION})
            for cli in (benchmark, ollama_benchmark):
                with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                    cli.main(["--diff-source", "stored", "--output-dir", d,
                              "--question-version", SYMPTOM_VERSION])
                self.assertIn("different question", errors.getvalue())

    def test_cli_sdk_and_ollama_use_the_same_preview_and_resume(self):
        calls = []
        def reply(request):
            calls.append(request)
            return {"model": request["model"], "answers": {QUESTION_ID: {"type": "noul", "noul": .6}},
                    "usage": {"input_tokens": 250, "output_tokens": 0}}

        def handler(request):
            self.assertLessEqual(len(request.content), 2300)
            return httpx2.Response(200, json=reply(json.loads(request.content)))

        class Local:
            url = "http://fixture.invalid"
            system_one = staticmethod(reply)

        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            root = Path(d)
            ds = example()
            write_json(root / "input.json", ds)
            main(["preview", str(root / "input.json"), "--max-request-bytes", "2300",
                  "--output", str(root / "preview.jsonl")])
            preview = read_json(root / "preview.jsonl")
            with TypeSafeClient(api_key="offline", transport=httpx2.MockTransport(handler),
                                compression=False) as client:
                scores = score_dataset(ds, root, client=client, max_request_bytes=2300)
                reused = score_dataset(ds, root, client=client, max_request_bytes=2300)
            local = score_dataset_ollama(ds, root / "local", "clef", client=Local(), max_request_bytes=2300)
            self.assertEqual(calls, [preview["request"], dict(preview["request"], model="clef")])
            self.assertEqual(scores["commits"][0]["request_hash"], preview["request_hash"])
            self.assertEqual(reused["summary"]["cache_hits"], 1)
            self.assertEqual(local["context_policy"], scores["context_policy"])
            self.assertTrue(local["commits"][0]["diff_truncated"])

            main(["preview", str(root / "input.json"), "--max-request-bytes", "2300",
                  "--question-version", SYMPTOM_VERSION, "--output", str(root / "v2.jsonl")])
            v2 = read_json(root / "v2.jsonl")
            self.assertNotEqual(v2["request_hash"], preview["request_hash"])
            self.assertEqual(v2["request"]["state"], preview["request"]["state"])
            client = TypeSafeClient(api_key="offline", transport=httpx2.MockTransport(handler),
                                    compression=False)
            with patch("typesafe_sdk.TypeSafeClient", return_value=client):
                main(["score", str(root / "input.json"), "--max-request-bytes", "2300",
                      "--question-version", SYMPTOM_VERSION, "--cache-dir", str(root),
                      "--output", str(root / "v2-scores.json")])
            artifact = read_json(root / "v2-scores.json")
            self.assertEqual(artifact["commits"][0]["request_hash"], v2["request_hash"])
            local = score_dataset_ollama(ds, root / "local", "clef", client=Local(),
                                         max_request_bytes=2300, question_version=SYMPTOM_VERSION)
            for scores, directory in ((artifact, root), (local, root / "local")):
                self.assertEqual(scores["question_version"], SYMPTOM_VERSION)
                key = scores["commits"][0]["request_hash"]
                self.assertEqual(read_json(directory / f"{key}.json")["question_version"], SYMPTOM_VERSION)
            self.assertEqual(calls[2:], [v2["request"], dict(v2["request"], model="clef")])

    def test_reuse_rejects_legacy_or_different_preparation_policy(self):
        with tempfile.TemporaryDirectory() as d, redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            for cli in (benchmark, ollama_benchmark):
                for policy in (None, context_policy(3000)):
                    write_json(Path(d) / "manifest.json", {
                        "model": DEFAULT_MODEL, "question_version": QUESTION_VERSION,
                        "max_diff_chars": None, "context_policy": policy})
                    with self.assertRaises(SystemExit) as exc:
                        cli.main(["--output-dir", d, "--reuse-prepared", "--model", DEFAULT_MODEL,
                                  "--diff-source", "stored"])
                    self.assertEqual(exc.exception.code, 2)

    def test_provider_context_errors(self):
        for message in ("max_tokens_exceeded", "HTTP 413 from server: text and schema must not exceed 64 KiB",
                        "the prompt is longer than the context length currently available",
                        "request (9291 tokens) exceeds the available context size (8192 tokens)"):
            self.assertTrue(benchmark.is_context_error(message))
        self.assertFalse(benchmark.is_context_error("HTTP 429: too many requests"))


if __name__ == "__main__":
    unittest.main()
