"""Offline checks for the paired Jev question experiment."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jevbisect.data import write_json
from jevbisect.questions import DEFAULT_MODEL, QUESTION_ID, QUESTION_VERSION, make_request
from jevbisect.scoring import request_key
from reports.jevbisect import run_prompt


class MatchedPromptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        folder = self.base / "bugs" / "Test-1b"
        sha = "a" * 40
        issue = dict(title="Integer overflow", description="Wrong sign")
        commit = dict(sha=sha, message="Compute sum", diff="before\n" * 150)
        req = make_request(issue, commit, max_diff_chars=200)
        key = request_key(req)
        write_json(folder / "fonte.json", {"commits": [sha]})
        write_json(folder / "jev_scores.json", dict(question_version=QUESTION_VERSION,
                   order="newest_first", model_requested=DEFAULT_MODEL, score_source="jev",
                   issue=issue, commits=[dict(sha=sha, request_hash=key)]))
        self.path = folder / "requests.jsonl"
        self.path.write_text(json.dumps(dict(sha=sha, request=req, request_hash=key)) + "\n")

    def requests(self, limit=18432):
        with patch.object(run_prompt, "BASE", self.base):
            return list(run_prompt.matched_requests("Test-1b", limit))

    def test_new_key_and_identical_excerpt(self):
        (_, saved, old, key, new), = self.requests()
        self.assertTrue(old["state"]["candidate"]["diff_truncated"])
        self.assertEqual(new["state"], old["state"])
        self.assertEqual(new["questions"][QUESTION_ID], run_prompt.SYMPTOM)
        self.assertNotEqual(old["questions"], new["questions"])
        self.assertNotEqual(key, saved["request_hash"])
        self.assertNotEqual(key, request_key(new))
        self.assertEqual(key, request_key(new, question_version=run_prompt.VERSION))

    def test_reject_changed_state_and_overflow_instead_of_retruncating(self):
        with self.assertRaisesRegex(ValueError, "budget"):
            self.requests(limit=100)
        record = json.loads(self.path.read_text())
        record["request"]["state"]["candidate"]["diff"] = "different"
        self.path.write_text(json.dumps(record) + "\n")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.requests()
