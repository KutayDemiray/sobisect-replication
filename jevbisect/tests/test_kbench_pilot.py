import argparse
import json
from pathlib import Path
import tempfile
import unittest

from jevbisect import kbench_pilot, kbench_prepare
from jevbisect.data import write_json
from jevbisect.questions import DEFAULT_MODEL, QUESTION_ID, SYMPTOM_VERSION
from jevbisect.scoring import requests_for

SHAS = ["a" * 40, "b" * 40, "c" * 40, "d" * 40]


def dataset():
    return {"schema_version": 1, "order": "newest_first",
            "issue": {"title": "BUG: x", "description": "Call Trace:\n f+0x1/0x2 a.c:1"},
            "commits": [{"sha": s, "message": f"m{i}", "diff": "diff --git a/a.c b/a.c\n"}
                        for i, s in enumerate(SHAS)],
            "source": {"stack_votes": dict(zip(SHAS, [0.2, 0.1, 1.0, 0.1])),
                       "stack_votes_uniform": dict(zip(SHAS, [1.0, 1.0, 1.0, 1.0]))}}


class PilotEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.args = argparse.Namespace(cache_dir=root / "cache", model=DEFAULT_MODEL,
                                       max_request_bytes=18432, question_version=SYMPTOM_VERSION)
        self.input = root / "bugs" / "b1" / "input.json"
        write_json(self.input, dataset())
        self.entry = {"bug": "b1", "title": "BUG: x", "status": "prepared",
                      "input_path": str(self.input)}

    def tearDown(self):
        self.tmp.cleanup()

    def write_labels(self, index, bad):
        write_json(kbench_prepare.labels_path(self.input), {
            "bic": SHAS[index] if index is not None else "e" * 40, "bic_index": index,
            "bic_in_candidates": index is not None, "bad": bad,
            "monotone": index is not None and all(bad[:index + 1]) and not any(bad[index + 1:])})

    def cache_scores(self, scores):
        for (commit, request, key), score in zip(requests_for(
                dataset(), DEFAULT_MODEL, max_request_bytes=18432,
                question_version=SYMPTOM_VERSION), scores):
            write_json(self.args.cache_dir / f"{key}.json", {
                "status": "complete", "request_hash": key, "request": request,
                "elapsed_seconds": 0.1,
                "response": {"model": DEFAULT_MODEL, "usage": {"input_tokens": 100},
                             "answers": {QUESTION_ID: {"noul": score}}}})

    def test_incomplete_cache_does_not_write_error_entries(self):
        self.write_labels(2, [True, True, True, False])
        row = kbench_pilot.evaluate_bug(self.entry, self.args)
        self.assertEqual((row["status"], row["missing_scores"]), ("incomplete", 4))
        self.assertFalse(self.args.cache_dir.exists())

    def test_methods_use_ancestry_oracle_and_rank_bic(self):
        self.write_labels(2, [True, True, True, False])
        self.cache_scores([0.1, 0.1, 0.9, 0.1])
        row = kbench_pilot.evaluate_bug(self.entry, self.args)
        self.assertEqual(row["status"], "complete")
        for name in kbench_pilot.METHODS:
            self.assertTrue(row[f"found_{name}"], name)
        self.assertEqual(row["rank_jev"], 1)
        self.assertEqual(row["rank_fonte_stack"], 1)
        self.assertEqual(row["rank_fonte_uniform"], 4)  # All tied: worst rank.
        self.assertEqual(row["jev_tokens"], 400)
        summary = kbench_pilot.summarize([row])
        self.assertEqual(summary["methods"]["jev"]["end_to_end_found"], "1/1")
        self.assertIn("vs_standard_monotone", summary["methods"]["jev"])

    def test_run_scores_through_mock_transport_then_evaluates_offline(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch
        import httpx2
        from typesafe_sdk import TypeSafeClient
        from jevbisect.data import read_json

        self.write_labels(2, [True, True, True, False])
        calls = []

        def handler(request):
            body = json.loads(request.content)
            calls.append(body)
            score = 0.9 if body["state"]["candidate"]["message"] == "m2" else 0.1
            return httpx2.Response(200, json={"model": DEFAULT_MODEL,
                "answers": {QUESTION_ID: {"type": "noul", "noul": score}},
                "usage": {"input_tokens": 50, "output_tokens": 0}})

        def client(**kwargs):
            return TypeSafeClient(api_key="offline-test-key", transport=httpx2.MockTransport(handler),
                                  compression=False, **kwargs)

        args = argparse.Namespace(**vars(self.args), output_dir=Path(self.tmp.name),
                                  max_cost_usd=1.0, workers=2)
        manifest = {"entries": [self.entry]}
        with patch("typesafe_sdk.TypeSafeClient", side_effect=client), redirect_stdout(io.StringIO()):
            kbench_pilot.run(args, manifest)
        self.assertEqual(len(calls), 4)
        self.assertNotIn("source", json.dumps(calls))  # Only issue + candidate state is sent.
        self.assertEqual(read_json(Path(self.tmp.name) / "request_failures.json"), [])
        row = kbench_pilot.evaluate_bug(self.entry, self.args)
        self.assertEqual((row["status"], row["rank_jev"], row["jev_tokens"]), ("complete", 1, 200))
        with patch("typesafe_sdk.TypeSafeClient", side_effect=AssertionError("no new calls")), \
                redirect_stdout(io.StringIO()):
            kbench_pilot.run(args, manifest)  # Resume: everything cached, nothing sent.

    def test_combined_weightings_match_definitions(self):
        jev = [0.2, 0.4, 0.8, 0.1]
        scores = kbench_pilot.method_scores(dataset(), jev)
        from jevbisect.bisection import make_weights
        cubic = make_weights([s / max(scores["jev_cubic_recency"])
                              for s in scores["jev_cubic_recency"]])
        self.assertEqual([round(w, 12) for w in cubic],
                         [round(w, 12) for w in make_weights(jev, weighting="cubic-recency")])
        self.assertEqual(scores["jev_x_stack"], [0.2 * 0.2, 0.4 * 0.1, 0.8 * 1.0, 0.1 * 0.1])

    def test_paired_statistics(self):
        rows = [{"tests_a": 3, "tests_b": 5}, {"tests_a": 4, "tests_b": 4},
                {"tests_a": 2, "tests_b": 6}, {"tests_b": 1}]
        result = kbench_pilot.paired(rows, "a", "b")
        self.assertEqual((result["n"], result["wins"], result["ties"], result["losses"]),
                         (3, 2, 1, 0))
        self.assertAlmostEqual(result["mean_saved"], 2.0)
        self.assertLessEqual(result["ci95"][0], 2.0)
        self.assertGreaterEqual(result["ci95"][1], 2.0)
        self.assertEqual(kbench_pilot.sign_test(2, 0), 0.5)
        self.assertAlmostEqual(kbench_pilot.sign_test(23, 1), 2 * 25 / 2 ** 24)

    def test_excluded_ids_reads_earlier_selections(self):
        from unittest.mock import patch
        root = Path(self.tmp.name)
        write_json(root / "old" / "selection.json", {"bugs": ["x", "y"]})
        with patch.object(kbench_pilot, "ROOT", root):
            self.assertEqual(kbench_pilot.excluded_ids(["old"]), {"x", "y"})
            with self.assertRaises(SystemExit):
                kbench_pilot.excluded_ids(["missing"])

    def test_bic_outside_candidates_is_an_end_to_end_failure(self):
        self.write_labels(None, [False] * 4)
        self.cache_scores([0.5, 0.5, 0.5, 0.5])
        row = kbench_pilot.evaluate_bug(self.entry, self.args)
        self.assertFalse(any(row[f"found_{m}"] for m in kbench_pilot.METHODS))
        self.assertNotIn("tests_jev", row)
        self.assertEqual(kbench_pilot.summarize([row])["methods"]["jev"]["end_to_end_found"], "0/1")


if __name__ == "__main__":
    unittest.main()
