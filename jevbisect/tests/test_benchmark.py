from argparse import ArgumentParser, Namespace
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx2
from typesafe_sdk import TypeSafeClient

from jevbisect.benchmark import (Budget, BudgetExceeded, DEFAULT_LABELS, RESERVED_TOKENS_PER_CALL,
                                 check_labels, format_dry_run, label_id, labels_path, main, run_requests)
from jevbisect.benchmark_report import paired_statistics, write_report
from jevbisect.data import load_dataset, read_json, write_json
from jevbisect.questions import DEFAULT_MODEL, QUESTION_ID


class StatisticsTests(unittest.TestCase):
    def test_report_exports_plots_and_coverage_without_imputing_failed_bugs(self):
        rows = [
            {"bug": "Test-1b", "project": "Test", "status": "complete", "standard_tests": 5,
             "fonte_tests": 4, "jev_tests": 2, "fonte_rank": 2, "jev_rank": 1, "context_limit_errors": 0},
            {"bug": "Other-1b", "project": "Other", "status": "incomplete", "standard_tests": 8,
             "fonte_tests": 6, "fonte_rank": 4, "context_limit_errors": 1},
        ]
        manifest = {"model": DEFAULT_MODEL, "question_version": "synthetic-fixture",
                    "uniform_mix": 0, "max_diff_chars": None, "fonte": {}}
        with tempfile.TemporaryDirectory(prefix="jevbisect-synthetic-report-test-") as d:
            root = Path(d)
            write_report(root, manifest, rows)
            stats = read_json(root / "statistics.json")
            self.assertEqual(stats["complete_bugs"], 1)
            self.assertEqual(stats["context_limit_affected_bugs"], 1)
            self.assertEqual(stats["all_bugs"]["methods"]["Fonte"]["mean_tests"], 4)
            self.assertEqual(len(list(root.glob("*.png"))), 3)
            self.assertIn("Other,1,0,1", (root / "coverage_by_project.csv").read_text())

    def test_paired_statistics_exclude_incomplete_cases_from_both_methods(self):
        rows = [
            {"status": "complete", "standard_tests": 5, "fonte_tests": 4, "jev_tests": 2,
             "fonte_rank": 2, "jev_rank": 1},
            {"status": "complete", "standard_tests": 3, "fonte_tests": 1, "jev_tests": 2,
             "fonte_rank": 1, "jev_rank": 4},
            {"status": "incomplete", "standard_tests": 100, "fonte_tests": 100},
        ]
        result = paired_statistics(rows)
        self.assertEqual(result["bugs"], 2)
        self.assertEqual(result["methods"]["Fonte"]["mean_tests"], 2.5)
        self.assertEqual(result["methods"]["JevBisect"]["mrr"], .625)
        self.assertEqual(result["jev_vs_fonte"]["mean_tests_saved"], .5)
        self.assertEqual(result["jev_vs_fonte"]["wins"], 1)
        self.assertEqual(result["jev_vs_fonte"]["losses"], 1)

    def test_empty_and_zero_test_cohorts_are_explicit(self):
        self.assertEqual(paired_statistics([])["bugs"], 0)
        result = paired_statistics([{"status": "complete", "standard_tests": 0, "fonte_tests": 0,
                                     "jev_tests": 0, "fonte_rank": 1, "jev_rank": 1}])
        self.assertIsNone(result["jev_vs_fonte"]["total_test_reduction_fraction"])
        self.assertIsNone(result["jev_vs_fonte"]["mean_tests_saved_bootstrap_95ci"])


class BudgetTests(unittest.TestCase):
    def test_failed_attempt_is_reserved_and_resumed_ledger_is_counted(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "ledger.jsonl"
            budget = Budget(path, .003)
            budget.reserve()
            with self.assertRaises(BudgetExceeded):
                budget.reserve()
            budget.finish("test", "key", error=ValueError("failed"))
            resumed = Budget(path, .003)
            self.assertEqual(resumed.summary()["accounted_tokens"], RESERVED_TOKENS_PER_CALL)
            with self.assertRaises(BudgetExceeded):
                resumed.reserve()

    def test_no_call_can_start_when_budget_is_smaller_than_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            budget = Budget(Path(d) / "ledger.jsonl", .0001)
            with self.assertRaises(BudgetExceeded):
                budget.reserve()
            self.assertEqual(budget.summary()["successful_api_calls"], 0)


class BatchScoringTests(unittest.TestCase):
    def test_transient_status_is_retried_and_each_attempt_is_budgeted(self):
        dataset = load_dataset(Path(__file__).parents[1] / "examples/input.json")
        dataset["commits"] = dataset["commits"][:1]
        calls = []

        def handler(request):
            calls.append(request)
            if len(calls) == 1:
                return httpx2.Response(429, json={"error": "rate limited"})
            return httpx2.Response(200, json={"model": DEFAULT_MODEL,
                "answers": {QUESTION_ID: {"type": "noul", "noul": .5}},
                "usage": {"input_tokens": 100, "output_tokens": 0}})

        def client(**kwargs):
            return TypeSafeClient(api_key="offline-test-key", transport=httpx2.MockTransport(handler),
                                  compression=False, **kwargs)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "input.json"
            write_json(path, dataset)
            args = Namespace(output_dir=root, cache_dir=root / "cache", model=DEFAULT_MODEL,
                             max_diff_chars=None, max_cost_usd=1.0, workers=1)
            manifest = {"entries": [{"status": "prepared", "bug": "Test-1b", "input_path": str(path)}]}
            with patch("typesafe_sdk.TypeSafeClient", side_effect=client), \
                    patch("jevbisect.benchmark.time.sleep"), redirect_stdout(io.StringIO()):
                run_requests(args, manifest)
            self.assertEqual(len(calls), 2)
            self.assertEqual(read_json(root / "request_failures.json"), [])
            self.assertEqual(read_json(root / "run_usage.json")["accounted_tokens"],
                             RESERVED_TOKENS_PER_CALL + 100)

    def test_context_error_isolated_and_resume_reuses_other_completed_requests(self):
        dataset = load_dataset(Path(__file__).parents[1] / "examples/input.json")
        failed_message = dataset["commits"][1]["message"]
        received = []
        fail = [True]

        def handler(request):
            payload = json.loads(request.content)
            received.append(payload)
            if fail[0] and payload["state"]["candidate"]["message"] == failed_message:
                return httpx2.Response(400, json={"detail": {"error_type": "max_tokens_exceeded"}})
            return httpx2.Response(200, json={
                "model": DEFAULT_MODEL,
                "answers": {QUESTION_ID: {"type": "noul", "noul": .5}},
                "usage": {"input_tokens": 100, "output_tokens": 0},
            })

        def client(**kwargs):
            return TypeSafeClient(api_key="offline-test-key", transport=httpx2.MockTransport(handler),
                                  compression=False, **kwargs)

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            path = root / "input.json"
            write_json(path, dataset)
            args = Namespace(output_dir=root, cache_dir=root / "cache", model=DEFAULT_MODEL,
                             max_diff_chars=None, max_cost_usd=1.0, workers=2)
            manifest = {"entries": [{"status": "prepared", "bug": "Test-1b", "input_path": str(path)}]}
            with patch("typesafe_sdk.TypeSafeClient", side_effect=client), redirect_stdout(io.StringIO()):
                run_requests(args, manifest)
                failures = read_json(root / "request_failures.json")
                self.assertEqual(len(failures), 1)
                self.assertIn("max_tokens_exceeded", failures[0]["error"])
                self.assertEqual(len(received), 3)
                fail[0] = False
                run_requests(args, manifest)
            self.assertEqual(len(received), 4)
            self.assertEqual(read_json(root / "request_failures.json"), [])
            usage = read_json(root / "run_usage.json")
            self.assertEqual(usage["successful_api_calls"], 3)
            self.assertEqual(usage["failed_or_unknown_usage_calls"], 1)


class LabelSelectionTests(unittest.TestCase):
    """Synthetic label paths; no Fonte data is read."""

    def check(self, fonte_root, labels, output_dir, given):
        parser = ArgumentParser()
        args = Namespace(fonte_root=fonte_root, labels=labels, output_dir=output_dir)
        with redirect_stderr(io.StringIO()):
            check_labels(parser, args, given)

    def test_default_labels_follow_fonte_root(self):
        root = Path("/synthetic/fonte")
        self.assertEqual(labels_path(Namespace(fonte_root=root, labels=None)), root / DEFAULT_LABELS)
        self.assertEqual(labels_path(Namespace(fonte_root=root)), root / DEFAULT_LABELS)

    def test_other_label_list_needs_its_own_output_directory(self):
        with tempfile.TemporaryDirectory(prefix="jevbisect-labels-test-") as d:
            root, out, other = Path(d) / "fonte", Path(d) / "out", Path(d) / "extension.csv"
            out.mkdir()
            self.check(root, None, out, False)
            with self.assertRaises(SystemExit):
                self.check(root, other, out, False)
            self.check(root, other, out, True)

    def test_existing_output_directory_keeps_its_label_list(self):
        with tempfile.TemporaryDirectory(prefix="jevbisect-labels-test-") as d:
            root, out, other = Path(d) / "fonte", Path(d) / "out", Path(d) / "extension.csv"
            out.mkdir()
            # Manifests written before --labels existed used the default list.
            write_json(out / "manifest.json", {"model": DEFAULT_MODEL})
            self.check(root, None, out, True)
            with self.assertRaises(SystemExit):
                self.check(root, other, out, True)
            write_json(out / "manifest.json", {"labels": label_id(other)})
            self.check(root, other, out, True)
            with self.assertRaises(SystemExit):
                self.check(root, None, out, True)


class DryRunTests(unittest.TestCase):
    """Synthetic manifest entries; no Fonte data or model calls."""

    manifest = {
        "labels": "synthetic.csv", "model": DEFAULT_MODEL, "question_version": "synthetic",
        "diff_policy": None, "context_policy": None, "total_bugs": 2, "prepared_bugs": 1,
        "candidate_requests": 3, "cached_requests": 1, "uncached_requests": 2,
        "entries": [
            {"bug": "Test-1b", "status": "prepared", "history_count": 9, "candidate_count": 3,
             "cached_requests": 1, "uncached_requests": 2, "uncached_request_bytes": 3_000_000,
             "largest_request_bytes": 1_600_000, "truncated_diffs": 0, "standard_tests": 2,
             "fonte_tests": 1, "fonte_rank": 1},
            {"bug": "Test-2b", "status": "preparation_error", "error": "ValueError: synthetic"},
        ],
    }

    def test_summary_lists_errors_and_estimates_only_uncached_bytes(self):
        text = format_dry_run(self.manifest, price_per_million=1.0)
        self.assertIn("DRY RUN", text)
        self.assertIn("Test-2b: ValueError: synthetic", text)
        self.assertIn("1/2 bugs prepared; 3 requests, 1 cached, 2 to send (3,000,000 bytes)", text)
        # 3,000,000 bytes / 3 bytes per token = 1M tokens at $1/M; high uses 2 bytes per token.
        self.assertIn("~$1.0000", text)
        self.assertIn("high $1.5000", text)
        self.assertIn(f"hard bound ${2 * RESERVED_TOKENS_PER_CALL / 1e6:.4f}", text)

    def test_local_backend_summary_has_no_price(self):
        self.assertNotIn("cost", format_dry_run(self.manifest, price_per_million=None))

    def test_dry_run_rejects_scoring_flags(self):
        for flag in ("--run-jev", "--reuse-prepared"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                main(["--dry-run", flag, "--max-cost-usd", "1"])


if __name__ == "__main__":
    unittest.main()
