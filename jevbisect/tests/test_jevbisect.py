from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import httpx2
from typesafe_sdk import RetryPolicy, TypeSafeClient

from jevbisect.__main__ import main
from jevbisect.bisection import make_weights, search, select_pivot, simulate
from jevbisect.data import load_dataset, prepare_fonte, read_json, validate_dataset, write_json
from jevbisect.questions import DEFAULT_MODEL, QUESTION_ID, make_request
from jevbisect.scoring import score_dataset

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class BisectionTests(unittest.TestCase):
    def test_power_and_recency_before_uniform_mixing(self):
        scores = [0.5, 1, 0, 0.5]
        self.assertEqual(make_weights(scores), make_weights(scores, weighting="direct"))
        for name, raw in [("squared-recency", [0.25, 2**-0.5, 0, 0.125]),
                          ("cubic-recency", [0.125, 0.5, 0, 0.03125])]:
            for mix in [0, .15, 1]:
                weights = make_weights(scores, mix, weighting=name)
                for actual, value in zip(weights, raw, strict=True):
                    self.assertAlmostEqual(actual, (1 - mix) * value / sum(raw) + mix / 4)
            self.assertEqual(make_weights([1e-200, 0], weighting=name), [1, 0])
            with self.assertRaisesRegex(ValueError, "all-zero"):
                make_weights([0, 0], weighting=name)
            self.assertEqual(make_weights([0, 0], .1, weighting=name), [.5, .5])
        with self.assertRaisesRegex(ValueError, "Unknown weighting"):
            make_weights(scores, weighting="unknown")

    def test_recency_is_fixed_and_retains_every_target(self):
        scores = [0, .1, .9, .5, 0, .4, .3, 0, .2]
        commits = list("ABCDEFGHI")
        for name, a, b in [("squared-recency", 2, .5), ("cubic-recency", 3, 1)]:
            raw = [s**a / r**b for r, s in enumerate(scores, 1)]
            for target in commits:
                result = simulate(commits, scores, target, weighting=name)
                self.assertEqual(result["weighting"], name)
                self.assertEqual(result["weighted"]["found_commit"], target)
                self.assertEqual(result["weighted"], search(commits, raw, lambda sha: sha <= target))

    def test_weighting_cli(self):
        example = EXAMPLES / "scores.json"
        target = read_json(example)["commits"][0]["sha"]
        with redirect_stdout(io.StringIO()) as output:
            main(["simulate", str(example), "--bic", target, "--weighting", "cubic-recency"])
        report = json.loads(output.getvalue())
        self.assertEqual(report["weighting"], "cubic-recency")
        self.assertEqual(report["weighted"]["found_commit"], target)

    def test_uniform_matches_midpoint_search_for_every_target(self):
        for size in range(1, 45):
            commits = [f"c{i}" for i in range(size)]
            for target in range(size):
                expected, bad, good = [], 0, size
                while good - bad > 1:
                    pivot = (bad + good) // 2
                    expected.append(pivot)
                    if pivot <= target:
                        bad = pivot
                    else:
                        good = pivot
                result = simulate(commits, [0.0] * size, commits[target], uniform_mix=1)
                self.assertEqual(result["weighted"]["found_commit"], commits[target])
                self.assertEqual([r["index"] for r in result["weighted"]["trace"]], expected)
                self.assertEqual(result["tests_saved"], 0)

    def test_long_uniform_intervals_resolve_ties_at_the_earlier_midpoint(self):
        # Observed on Closure-128b and in subintervals of Closure-2b and Closure-30b.
        for n, lo, hi in ((361, 0, 361), (514, 0, 257), (450, 225, 450)):
            self.assertEqual(select_pivot([1/n] * n, lo, hi), (lo + hi) // 2)

    def test_dominant_weight_does_not_hide_the_small_ones(self):
        # The best split isolates the heavy commit; the rest differ only by tiny weights.
        self.assertEqual(select_pivot([1e-20] * 9 + [1.0]), 9)
        self.assertEqual(select_pivot([1.0] + [1e-20] * 9), 1)
        commits = [f"c{i:02d}" for i in range(40)]
        weights = [1e-20] * 39 + [1.0]
        result = search(commits, weights, lambda sha: True)
        self.assertEqual((result["found_commit"], result["test_count"]), ("c39", 1))
        # With the heavy commit in the middle, the sides are compared with each other.
        self.assertEqual(select_pivot([1e-20, 1.0, 3e-20]), 2)
        self.assertEqual(select_pivot([3e-20, 1.0, 1e-20]), 1)

    def test_pivot_matches_exact_arithmetic_including_real_ties(self):
        rng = random.Random(5)
        for _ in range(3000):
            size = rng.randint(2, 14)
            kind = rng.choice(["small", "steep"])
            raw = [rng.randint(0, 6) if kind == "small" else rng.choice([0, 1, 7, 10**9])
                   for _ in range(size)]
            if kind == "steep":  # One dominant weight; two would differ by less than a double.
                raw[rng.randrange(size)] = 10**25
            if not any(raw):
                raw[0] = 1
            total = sum(raw)
            weights = [value / total for value in raw]
            lo = rng.randint(0, size - 2)
            hi = rng.randint(lo + 2, size)
            active = raw[lo:hi]
            if not any(active) or len(set(active)) == 1:
                expected = (lo + hi) // 2
            else:
                expected = min(range(lo + 1, hi),
                               key=lambda p: (abs(sum(raw[lo:p]) - sum(raw[p:hi])), p))
            self.assertEqual(select_pivot(weights, lo, hi), expected, (raw, lo, hi))

    def test_weighted_search_finds_even_zero_scored_targets(self):
        rng = random.Random(12)
        for size in range(2, 30):
            commits = [f"c{i}" for i in range(size)]
            scores = [rng.choice([0.0, rng.random(), 1.0]) for _ in commits]
            if not any(scores):
                scores[-1] = 1.0
            for target in range(size):
                for eta in (0, .2):
                    result = simulate(commits, scores, commits[target], uniform_mix=eta)
                    self.assertEqual(result["weighted"]["found_commit"], commits[target])
                    pivots = [row["index"] for row in result["weighted"]["trace"]]
                    self.assertEqual(len(set(pivots)), len(pivots))
                    self.assertLessEqual(len(pivots), size - 1)

    def test_zero_mix_preserves_ratios_zeros_and_search_paths(self):
        scores = [.05, .10, 0, .35]
        weights = make_weights(scores, uniform_mix=0)
        self.assertEqual(weights, [.1, .2, 0, .7])
        self.assertEqual(weights, make_weights([.1, .2, 0, .7], uniform_mix=0))
        for target in range(4):
            oracle = lambda sha: int(sha) <= target
            commits = list("0123")
            self.assertEqual(search(commits, scores, oracle), search(commits, weights, oracle))

    def test_zero_mass_interval_uses_midpoint_without_changing_weights(self):
        weights = [1, 0, 0, 0, 0, 0]
        self.assertEqual(select_pivot(weights, bad=1, good=6), 3)
        result = search(list("ABCDEF"), weights, lambda sha: sha <= "D")
        self.assertEqual(result["found_commit"], "D")
        self.assertEqual([r["index"] for r in result["trace"]], [1, 3, 4])
        self.assertEqual(weights, [1, 0, 0, 0, 0, 0])

    def test_all_zero_scores_require_explicit_positive_mixing(self):
        with self.assertRaisesRegex(ValueError, "all-zero scores"):
            make_weights([0, 0, 0], uniform_mix=0)
        self.assertEqual(make_weights([0, 0, 0], uniform_mix=.2), [1 / 3] * 3)

    def test_weighted_example_saves_a_test(self):
        scores = [.05, .05, .10, .50, .10, .10, .05, .05]
        result = simulate(list("ABCDEFGH"), scores, "D")
        self.assertEqual([r["index"] for r in result["weighted"]["trace"]], [4, 3])
        self.assertEqual(result["tests_saved"], 1)

    def test_invalid_scores_and_unknown_outcomes_are_not_answers(self):
        for value in [-1, 2, float("nan"), float("inf"), True, "0.5"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                make_weights([value])
        for mix in [-1, float("nan"), float("inf"), 1.1]:
            with self.assertRaises(ValueError):
                make_weights([.5], mix)
        with self.assertRaises(ValueError):
            search(["a", "b"], [1, 1], lambda sha: None)
        with self.assertRaises(ValueError):
            select_pivot([1])
        for value in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                select_pivot([0, value])
            with self.assertRaises(ValueError):
                search(["a", "b"], [0, value], lambda sha: False)

    def test_missing_or_ambiguous_bic_fails(self):
        for bic in ["absent", "abc", ""]:
            with self.assertRaises(ValueError):
                simulate(["abc1", "abc2"], [.4, .6], bic)
        result = simulate(["abc1", "xyz2"], [0, 1], "abc")
        self.assertEqual(result["bic"], "abc1")


class DataTests(unittest.TestCase):
    def test_input_rejects_duplicate_ids_and_unspecified_order(self):
        dataset = load_dataset(EXAMPLES / "input.json")
        dataset["commits"].append(dataset["commits"][0])
        with self.assertRaises(ValueError):
            validate_dataset(dataset)
        dataset = load_dataset(EXAMPLES / "input.json")
        del dataset["order"]
        with self.assertRaises(ValueError):
            validate_dataset(dataset)

    def test_fonte_adapter_uses_history_order_and_reports_missing_diffs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            core = root / "data/Defects4J/core/Test-1b"
            base = root / "data/Defects4J/baseline/Test-1b"
            core.mkdir(parents=True)
            (base / "commits").mkdir(parents=True)
            (core / "commits.log").write_text("ccc\nbbb\naaa\n")
            (base / "br_short.txt").write_text("Failure")
            (base / "br_long.txt").write_text("Observed behavior")
            write_json(base / "commits/1.json", {"sha": "aaa", "log": "Old", "commit": "first"})
            write_json(base / "commits/2.json", {"sha": "ccc", "log": "New", "commit": "second"})
            write_json(base / "commits/3.json", {"sha": "ccc", "log": "New", "commit": "third"})
            dataset = prepare_fonte(root, "Test-1b", fonte_filter=False, diff_source="stored")
            self.assertEqual([row["sha"] for row in dataset["commits"]], ["ccc", "aaa"])
            self.assertEqual(dataset["commits"][0]["diff"], "second\n\nthird")
            self.assertEqual(dataset["source"]["missing_diff_commits"], ["bbb"])
            limited = prepare_fonte(root, "Test-1b", issue={"title": "Override"}, limit=1,
                                    fonte_filter=False, diff_source="stored")
            self.assertEqual(limited["issue"]["title"], "Override")
            self.assertEqual(limited["source"]["omitted_by_limit"], 1)

    def test_payload_uses_only_issue_and_commit_evidence(self):
        dataset = load_dataset(EXAMPLES / "input.json")
        dataset["issue"]["bic"] = "secret-label"
        dataset["commits"][0]["is_bic"] = True
        payload = make_request(dataset["issue"], dataset["commits"][0])
        self.assertEqual(set(payload["state"]), {"issue", "candidate"})
        self.assertEqual(set(payload["state"]["candidate"]), {"message", "diff"})
        self.assertNotIn("secret-label", json.dumps(payload))
        self.assertNotIn("is_bic", json.dumps(payload))

    def test_truncation_is_explicit_and_changes_the_actual_payload(self):
        dataset = load_dataset(EXAMPLES / "input.json")
        commit = dict(dataset["commits"][0], diff="HEAD" + "x" * 1000 + "TAIL")
        full = make_request(dataset["issue"], commit)
        short = make_request(dataset["issue"], commit, max_diff_chars=128)
        self.assertEqual(full["state"]["candidate"]["diff"], commit["diff"])
        candidate = short["state"]["candidate"]
        self.assertTrue(candidate["diff_truncated"])
        self.assertEqual(len(candidate["diff"]), 128)
        self.assertTrue(candidate["diff"].startswith("HEAD"))
        self.assertTrue(candidate["diff"].endswith("TAIL"))


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.dataset = load_dataset(EXAMPLES / "input.json")
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.cache = Path(self.temporary.name)

    @staticmethod
    def client(handler):
        return TypeSafeClient(
            api_key="offline-test-key", transport=httpx2.MockTransport(handler),
            compression=False, retry=RetryPolicy(max_retries=0),
        )

    @staticmethod
    def answer(score=.6):
        return httpx2.Response(200, json={
            "model": DEFAULT_MODEL,
            "answers": {QUESTION_ID: {"type": "noul", "noul": score}},
            "usage": {"input_tokens": 123, "output_tokens": 5},
        })

    def test_real_sdk_serialization_and_cache_without_network(self):
        received = []

        def handler(request):
            received.append(json.loads(request.content))
            return self.answer()

        with self.client(handler) as client:
            result = score_dataset(self.dataset, self.cache, client=client)
        self.assertEqual(received[0], make_request(self.dataset["issue"], self.dataset["commits"][0]))
        self.assertEqual(result["summary"], {"candidate_count": 3, "api_calls": 3, "cache_hits": 0})
        self.assertEqual([row["sha"] for row in result["commits"]],
                         [row["sha"] for row in self.dataset["commits"]])
        with patch("typesafe_sdk.TypeSafeClient", side_effect=AssertionError("unexpected API client")):
            again = score_dataset(self.dataset, self.cache)
        self.assertEqual(again["summary"]["cache_hits"], 3)
        entry = read_json(next(self.cache.glob("*.json")))
        self.assertEqual(entry["status"], "complete")
        self.assertIn("request", entry)
        self.assertIn("response", entry)

    def test_changed_evidence_invalidates_only_affected_cache_entry(self):
        received = []

        def handler(request):
            received.append(json.loads(request.content))
            return self.answer()

        with self.client(handler) as client:
            score_dataset(self.dataset, self.cache, client=client)
            self.dataset["commits"][0]["diff"] += "\n+new evidence"
            changed = score_dataset(self.dataset, self.cache, client=client)
            self.dataset["issue"]["description"] += " Additional symptom."
            new_issue = score_dataset(self.dataset, self.cache, client=client)
        self.assertEqual(changed["summary"]["api_calls"], 1)
        self.assertEqual(changed["summary"]["cache_hits"], 2)
        self.assertEqual(new_issue["summary"]["api_calls"], 3)

    def test_failure_is_recorded_and_resume_reuses_previous_successes(self):
        calls = []

        def fail_second(request):
            calls.append(request)
            return httpx2.Response(503, json={"error": "unavailable"}) if len(calls) == 2 else self.answer()

        with self.client(fail_second) as client:
            with self.assertRaises(RuntimeError):
                score_dataset(self.dataset, self.cache, client=client)
        entries = [read_json(path) for path in self.cache.glob("*.json")]
        self.assertEqual(sorted(row["status"] for row in entries), ["complete", "error"])
        self.assertNotIn("response", next(row for row in entries if row["status"] == "error"))
        with self.client(lambda request: self.answer()) as client:
            resumed = score_dataset(self.dataset, self.cache, client=client)
        self.assertEqual(resumed["summary"]["cache_hits"], 1)
        self.assertEqual(resumed["summary"]["api_calls"], 2)

    def test_bad_response_is_not_cached_as_a_score(self):
        with self.client(lambda request: self.answer(2)) as client:
            with self.assertRaises(RuntimeError):
                score_dataset(self.dataset, self.cache, client=client)
        entry = read_json(next(self.cache.glob("*.json")))
        self.assertEqual(entry["status"], "error")


class CliTests(unittest.TestCase):
    def test_zero_mix_simulation_uses_saved_scores_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "eta_zero.json"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(["simulate", str(EXAMPLES / "scores.json"),
                                       "--bic", "demo-inducing", "--uniform-mix", "0",
                                       "--output", str(report)]), 0)
            result = read_json(report)
            self.assertEqual(result["uniform_mix"], 0)
            self.assertEqual(result["weighted"]["found_commit"], "demo-inducing")

    def test_preview_and_synthetic_simulation_are_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            preview = Path(directory) / "requests.jsonl"
            report = Path(directory) / "simulation.json"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(["preview", str(EXAMPLES / "input.json"),
                                       "--output", str(preview)]), 0)
                self.assertEqual(main(["simulate", str(EXAMPLES / "scores.json"),
                                       "--bic", "demo-inducing", "--output", str(report)]), 0)
            requests = [json.loads(line) for line in preview.read_text().splitlines()]
            self.assertEqual(len(requests), 3)
            simulation = read_json(report)
            self.assertEqual(simulation["weighted"]["found_commit"], "demo-inducing")
            self.assertEqual(simulation["score_source"], "synthetic_handwritten_example_not_jev")


if __name__ == "__main__":
    unittest.main()
