"""Comparison fixtures are synthetic and never written as experiment outputs."""

import copy
from pathlib import Path
import unittest

from jevbisect.comparison import (
    align_jev_scores, replay_trace, simulate_weights, smoothed_fonte_weights,
    trace_from_pivots,
)
from jevbisect.data import load_dataset
from jevbisect.bisection import make_weights, simulate
from jevbisect.__main__ import parser
from jevbisect.questions import DEFAULT_MODEL, QUESTION_VERSION
from jevbisect.scoring import requests_for


class ComparisonTests(unittest.TestCase):
    def test_main_method_and_cli_default_to_pure_normalization(self):
        scores = [.1, .2, 0, .7]
        self.assertEqual(make_weights(scores), scores)
        self.assertEqual(smoothed_fonte_weights([1, 2, 0, 7]), scores)
        self.assertEqual(parser().parse_args(["simulate", "scores.json", "--bic", "A"]).uniform_mix, 0)
        self.assertEqual(parser().parse_args(["simulate", "scores.json", "--bic", "A", "--uniform-mix", ".2"]).uniform_mix, .2)
        self.assertEqual(simulate(list("ABCD"), scores, "A"), simulate(list("ABCD"), scores, "A", uniform_mix=0))
        with self.assertRaisesRegex(ValueError, "all-zero scores"):
            make_weights([0, 0])

    def setUp(self):
        self.dataset = load_dataset(Path(__file__).parents[1] / "examples/input.json")
        self.artifact = {
            "schema_version": 1, "order": "newest_first", "score_source": "jev",
            "model_requested": DEFAULT_MODEL, "question_version": QUESTION_VERSION,
            "issue": self.dataset["issue"],
            "commits": [
                {"sha": commit["sha"], "score": .4, "request_hash": key}
                for commit, _, key in requests_for(self.dataset)
            ],
        }

    def test_alignment_uses_sha_and_can_select_from_broader_artifact(self):
        self.artifact["commits"].reverse()
        self.artifact["commits"].append({"sha": "extra", "score": .3})
        rows = align_jev_scores(self.artifact, self.dataset)
        self.assertEqual([r["sha"] for r in rows], [c["sha"] for c in self.dataset["commits"]])

    def test_missing_or_changed_scores_never_silently_reduce_candidates(self):
        for change in ("missing", "request", "issue", "duplicate", "source", "model", "version"):
            artifact = copy.deepcopy(self.artifact)
            if change == "missing":
                artifact["commits"].pop()
            elif change == "request":
                artifact["commits"][0]["request_hash"] = "wrong"
            elif change == "issue":
                artifact["issue"]["description"] = "Different issue"
            elif change == "duplicate":
                artifact["commits"].append(artifact["commits"][0])
            elif change == "source":
                artifact["score_source"] = "synthetic"
            elif change == "model":
                artifact["model_requested"] = "another-model"
            else:
                artifact["question_version"] = "another-question"
            with self.subTest(change=change), self.assertRaises(ValueError):
                align_jev_scores(artifact, self.dataset)

    def test_fonte_votes_above_one_use_the_same_smoothing_formula(self):
        votes, eta = [8.0, 1.0, 0.0], .2
        weights = smoothed_fonte_weights(votes, eta)
        self.assertAlmostEqual(sum(weights), 1)
        self.assertAlmostEqual(weights[0], eta / 3 + (1 - eta) * 8 / 9)
        self.assertAlmostEqual(weights[2], eta / 3)
        self.assertEqual(weights, smoothed_fonte_weights([80, 10, 0], eta))

    def test_zero_mix_fonte_control_preserves_ratios_and_zero_weight_candidates(self):
        weights = smoothed_fonte_weights([8, 1, 0], uniform_mix=0)
        self.assertEqual(weights, [8 / 9, 1 / 9, 0])
        result = simulate_weights(list("ABC"), weights, "C")
        self.assertEqual(result["found_commit"], "C")
        self.assertEqual(replay_trace(list("ABC"), result)[-1]["remaining_after"], 1)

    def test_replay_matches_interval_reduction_and_original_pivots(self):
        commits = list("ABCDEFGH")
        result = trace_from_pivots(commits, "D", [4, 3])
        rows = replay_trace(commits, result)
        self.assertEqual([r["remaining_after"] for r in rows], [4, 1])
        self.assertEqual([r["outcome"] for r in rows], ["good", "bad"])
        found = simulate_weights(commits, smoothed_fonte_weights([1] * 8), "D")
        self.assertEqual(found["test_count"], 3)
        with self.assertRaises(ValueError):
            trace_from_pivots(commits, "D", [4])


if __name__ == "__main__":
    unittest.main()
