"""Analytical invariants; fixtures never become experimental observations."""

import math
import copy
import unittest

import numpy as np
import pandas as pd

from jevbisect.comparison import simulate_weights
from jevbisect.paper import (
    cost_table, decision_depths, paired_effects, smoothing_summary, smoothing_table,
)
from jevbisect.visualization import case_with_etas, jev_label


class PaperTests(unittest.TestCase):
    def test_eta_display_cases_preserve_saved_results_and_missing_scores(self):
        commits = list("ABCDE")
        weights = [1 / 5] * 5
        source = {"weights": weights, "scores": [.7, .1, .1, .05, .05], "bic_rank": 1,
                  "tests": 2, "trace": []}
        case = {"commits": commits, "bic": "A", "methods": {
            "Standard": {"weights": weights}, "Fonte": {"weights": weights}, "JevBisect": source}}
        original = copy.deepcopy(case)
        derived = case_with_etas(case, (0, .1, 1))
        self.assertEqual(case, original)
        self.assertEqual(list(derived["methods"]), ["Standard", "Fonte", *map(jev_label, (0, .1, 1))])
        for eta in (0, .1, 1):
            data = derived["methods"][jev_label(eta)]
            self.assertEqual(len(data["trace"]), data["tests"])
            self.assertEqual(data["trace"][-1]["remaining_after"], 1)
        self.assertEqual(derived["methods"][jev_label(1)]["weights"], weights)
        del case["methods"]["JevBisect"]
        missing = case_with_etas(case, (0, .1, 1))
        self.assertEqual(list(missing["methods"]), ["Standard", "Fonte"])
        self.assertEqual(len(missing["plot_method_order"]), 5)

    def test_counterfactual_depths_match_independent_oracle_simulations(self):
        for weights in ([1], [0, 0, 0, 0, 0], [0, 9, 0, 0, 1], [1, 2, 5, 3, 8, 0, 0]):
            commits = [str(i) for i in range(len(weights))]
            actual = [simulate_weights(commits, weights, bic)["test_count"] for bic in commits]
            self.assertEqual(decision_depths(weights), actual)
            self.assertLessEqual(max(actual), len(weights) - 1)
        for n in range(1, 65):
            depths = decision_depths([1] * n, midpoint=True)
            self.assertEqual(max(depths), math.ceil(math.log2(n)))
        for weights in ([], [-1, 1], [float("nan"), 1]):
            with self.assertRaises(ValueError):
                decision_depths(weights)

    def test_paired_bootstrap_uses_differences_and_preserves_zero_baseline(self):
        frame = pd.DataFrame({"project": ["A", "A", "B"], "standard_tests": [4, 2, 3],
                              "fonte_tests": [4, 2, 3], "jev_tests": [2, 1, 2]})
        effects = paired_effects(frame, samples=200, seed=7)
        pd.testing.assert_frame_equal(effects, paired_effects(frame, samples=200, seed=7))
        zero = effects.iloc[0]
        self.assertEqual(zero.mean_checks_saved, 0)
        self.assertEqual(zero.bug_bootstrap_low, 0)
        self.assertEqual(zero.project_bootstrap_high, 0)
        jev = effects.iloc[1]
        self.assertEqual(jev.wins, 3)
        self.assertAlmostEqual(jev.mean_checks_saved, 4 / 3)
        single = paired_effects(frame.iloc[:1], samples=100)
        self.assertTrue(single.bug_bootstrap_low.isna().all())
        self.assertTrue(single.project_bootstrap_low.isna().all())

    def test_costs_distinguish_missing_measurements_and_no_time_savings(self):
        frame = pd.DataFrame({"bug": ["A", "B", "C"], "candidate_count": [4] * 3,
                              "standard_tests": [3, 3, 3], "fonte_tests": [2, 2, 2],
                              "jev_tests": [1, 3, 2], "jev_input_tokens": [1e6, 1e6, np.nan],
                              "jev_scoring_seconds": [10, 10, np.nan]})
        costs = cost_table(frame, .042)
        self.assertAlmostEqual(costs.iloc[0].successful_evidence_cost_usd, .042)
        self.assertEqual(costs.iloc[0].serial_break_even_check_seconds, 5)
        self.assertTrue(pd.isna(costs.iloc[1].serial_break_even_check_seconds))
        self.assertEqual(costs.iloc[1].break_even_status, "no break-even with positive overhead")
        self.assertTrue(pd.isna(costs.iloc[2].successful_evidence_cost_usd))
        self.assertEqual(costs.iloc[2].break_even_status, "timing unavailable")

    def test_pure_uniform_sensitivity_recovers_midpoint_for_every_target(self):
        cases = {}
        for target in range(9):
            commits = list("ABCDEFGHI")
            standard = decision_depths([1] * 9, midpoint=True)[target]
            cases[str(target)] = {"commits": commits, "bic": commits[target], "bic_index": target, "methods": {
                "Standard": {"tests": standard, "weights": [1 / 9] * 9},
                "Fonte": {"scores": [3, 8, 0, 0, 2, 4, 1, 0, 0], "tests": standard},
                "JevBisect": {"scores": [.1, .9, 0, .1, .4, 0, .2, .3, 0]}}}
        sweep = smoothing_table(cases, cases.keys(), [0, .05, .2, 1])
        uniform = sweep[sweep.uniform_mix.eq(1)]
        self.assertTrue(uniform.checks.eq(uniform.standard_checks).all())
        self.assertTrue(uniform.worst_case_checks.eq(uniform.standard_worst_case_checks).all())
        summary = smoothing_summary(sweep)
        self.assertTrue(summary.bugs.eq(9).all())
        self.assertTrue((summary.wins_vs_standard + summary.ties_vs_standard + summary.losses_vs_standard).eq(9).all())
        self.assertTrue(summary[summary.uniform_mix.eq(1)].mean_checks_saved_vs_standard.eq(0).all())
        with self.assertRaises(ValueError):
            smoothing_summary(sweep.iloc[1:])
        for grid in ([], [0, 0], [float("nan")], [-.1], [1.1]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                smoothing_table(cases, cases.keys(), grid)


if __name__ == "__main__":
    unittest.main()
