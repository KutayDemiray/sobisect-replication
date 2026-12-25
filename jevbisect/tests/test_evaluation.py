"""Small offline checks for the expanded evaluation. No benchmark files required."""

import unittest

import pandas as pd

from reports.jevbisect.evaluate import (CUBIC, GRID, costs, per_method, replay,
                                       select_out_of_project)


class EvaluationTests(unittest.TestCase):
    def test_deduplication_latency_and_monetary_units(self):
        records = {
            "a": dict(tokens=1_000_000, elapsed=3, started="2026-11-01T12:00:01+00:00", gpu_mj=2_000_000),
            "b": dict(tokens=100, elapsed=2, started="2026-11-01T12:00:00+00:00", gpu_mj=1_600_000),
        }
        result, rows = costs("test", records, {"X": ["a", "b"], "Y": ["a"]}, .042)
        self.assertEqual(result["active_seconds"], 4)
        self.assertEqual(result["unique_seconds"], 5)
        self.assertEqual(result["per_pair_seconds"], 8)
        self.assertEqual([row["seconds"] for row in rows], [5, 3])
        self.assertAlmostEqual(result["unique_api_usd"], .0420042)
        self.assertAlmostEqual(result["per_pair_api_usd"], .0840042)
        self.assertAlmostEqual(result["gpu_kwh"], .001)
        records["a"]["gpu_mj"] = None
        self.assertIsNone(costs("test", records, {"X": ["a", "b"]}, 0)[0]["gpu_kwh"])

    def test_fold_excludes_the_whole_project_and_breaks_ties_deterministically(self):
        rows = []
        for bug, optimum in [("a1", (3, 1)), ("a2", (3, 1)), ("b1", (1, .5)), ("c1", (1, 0))]:
            for a, d in GRID:
                rows.append(dict(project=bug[0], bug=bug, power=a, decay=d,
                                 checks=1 if (a, d) == optimum else 5))
        result = select_out_of_project(pd.DataFrame(rows)).set_index("bug")
        self.assertEqual(len(result), 4)
        for bug in ("a1", "a2"):
            self.assertEqual((result.at[bug, "power"], result.at[bug, "decay"]), (1, 0))
        for bug in ("b1", "c1"):
            self.assertEqual((result.at[bug, "power"], result.at[bug, "decay"]), (3, 1))

    def test_bic_metrics_are_within_bug_with_ties_and_singletons(self):
        case = dict(bug="x", commits=list("abcd"), bic="b", bic_index=1)
        row = replay(case, "test", [.4, .25, .25, .1])
        self.assertEqual(row["rank"], 3)
        self.assertEqual(row["auc"], .5)
        self.assertAlmostEqual(row["brier"], .4**2 + .75**2 + .25**2 + .1**2)
        case.update(commits=["b"], bic_index=0)
        row = replay(case, "test", [1])
        self.assertIsNone(row["auc"])
        self.assertEqual(row["checks"], 0)

    def test_changing_fonte_votes_cannot_change_jev_policy(self):
        case = dict(bug="x", commits=list("abcd"), bic="a", bic_index=0,
                    methods={"Standard": {"tests": 2}, "JevBisect": {"tests": 2}})
        cases, keys = {"x": case}, {"x": case["commits"]}
        records = {"Jev": {k: {"score": .5} for k in case["commits"]}}
        results = []
        for votes, count in [([8, 1, 1, 1], 1), ([1, 1, 1, 8], 2)]:
            case["methods"]["Fonte"] = {"scores": votes, "tests": count}
            obs, grid, _ = per_method(cases, {"x": "X"}, keys, records, {})
            results.append((obs.set_index("method").loc[CUBIC], grid))
        pd.testing.assert_series_equal(results[0][0], results[1][0])
        pd.testing.assert_frame_equal(results[0][1], results[1][1])
