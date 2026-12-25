"""Synthetic model comparisons stay in temporary directories, without model calls."""

from argparse import Namespace
import copy
import json
from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from jevbisect.benchmark import collect_results
from jevbisect.comparison import simulate_weights
from jevbisect.data import read_json, write_json
from jevbisect.git_diff import GIT_POLICY
from jevbisect.model_comparison import CLEF_METHOD, CLEF_MODEL, load_model_comparison, method_summary
from jevbisect.paper import export_paper_evaluation
from jevbisect.questions import DEFAULT_MODEL, QUESTION_ID, QUESTION_VERSION, SYMPTOM_VERSION
from jevbisect.scoring import requests_for
from jevbisect.visualization import case_with_etas, load_cases, plot_case, plot_overview, plot_progress, write_explorer


def write_run(root, backend="typesafe", incomplete=(), issue_suffix="", votes=None, usage=True,
              question_version=QUESTION_VERSION):
    """Save real-format synthetic scores and derive traces using the production collector."""
    root = Path(root)
    model = CLEF_MODEL if backend == "ollama" else DEFAULT_MODEL
    args = Namespace(output_dir=root, cache_dir=root / "cache", model=model,
                     max_diff_chars=None, uniform_mix=0)
    manifest = {"model": model, "backend": backend, "question_version": question_version,
                "uniform_mix": 0, "max_diff_chars": None, "fonte": {"formula": "synthetic"},
                "fonte_filtering": True, "entries": [], "total_bugs": 3}
    if backend != "ollama":
        manifest["price_per_million_input_tokens_usd"] = .042
    for bug in ("Alpha-1b", "Alpha-2b", "Beta-1b"):
        dataset = {"schema_version": 1, "order": "newest_first", "source": {},
                   "issue": {"title": bug + issue_suffix, "description": "synthetic fixture"},
                   "commits": [{"sha": str(i), "message": f"fixture {i}", "diff": f"+line{i}"}
                               for i in range(4)]}
        folder = root / "bugs" / bug
        write_json(folder / "input.json", dataset)
        commits, bic = [c["sha"] for c in dataset["commits"]], "1"
        native_votes = votes or [1, 4, 2, 1]
        source = {"commits": commits, "bic": bic, "votes": native_votes,
                  "standard": simulate_weights(commits, [.25] * 4, bic),
                  "fonte": simulate_weights(commits, native_votes, bic)}
        write_json(folder / "fonte.json", source)
        for i, (_, request, key) in enumerate(requests_for(dataset, model, question_version=question_version)):
            if bug in incomplete and i == 0:
                continue
            score = ([.1, .7, .1, .1] if backend == "ollama" else [.4, .1, .1, .4])[i]
            write_json(args.cache_dir / f"{key}.json", {
                "status": "complete", "backend": backend, "request": request, "request_hash": key,
                "elapsed_seconds": .1, "response": {"model": model,
                    "answers": {QUESTION_ID: {"type": "noul", "noul": score}},
                    "usage": {"input_tokens": 20} if usage else {}}})
        manifest["entries"].append({"bug": bug, "project": bug.split("-")[0], "status": "prepared",
                                    "input_path": str(folder / "input.json"), "candidate_count": 4,
                                    "standard_tests": source["standard"]["test_count"],
                                    "fonte_tests": source["fonte"]["test_count"], "fonte_rank": 1})
    write_json(root / "manifest.json", manifest)
    pd.DataFrame(collect_results(args, manifest)).to_csv(root / "per_bug.csv", index=False)
    return root


class ModelComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="jevbisect-synthetic-model-test-")
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(plt.close, "all")
        self.root = Path(self.temp.name)

    def test_v2_benchmarks_replay_and_cannot_be_mixed_with_v1(self):
        jev = write_run(self.root / "jev", question_version=SYMPTOM_VERSION)
        local = write_run(self.root / "local", backend="ollama", question_version=SYMPTOM_VERSION)
        manifest, frame, _, _ = load_model_comparison(jev, local)
        self.assertEqual(manifest["question_version"], SYMPTOM_VERSION)
        self.assertTrue(frame.status.eq("complete").all())
        original = write_run(self.root / "original", backend="ollama")
        with self.assertRaisesRegex(ValueError, "question_version"):
            load_model_comparison(jev, original)

    def test_common_cohort_and_partial_diagnostics(self):
        jev = write_run(self.root / "jev", incomplete=("Beta-1b",))
        clef = write_run(self.root / "clef", "ollama", incomplete=("Alpha-2b",))
        manifest, frame, cases, status = load_model_comparison(jev, clef)
        self.assertEqual(frame.loc[frame.status.eq("complete"), "bug"].tolist(), ["Alpha-1b"])
        self.assertEqual(status.complete_bugs.tolist(), [2, 2])
        summary = method_summary(frame, manifest["methods"])
        self.assertEqual(summary.method.tolist(), ["Standard", "Fonte", "JevBisect", CLEF_METHOD])
        self.assertTrue(summary.bugs.eq(1).all())
        self.assertNotIn(CLEF_METHOD, cases["Alpha-2b"]["methods"])
        self.assertIn(CLEF_METHOD, cases["Beta-1b"]["methods"])
        self.assertNotIn("JevBisect", cases["Beta-1b"]["methods"])
        self.assertTrue(pd.isna(frame.set_index("bug").loc["Alpha-2b", "clef_tests"]))
        self.assertEqual(read_json(clef / "bugs/Alpha-1b/jev_scores.json")["score_source"], "ollama")
        derived = case_with_etas(cases["Alpha-2b"], (0, 1))
        self.assertEqual(len(derived["plot_method_order"]), 6)
        self.assertNotIn(CLEF_METHOD, derived["methods"])
        for fig in (plot_case(derived), plot_progress(derived), plot_overview(frame, cases=cases)):
            fig.canvas.draw()
        explorer = write_explorer(cases, manifest, self.root / "explorer.html").read_text()
        payload = json.loads(explorer.split('<script id="data" type="application/json">')[1].split('</script>')[0])
        self.assertEqual(payload["methods"], ["Standard", "Fonte", "JevBisect", CLEF_METHOD])
        self.assertEqual(payload["models"][CLEF_METHOD], CLEF_MODEL)

    def test_pending_model_keeps_existing_jev_aggregates(self):
        jev = write_run(self.root / "jev")
        manifest, frame, cases, status = load_model_comparison(jev, self.root / "missing")
        self.assertTrue(frame.status.eq("complete").all())
        self.assertTrue(frame.clef_status.eq("pending").all())
        self.assertTrue(frame.clef_tests.isna().all())
        self.assertNotIn(CLEF_METHOD, manifest["methods"])
        self.assertIn(CLEF_METHOD, case_with_etas(cases["Alpha-1b"])["plot_method_order"])
        self.assertTrue(pd.isna(status.iloc[1].complete_bugs))

    def test_wrong_model_evidence_and_baselines_are_rejected(self):
        jev = write_run(self.root / "jev")
        for name, kwargs, message in [("evidence", {"issue_suffix": "different"}, "evidence differ"),
                                       ("baseline", {"votes": [4, 1, 1, 1]}, "baselines differ")]:
            clef = write_run(self.root / name, "ollama", **kwargs)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                load_model_comparison(jev, clef)
        clef = write_run(self.root / "wrong", "ollama")
        manifest = read_json(clef / "manifest.json")
        manifest["model"] = "another-model"
        write_json(clef / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "Expected Ollama model"):
            load_model_comparison(jev, clef)

    def test_reject_mixed_patch_sources_even_if_visible_evidence_matches(self):
        jev = write_run(self.root / "jev")
        clef = write_run(self.root / "clef", "ollama")
        manifest = read_json(jev / "manifest.json")
        manifest["diff_policy"] = GIT_POLICY
        write_json(jev / "manifest.json", manifest)
        for path in jev.glob("bugs/*/input.json"):
            dataset = read_json(path)
            dataset["source"]["diff_policy"] = GIT_POLICY
            write_json(path, dataset)
        with self.assertRaisesRegex(ValueError, "diff_policy settings differ"):
            load_model_comparison(jev, clef)

    def test_empty_common_cohort_is_not_a_jev_fallback(self):
        jev = write_run(self.root / "jev")
        clef = write_run(self.root / "clef", "ollama", incomplete=("Alpha-1b", "Alpha-2b", "Beta-1b"))
        manifest, frame, cases, _ = load_model_comparison(jev, clef)
        self.assertFalse(frame.status.eq("complete").any())
        self.assertIn(CLEF_METHOD, manifest["methods"])
        self.assertTrue(method_summary(frame, manifest["methods"]).empty)
        plot_overview(frame, cases=cases).canvas.draw()
        with self.assertRaisesRegex(ValueError, "No complete paired results"):
            export_paper_evaluation(jev, manifest, frame, cases, self.root / "paper")

    def test_legacy_ollama_score_artifacts_remain_readable(self):
        jev = write_run(self.root / "jev")
        clef = write_run(self.root / "clef", "ollama")
        for path in clef.glob("bugs/*/jev_scores.json"):
            artifact = read_json(path)
            artifact["score_source"] = "jev"
            write_json(path, artifact)
        _, frame, _, _ = load_model_comparison(jev, clef)
        self.assertTrue(frame.status.eq("complete").all())

    def test_full_paper_export_has_four_methods_and_unknown_local_cost(self):
        jev = write_run(self.root / "jev", incomplete=("Beta-1b",))
        clef = write_run(self.root / "clef", "ollama", usage=False)
        manifest, frame, cases, _ = load_model_comparison(jev, clef)
        original = copy.deepcopy(cases)
        out = self.root / "paper"
        tables, figures = export_paper_evaluation(
            jev, manifest, frame, cases, out, mixes=(0, .1, .2, .5, 1), bootstrap_samples=20)
        self.assertEqual(cases, original)
        self.assertEqual(len(figures), 7)
        self.assertEqual(len(list(out.glob("*.pdf"))), 7)
        self.assertEqual(len(list(out.glob("*.png"))), 7)
        self.assertEqual(tables["checks_histogram"].columns.tolist(),
                         ["checks", "Standard", "Fonte", "JevBisect", CLEF_METHOD])
        self.assertTrue(tables["method_summary"].bugs.eq(2).all())
        effects = tables["paired_effects"]
        self.assertEqual(len(effects), 6)
        self.assertEqual(len(effects[effects.baseline.eq("JevBisect") & effects.method.eq(CLEF_METHOD)]), 1)
        self.assertEqual(set(tables["smoothing_summary"].method), {"Fonte", "JevBisect", CLEF_METHOD})
        local = tables["inference_costs"].query('backend == "ollama"')
        self.assertTrue(local.successful_evidence_cost_usd.isna().all())
        self.assertTrue(local.input_tokens.isna().all())
        self.assertTrue(local.scoring_seconds.notna().all())
        metadata = read_json(out / "metadata.json")
        self.assertEqual(metadata["scorers"][CLEF_METHOD]["model"], CLEF_MODEL)
        self.assertEqual(set(metadata["source_benchmarks"]), {"JevBisect", CLEF_METHOD})

    def test_standalone_ollama_paper_needs_no_cloud_price(self):
        clef = write_run(self.root / "clef", "ollama")
        manifest, frame, cases = load_cases(clef)
        tables, _ = export_paper_evaluation(clef, manifest, frame, cases, self.root / "paper",
                                            mixes=(0, 1), plot_mixes=(0,),
                                            sensitivity_plot_mixes=(0, 1), bootstrap_samples=10)
        self.assertIn(CLEF_METHOD, tables["method_summary"].method.tolist())
        self.assertTrue(tables["inference_costs"].successful_evidence_cost_usd.isna().all())


if __name__ == "__main__":
    unittest.main()
