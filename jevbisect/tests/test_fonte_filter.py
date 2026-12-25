from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from jevbisect.__main__ import main
from jevbisect.data import prepare_fonte, read_json, write_json
from jevbisect.fonte_filter import filter_diff
from jevbisect.questions import make_request
from jevbisect.scoring import request_key


def diff(old, new=None):
    new = old if new is None else new
    return f"--- {old if old == '/dev/null' else 'a/' + old}\n" \
           f"+++ {new if new == '/dev/null' else 'b/' + new}\n-old\n+new\n"


class FileFilterTests(unittest.TestCase):
    def test_keeps_complete_relevant_sections_with_rename_and_deletion(self):
        renamed = diff("old name.java", "new name.java")
        deleted = diff("deleted.java", "/dev/null")
        unrelated = diff("other.java")
        filtered, details = filter_diff(renamed + unrelated + deleted,
                                        {"old name.java", "deleted.java"})
        self.assertEqual(filtered, renamed + deleted)
        self.assertEqual(details["kept_file_sections"], 2)
        self.assertEqual(details["original_file_sections"], 3)

    def test_git_sections_keep_metadata_and_recognize_new_files(self):
        new = 'diff --git a/new.java b/new.java\nnew file mode 100644\n' + diff("/dev/null", "new.java")
        rename = 'diff --git a/old.java b/renamed.java\nsimilarity index 100%\nrename from old.java\nrename to renamed.java\n'
        other = 'diff --git a/other.java b/other.java\n' + diff("other.java")
        filtered, _ = filter_diff(new + other + rename, {"new.java", "renamed.java"})
        self.assertEqual(filtered, new + rename)

    def test_git_metadata_only_rename_with_spaces_matches_both_paths(self):
        moved = ("diff --git a/old name.java b/new name.java\nsimilarity index 100%\n"
                 "rename from old name.java\nrename to new name.java\n")
        binary = "diff --git a/data file b/data file\nBinary files a/data file and b/data file differ\n"
        for path in ("old name.java", "new name.java"):
            self.assertEqual(filter_diff(moved + binary, {path})[0], moved)

    def test_unchanged_evidence_keeps_cache_key_and_filtered_evidence_changes_it(self):
        original = "\n" + diff("a.java") + diff("b.java")
        retained, _ = filter_diff(original, {"a.java", "b.java"})
        selected, _ = filter_diff(original, {"b.java"})
        issue = {"title": "Failure", "description": "Observed behavior"}
        commit = {"message": "Change", "diff": original}
        key = request_key(make_request(issue, commit))
        self.assertEqual(key, request_key(make_request(issue, dict(commit, diff=retained))))
        self.assertNotEqual(key, request_key(make_request(issue, dict(commit, diff=selected))))

    def test_unknown_format_or_no_matching_file_is_an_error(self):
        for text in ["unstructured diff", diff("other.java")]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                filter_diff(text, {"needed.java"})


class FonteImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.core = self.root / "data/Defects4J/core/Test-1b"
        self.base = self.root / "data/Defects4J/baseline/Test-1b"
        (self.core / "git").mkdir(parents=True)
        (self.base / "commits").mkdir(parents=True)
        self.ids = [char * 40 for char in "fedcba"]
        (self.core / "commits.log").write_text("\n".join(self.ids) + "\n")
        (self.base / "br_short.txt").write_text("Failure")
        (self.base / "br_long.txt").write_text("Observed behavior")
        rows, validation = [], []
        for sha in self.ids:
            write_json(self.base / "commits" / f"{sha}.json",
                       {"sha": sha, "log": "Message", "commit": diff("keep.java") + diff("other.java")})
            if sha == self.ids[0]:  # Unrelated to the failure-covered history.
                continue
            rows.append({"commit_hash": sha, "before_src_path": "keep.java", "after_src_path": "keep.java"})
            status = {"e": "U", "d": "C", "c": "E", "b": "N", "a": "U"}[sha[0]]
            validation.append(f"{sha[:7]},keep.java,{status}")
            if sha[0] == "a":
                # One unchanged file must not exclude a commit with another changed file.
                validation.append(f"{sha[:7]},other.java,C")
        pd.DataFrame(rows).to_pickle(self.core / "git/commits.pkl")
        (self.core / "git/validation.csv").write_text("\n".join(validation) + "\n")

    def test_stored_patches_match_fonte_exclusion_and_history_order(self):
        dataset = prepare_fonte(self.root, "Test-1b", diff_source="stored")
        self.assertEqual([row["sha"] for row in dataset["commits"]], self.ids[2:])
        self.assertTrue(all(row["diff"] == diff("keep.java") for row in dataset["commits"]))
        metadata = dataset["source"]["fonte_filtering"]
        self.assertEqual(metadata["suspicious_count"], 5)
        self.assertEqual(metadata["excluded_style_commits"], [self.ids[1]])
        limited = prepare_fonte(self.root, "Test-1b", limit=1, diff_source="stored")
        self.assertEqual(limited["commits"][0]["sha"], self.ids[2])
        self.assertEqual(limited["source"]["omitted_by_limit"], 3)

    def test_can_disable_all_filtering_or_only_stage2(self):
        unfiltered = prepare_fonte(self.root, "Test-1b", fonte_filter=False, diff_source="stored")
        self.assertEqual([r["sha"] for r in unfiltered["commits"]], self.ids)
        self.assertIn("other.java", unfiltered["commits"][0]["diff"])
        stage1 = prepare_fonte(self.root, "Test-1b", fonte_stage2=False, diff_source="stored")
        self.assertEqual([r["sha"] for r in stage1["commits"]], self.ids[1:])

    def test_missing_candidate_diff_fails_instead_of_changing_comparison(self):
        (self.base / "commits" / f"{self.ids[2]}.json").unlink()
        with self.assertRaisesRegex(ValueError, "lack stored diffs"):
            prepare_fonte(self.root, "Test-1b", diff_source="stored")

    def test_cli_switch_and_default_are_offline(self):
        for flags, expected in [([], 4), (["--no-fonte-filter"], 6)]:
            output = self.root / "input.json"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(["prepare", "--bug", "Test-1b", "--fonte-root", str(self.root),
                                       "--diff-source", "stored", "--output", str(output), *flags]), 0)
            self.assertEqual(len(read_json(output)["commits"]), expected)


if __name__ == "__main__":
    unittest.main()
