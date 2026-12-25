from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import subprocess
import tempfile
import unittest

import pandas as pd

from jevbisect import benchmark, ollama_benchmark
from jevbisect.__main__ import main
from jevbisect.data import prepare_fonte, read_json, read_prepared, write_json
from jevbisect.git_diff import GIT_POLICY, parent_diff, repository
from jevbisect.questions import DEFAULT_MODEL, QUESTION_VERSION, context_policy
from jevbisect.scoring import requests_for


class GitPatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "jsoup.git"
        self.repo.mkdir()
        self.git("init", "-q")
        old = self.repo / "Old File.java"
        new = self.repo / "New File.java"
        self.lines = "".join(f"constant_{i} = {i};\n" for i in range(1800))
        old.write_text(self.lines)
        self.initial = self.commit("Import")
        old.write_text("intermediate line\n" + self.lines)
        self.middle = self.commit("Earlier change outside the candidate list")
        old.rename(new)
        new_text = "intermediate line\n" + self.lines + "return wrongCase();\n"
        new.write_text(new_text)
        (self.repo / "Other.java").write_text("unrelated\n")
        self.moved = self.commit("Move with edit")
        data = self.root / "data/Defects4J"
        base, core = data / "baseline/Jsoup-1b", data / "core/Jsoup-1b"
        base.mkdir(parents=True)
        (core / "git").mkdir(parents=True)
        (core / "commits.log").write_text(f"{self.moved}\n{self.middle}\n{self.initial}\n")
        (base / "br_short.txt").write_text("Wrong case")
        (base / "br_long.txt").write_text("Names lose case.")
        rows = []
        for sha, message in [(self.moved, "Move with edit"), (self.initial, "Import")]:
            # The stored representation incorrectly shows a new file for the move.
            write_json(base / "commits" / f"{sha}.json", dict(
                sha=sha, log=message, commit="--- /dev/null\n+++ b/Old File.java\n+" + new_text))
            rows.append(dict(commit_hash=sha, before_src_path="Old File.java",
                             after_src_path=None, method_name="wrongCase"))
        pd.DataFrame(rows).to_pickle(core / "git/commits.pkl")
        (core / "git/validation.csv").write_text("")

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-C", str(self.repo), "-c", "user.name=Test", "-c", "user.email=test@example.org",
             "-c", "commit.gpgsign=false", *args], text=True).strip()

    def commit(self, message):
        self.git("add", ".")
        self.git("commit", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def test_default_uses_real_parent_then_filters_then_excerpts(self):
        ds = prepare_fonte(self.root, "Jsoup-1b", repos_dir=self.root)
        self.assertEqual(ds["source"]["diff_policy"], GIT_POLICY)
        self.assertEqual(ds["source"]["git_parents"], {self.moved: self.middle, self.initial: None})
        move, initial = ds["commits"]
        self.assertEqual([move["sha"], initial["sha"]], [self.moved, self.initial])
        self.assertIn("rename from Old File.java\nrename to New File.java", move["diff"])
        self.assertIn("+return wrongCase();", move["diff"])
        self.assertNotIn("Other.java", move["diff"])
        self.assertNotIn("constant_500", move["diff"])
        self.assertNotIn("+intermediate line", move["diff"])
        self.assertIn("+constant_500", initial["diff"])
        metadata = ds["source"]["fonte_filtering"]["commits"][self.moved]
        self.assertEqual(metadata["original_file_sections"], 2)
        self.assertEqual(metadata["kept_file_sections"], 1)
        self.assertEqual(metadata["methods_by_path"], {"Old File.java": ["wrongCase"]})
        (_, request, key), (_, large, _) = list(requests_for(ds))
        self.assertEqual(request["state"]["candidate"], {"message": move["message"], "diff": move["diff"]})
        self.assertTrue(large["state"]["candidate"]["diff_truncated"])
        stored = prepare_fonte(self.root, "Jsoup-1b", diff_source="stored")
        self.assertNotEqual(key, next(requests_for(stored))[2])
        full = prepare_fonte(self.root, "Jsoup-1b", repos_dir=self.root, fonte_filter=False)
        self.assertIn("Other.java", full["commits"][0]["diff"])
        self.assertIn("rename from", full["commits"][0]["diff"])

    def test_git_uses_only_sha_and_message_from_fonte_records(self):
        record = self.root / "data/Defects4J/baseline/Jsoup-1b/commits" / f"{self.moved}.json"
        write_json(record, {"sha": self.moved, "log": "Move with edit"})
        ds = prepare_fonte(self.root, "Jsoup-1b", repos_dir=self.root)
        self.assertIn("rename from Old File.java", ds["commits"][0]["diff"])
        with self.assertRaisesRegex(ValueError, "invalid stored patch"):
            prepare_fonte(self.root, "Jsoup-1b", diff_source="stored")

    def test_merge_uses_first_parent(self):
        tree = self.git("rev-parse", "HEAD^{tree}")
        merge = self.git("commit-tree", tree, "-p", self.middle, "-p", self.moved, "-m", "Merge")
        parent, patch = parent_diff(self.repo, merge)
        self.assertEqual(parent, self.middle)
        self.assertIn("rename from Old File.java", patch)

    def test_missing_parent_in_a_shallow_repository_is_an_error(self):
        shallow = self.root / "shallow.git"
        self.git("clone", "-q", "--bare", "--depth=1", self.repo.as_uri(), str(shallow))
        with self.assertRaisesRegex(ValueError, "Git failed"):
            parent_diff(shallow, self.moved)

    def test_offline_cli_and_mismatched_manifests(self):
        output = self.root / "input.json"
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            main(["prepare", "--bug", "Jsoup-1b", "--repos-dir", str(self.root),
                  "--fonte-root", str(self.root), "--limit", "1", "--output", str(output)])
        self.assertEqual(read_json(output)["commits"][0]["sha"], self.moved)
        with self.assertRaisesRegex(ValueError, "different diff policies"):
            read_prepared(output, {})
        write_json(self.root / "manifest.json", dict(model=DEFAULT_MODEL, question_version=QUESTION_VERSION,
                                                      context_policy=context_policy(18432), max_diff_chars=None))
        for cli in (benchmark, ollama_benchmark):
            with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                cli.main(["--output-dir", str(self.root), "--reuse-prepared", "--model", DEFAULT_MODEL])
            self.assertIn("different diff source", errors.getvalue())

    def test_no_implicit_fallback_to_stored_patches(self):
        with self.assertRaisesRegex(ValueError, "Missing Git repository"):
            prepare_fonte(self.root, "Jsoup-1b", repos_dir=self.root / "missing")
        with self.assertRaisesRegex(ValueError, "Git failed"):
            parent_diff(self.repo, "f" * 40)
        with self.assertRaisesRegex(ValueError, "full Defects4J"):
            parent_diff(self.repo, "--all")
        (self.root / "legacy/commons-math.git").mkdir(parents=True)
        self.assertEqual(repository("Math", self.root, self.root / "legacy"),
                         self.root / "legacy/commons-math.git")
