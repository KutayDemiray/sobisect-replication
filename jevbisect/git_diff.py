"""Build single-commit patches from local Defects4J repositories without checking out files."""

from functools import lru_cache
from pathlib import Path
import re
import subprocess

DEFAULT_REPOS = Path(__file__).resolve().parents[1] / "project_repos"
# Names follow Defects4J's framework/core/Project/<pid>.pm ($name.git in project_repos).
REPOS = {"Cli": "commons-cli", "Closure": "closure-compiler", "Codec": "commons-codec",
         "Collections": "commons-collections", "Compress": "commons-compress", "Csv": "commons-csv",
         "Gson": "gson", "JacksonCore": "jackson-core", "JacksonDatabind": "jackson-databind",
         "JacksonXml": "jackson-dataformat-xml", "Jsoup": "jsoup", "JxPath": "commons-jxpath",
         "Lang": "commons-lang", "Math": "commons-math", "Mockito": "mockito", "Time": "joda-time"}
GIT_POLICY = "git-parent-renames-v1"


def add_diff_arguments(parser):
    parser.add_argument("--diff-source", choices=("git", "stored"), default="git",
                        help="Generate rename-aware parent diffs (default) or replay stored Fonte patches")
    parser.add_argument("--repos-dir", type=Path, default=DEFAULT_REPOS,
                        help="Directory containing Defects4J project repositories")
    parser.add_argument("--legacy-repos-dir", type=Path,
                        help="Optional older directory for Lang and Math commit IDs")


def diff_policy(source):
    if source == "git":
        return GIT_POLICY
    if source == "stored":
        return None  # Original manifests had no diff policy.
    raise ValueError(f"Unknown diff source {source!r}")


def repository(project, repos_dir, legacy_repos_dir=None):
    if legacy_repos_dir is not None and project in ("Math", "Lang"):
        repos_dir = legacy_repos_dir
    repo = Path(repos_dir) / (REPOS.get(project, project) + ".git")
    if not repo.is_dir():
        raise ValueError(f"Missing Git repository {repo}. Set --repos-dir or --legacy-repos-dir "
                         "to the Defects4J project_repos directory. Use --diff-source stored "
                         "only to reproduce the original Fonte patches.")
    return repo.resolve()


def _git(repo, *args):
    # Pin the Git directory so an empty project directory cannot resolve to an enclosing repo.
    git_dir = ".git" if (Path(repo) / ".git").exists() else "."
    try:
        return subprocess.run(
            ["git", "--no-replace-objects", "-C", str(repo), "--git-dir", git_dir,
             "-c", "core.quotePath=false", *args],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Git failed in {repo}: {exc.stderr.decode(errors='replace').strip()}") from exc


@lru_cache(maxsize=4096)
def parent_diff(repo, sha):
    """Cache whole patches across bugs. Never restrict Git's rename search to a pathspec."""
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Expected a full Defects4J Git commit ID, got {sha!r}")
    # Read the object itself so a shallow boundary cannot masquerade as an initial import.
    header = _git(repo, "cat-file", "commit", sha).partition(b"\n\n")[0]
    parents = [line[7:].decode("ascii") for line in header.splitlines() if line.startswith(b"parent ")]
    parent = parents[0] if parents else None
    revisions = [parent, sha] if parent else ["--root", sha]
    patch = _git(repo, "diff-tree", "--no-commit-id", "-r", "-p", "--no-color",
                 "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/",
                 "--diff-algorithm=myers", "--unified=3", "--find-renames=50%", "-l0",
                 *revisions, "--")
    return parent, patch.decode("utf-8", errors="replace").replace("\r\n", "\n")
