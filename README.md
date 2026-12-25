> [!NOTE]
> You can find the paper with appendix in
> `Group4_FinalProject_Round1_with_appendix.pdf` file.

# SOBisect replication package

SOBisect uses semantic scores to guide bisection in the search for
bug-inducing commits. This package replays the Defects4J and Live-kBench
experiments using prepared commit histories, labels, and saved Jev and
Clef Flash scores. It simulates commit checks and compares the results
with the original study. After Python setup, the replay needs no model,
API key, GPU, or network access.

## Run the replication

Use Linux with Python 3.11 and about 5 GB of free space. This repository
contains the code and all study data needed for the offline analysis.
It requires no Git LFS, separate data downloads or access to the original
development repository.

```bash
git clone https://github.com/KutayDemiray/sobisect-replication.git
cd sobisect-replication
```

You can also [download the ZIP](https://github.com/KutayDemiray/sobisect-replication/archive/refs/heads/main.zip)
and open a terminal in the extracted `sobisect-replication-main` directory.
In either case, run the following from the repository root.

```bash
python3.11 unpack.py
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

A successful replay prints `PASS`. Start with
`reports/reproduced/final_scores/summary.csv`. Allow several minutes per run.
To include repeat-score checks and skipped-commit simulations, run the
following in the same environment.

```bash
python reproduce.py --full --output reports/reproduced-full
```

The full replay includes the default analyses. The skip simulation uses
eight worker processes and 100 random draws per nonzero setting. The full
run needs symlink support. Each run requires a new output directory. To
repeat a run, choose a different directory with `--output`.

## How the data is stored

The 14 files in [archives/](archives/) are independent gzip-compressed tar
archives. `python3.11 unpack.py` uses the standard library to check every
archive against `archives/SHA256SUMS`, restore missing files under
`reports/`, and verify the complete replay against `SHA256SUMS`. It is
safe to run again after an interruption. Existing files are left in
place. If a checksum fails, preserve any local work and restore the named
file from a fresh copy of the same revision.

| Archive prefix | Contents |
|---|---|
| `defects4j-jev` | Defects4J histories, requests, Fonte votes and Jev scores |
| `defects4j-clef` | Clef Flash scores for the same 206 bugs |
| `kbench-top20` | Prepared inputs, labels and Jev scores for the 515 Linux cases |
| `kbench-clef` | Clef Flash scores for those Linux cases |
| `kbench-top5` | Pilot scores and held-out inputs, labels and scores |
| `repeat-scores` | Saved answers for the repeat-score and excerpt analyses |

The unpacked data and default output directories are ignored by Git.
Each replay verifies the inputs before computing results. To check the
unpacked files alone, run `python3.11 reproduce.py --check-only`.

## Check the results

The following values are totals of simulated checks. A smaller total means
fewer checks.

| Method | Defects4J, 206 cases | Live-kBench, 259 cases |
|---|---:|---:|
| Standard | 1,083 | 1,909 |
| Fonte or StackVote | 825 | 1,399 |
| Matched control | 771 | 1,140 |
| Jev, direct | 866 | 1,694 |
| Clef Flash, direct | 991 | 1,827 |
| Jev + BM25 | 636 | 1,000 |
| Jev × votes | 677 | 1,247 |

The control appears in `paper/out/tables/checks_*.tex`. It combines votes,
recency and title similarity. The kernel baseline uses stack functions in
place of Fonte coverage. The `weight` and `status` columns in
`reports/final_scores/summary.csv` identify each rule and its study role.

- Defects4J has 130 original and 76 additional bugs, with 22,909 candidate
  pairs. Each labeled bug-inducing commit (BIC) is a candidate, and each
  order has a single transition from bad to good when read newest first.
- The top-20 Linux run has 515 bugs and 121,732 candidate pairs. Report
  end-to-end success on all 515, ranking on the 356 with an in-set BIC,
  and exact check counts on the 259 with an in-set BIC and one transition.
- The pre-registered top-five experiment has 200 held-out cases and 102
  exact counts. It compares Jev³/r and Jev × StackVote against StackVote.
  See `reports/kbench/heldout_200/manifest.json` for the sampling settings
  and `summary.json` in the same directory for the primary comparisons.
  The top-20 run reuses those cases with broader histories.

## What the driver verifies

| Output under the chosen directory | Computation and checks |
|---|---|
| `final_scores/` | Rebuild Linux requests, validate Defects4J request records and check both models' hashes. Compute BM25, weights, searches, ranks, BIC mass, paired tests and subgroup estimates. Compare per-bug records, summaries and six LaTeX tables with `reports/final_scores/`. |
| `review_analyses/` | Replay the 59 Defects4J and 35 kernel weighting rules from scores and votes. Compare every per-bug record. Recompute paired effects, matched controls, subgroups, reliability, Defects4J clue analyses and kernel end-to-end outcomes. |
| `paper/out/` | Render the paper's tables and figures. Check the numerical data and LaTeX against `reports/paper/out/`. |
| `kbench/paper/` | Replay the held-out searches and verify the registered comparisons. Generate tables K02–K06 and K08 and figures K01–K06 from the saved runs and audits. The cost table uses recorded per-request latencies. |

The driver checks integer results and LaTeX exactly. It allows relative
tolerance `1e-10` or absolute tolerance `1e-12` for floating point data and
ignores subgroup row order in `summary.csv`. It checks the format and minimum
size of generated figures. Font availability can affect their appearance.
Original figures are available alongside the reference tables.

## Provenance and limits

The analysis code comes from commit
`f0002c30ee2117c564708e0d860486bb9c98914a` of `KutayDemiray/jevbisect`.
The Python package and data paths retain the original `jevbisect` name.

The Defects4J labels combine Wen et al.'s InduceBenchmark with manual
labels from Fonte. The extended label set comes from `coinse/fonte`
commit `f8739873615164a69d9274bc0b12334f8bd1a41a`. Both label sets are
in `fonte/data/Defects4J/BIC_dataset/`.

The Defects4J run under `reports/jevbisect/benchmark_206_git_v2/` was
regenerated with the pinned code, Fonte, Defects4J v3 repositories and v2 for
Lang and Math. All 22,047 distinct Jev requests hit the saved response cache.
The prepared inputs and native votes matched the corresponding Clef run.
The kernel runs are under `reports/kbench/`. Only the real Clef Flash scores
are included. Both models used `issue-commit-v2`, rename-aware Git patches
and an 18,432-byte request budget. Local cache paths and the regenerated
Defects4J run timestamp are omitted from the packaged manifests.

The 100-case top-five pilot supplies cohort membership and timing for the
cost table. The package keeps its scores and usage ledger and omits its
candidate inputs, labels and corresponding manifest paths. The top-20 run
includes the prepared inputs and labels for all 515 cases, including the
100 pilot cases. The package also includes the top-five inputs and labels
for all 200 held-out cases.

The replay starts from prepared evidence. It does not collect new coverage,
rebuild Git histories, call models or run project builds. Stored reports may
contain hints about fixes. The supplied `reports/review_analyses/summary.json`
provides the fields outside the recomputed analyses above, including kernel
date and subsystem analyses, vote sensitivity, graph search and timing.
These require additional source data such as Linux history caches or original
run measurements. The default run uses the saved skip summary. The full run
recomputes it and checks saved repeated-inference and excerpt ablations.
The issue-based comparison scores and hand labels are fixed inputs.

The original selection funnel, missed-BIC classifications and their related
assets remain in `reports/kbench/paper/`. Recreating those classifications
requires the original Live-kBench export and Linux repository.

## Optional software tests

With Git and loopback sockets available, install the SDK for the mock
transport tests and run the included unit suite.

```bash
python -m pip install -r jevbisect/requirements.txt
python -m unittest discover -s jevbisect/tests
```

The included Fonte and SBFL notices are in `fonte/LICENSE` and
`fonte/lib/SBFL/LICENSE`. The datasets contain original bug reports,
commit text and patch excerpts. Their respective source terms apply.
