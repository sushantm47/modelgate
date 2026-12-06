# modelgate

**A CI/CD pipeline that fails the build when the model gets worse.**

[![CI](https://github.com/sushantm47/modelgate-ci/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sushantm47/modelgate-ci/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Author:** Sushant M · IE-7374 MLOps, Northeastern University (Boston) ·
Modified version of **GitHub_Labs/Lab2** from Prof. Ramin Mohammadi's MLOps course.

## What this is

Tests tell you the code still runs. They say nothing about whether the model still works.
`modelgate` adds that second gate: every build retrains, compares against a committed
baseline, and fails if accuracy has quietly slipped.

Lab 1 was a single workflow that ran a test suite. This is the pipeline you would
actually keep: a composite action, a reusable workflow, a build matrix across three Python
versions and three operating systems, a bot that comments model metrics on every pull
request, a weekly job that notices when the model quietly degrades, and a release that
publishes itself when you push a tag.

The model is deliberately small. The pipeline is the subject.

## The pipeline

```
push / pull request
   │
   ├─ lint ─────────── flake8, black, isort
   │     │
   │     └─ test ───── reusable workflow, 5 combinations in parallel
   │           │        (Python 3.10 / 3.11 / 3.12 on Linux, 3.12 on macOS and Windows)
   │           │
   │           └─ train ─ retrain, compare to baseline.json, fail on regression
   │                 │
   │                 └─ ci-passed ─ the single check to require in branch protection
   │
   ├─ pr-report ────── posts a metrics table on the pull request, editing its own comment
   │
weekly cron ────────── retrain, open an issue if metrics have drifted
   │
push a v* tag ──────── run tests, publish a release with the metrics attached
```

## Techniques this demonstrates

| Technique | Where | Why it is there |
| --- | --- | --- |
| **Composite action** | `.github/actions/setup-project` | Checkout, Python, cache and install were repeated in four workflows. Now they exist once |
| **Cross-platform shells** | `defaults: run: shell: bash` | Windows runners default to PowerShell, which cannot parse bash line continuations. One line makes every platform run the same script |
| **Reusable workflow** | `reusable-tests.yml` | `ci.yml` and `release.yml` both call it with `uses:`, so the test job has one definition |
| **Workflow outputs** | same file | The coverage number is passed back to the calling workflow and used in the release notes |
| **Build matrix** | `ci.yml` | 3 Python versions, plus `include:` to add macOS and Windows without multiplying the whole grid |
| **`fail-fast: false`** | `ci.yml` | One broken combination should not hide the others |
| **Dependency caching** | composite action | `cache: pip` keyed on `requirements*.txt` |
| **Job dependencies** | `needs:` throughout | Lint before test before train. Nothing expensive runs after something cheap has already failed |
| **Concurrency control** | `ci.yml`, `pr-report.yml` | A new push cancels the superseded run instead of queuing behind it |
| **Status check aggregation** | `ci-passed` job | Branch protection requires one check rather than all six matrix jobs |
| **Job summaries** | `reusable-tests.yml`, `ci.yml` | Coverage and the metrics table appear on the run page, not buried in logs |
| **Artifacts with retention** | both | Test reports kept 7 days, metrics 30 |
| **Scheduled runs** | `scheduled-check.yml` | Code does not change but library versions do |
| **Automated issues** | same file | `github-script` opens a labelled issue when the weekly check regresses |
| **PR comments** | `pr-report.yml` | A metrics table on the pull request, replaced rather than duplicated on each push |
| **Release automation** | `release.yml` | A `v*` tag triggers tests then publishes a release with notes and metrics |
| **Least-privilege tokens** | every workflow | Each declares the narrowest `permissions:` it needs |
| **Manual trigger with inputs** | `ci.yml` | `workflow_dispatch` takes `n_estimators`, so you can try a setting without a commit |
| **Dependabot** | `.github/dependabot.yml` | Monthly updates for pip packages and for the actions themselves, capped at one open pull request each |

## What I changed from the original lab

| Area | Original lab | This repo |
| --- | --- | --- |
| Workflows | one | **five**, plus a composite action and a Dependabot config |
| Matrix | single Python, single OS | 3 Python versions, 3 operating systems |
| Reuse | steps copied between workflows | one composite action and one reusable workflow |
| Quality gates | tests pass or fail | lint, format, import order, coverage floor, and a **model regression check** |
| Feedback | read the logs | job summaries, build artifacts, and an automatic pull request comment |
| Triggers | push only | push, pull request, manual with inputs, weekly cron, and version tags |
| Failure handling | the run goes red | the weekly job **opens a labelled issue** with the report attached |
| Security | default token permissions | least-privilege `permissions:` on every workflow |
| Tests | none | 12 pytest tests, including the regression-detector logic the pipeline depends on |

## The regression check

`baseline.json` holds the metrics the model is expected to reach. Every build retrains and
compares:

```bash
python -m src.model --check-baseline    # exit code 1 if a metric drops more than 2%
```

The 2% tolerance is deliberate. Metrics move a little between library versions, and a pipeline
that fails on noise is one people learn to ignore. To accept a new level after an intentional
change, run `python -m src.model --save-baseline` and commit the result.

## Run it locally

```bash
python -m venv gha_env && source gha_env/bin/activate   # Windows: gha_env\Scripts\Activate.ps1
pip install -r requirements-dev.txt

pytest                             # 12 tests
flake8 src tests --max-line-length=110
python -m src.model --check-baseline
```

## Seeing the pipeline work

1. **Push to main.** Watch `lint` -> 5 parallel `test` jobs -> `train` -> `ci-passed` in the
   Actions tab. Open any run to see the coverage and metrics summaries.
2. **Open a pull request.** A comment appears with the metrics table, and updates in place
   when you push again.
3. **Break the baseline.** Edit `baseline.json` so `f1` is `0.999`, push, and watch `train`
   fail with a readable reason. Revert afterwards.
4. **Trigger manually.** Actions -> CI -> Run workflow, and set `n_estimators`.
5. **Cut a release.** `git tag v1.0.0 && git push --tags` publishes a release with the metrics.

## Layout

```
src/model.py                           train, compare to baseline, render markdown
tests/test_model.py                    12 tests
.github/actions/setup-project/         composite action
.github/workflows/ci.yml               lint, matrix tests, train, aggregate check
.github/workflows/reusable-tests.yml   called by ci.yml and release.yml
.github/workflows/pr-report.yml        metrics comment on pull requests
.github/workflows/scheduled-check.yml  weekly retrain, opens an issue on regression
.github/workflows/release.yml          tag triggers tests then a published release
.github/dependabot.yml                 monthly pip and actions updates
baseline.json                          metrics the model is expected to reach
```

## Data

Breast Cancer Wisconsin (Diagnostic), bundled with scikit-learn, originally from the UCI
Machine Learning Repository. Computed properties of cell nuclei from digitised biopsy images,
with no personal or identifiable data.
