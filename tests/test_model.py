"""Tests for the model and for the reporting helpers the workflows depend on."""

import json
import subprocess
import sys

import pytest

from src.model import compare_to_baseline, load_data, to_markdown, train


@pytest.fixture(scope="module")
def metrics():
    _, m = train(n_estimators=30)   # small, so the suite stays fast in CI
    return m


def test_dataset():
    X, y = load_data()
    assert X.shape == (569, 30)
    assert set(y.unique()) == {0, 1}


def test_training_is_deterministic():
    _, first = train(n_estimators=30)
    _, second = train(n_estimators=30)
    assert first == second


def test_metrics_shape(metrics):
    assert {"accuracy", "f1", "roc_auc", "cv_f1", "test_rows"} <= set(metrics)
    assert all(0 <= metrics[k] <= 1 for k in ("accuracy", "f1", "roc_auc", "cv_f1"))
    assert metrics["test_rows"] == 114
    assert metrics["accuracy"] > 0.9


# --------------------------------------------------------------- baseline check

def test_small_drop_is_tolerated(metrics):
    baseline = {k: metrics[k] + 0.01 for k in ("accuracy", "f1", "roc_auc")}
    report = compare_to_baseline(metrics, baseline, tolerance=0.02)
    assert report["passed"] is True
    assert len(report["checks"]) == 3


def test_large_drop_fails(metrics):
    """A metric below baseline by more than the tolerance fails; others are unaffected."""
    baseline = dict(metrics)
    baseline["f1"] = min(metrics["f1"] + 0.15, 1.0)     # the only metric pushed out of range
    report = compare_to_baseline(metrics, baseline, tolerance=0.02)
    assert report["passed"] is False
    failed = [c["metric"] for c in report["checks"] if not c["passed"]]
    assert failed == ["f1"]


def test_improvement_passes(metrics):
    baseline = {k: metrics[k] - 0.1 for k in ("accuracy", "f1", "roc_auc")}
    assert compare_to_baseline(metrics, baseline)["passed"] is True


def test_missing_baseline_keys_are_skipped(metrics):
    report = compare_to_baseline(metrics, {"f1": 0.5})
    assert [c["metric"] for c in report["checks"]] == ["f1"]


# --------------------------------------------------------------- markdown output

def test_markdown_without_baseline(metrics):
    table = to_markdown(metrics)
    assert table.startswith("| Metric | Value |")
    assert table.count("\n") == 5            # header, divider, four metrics


def test_markdown_with_baseline_marks_direction(metrics):
    better = to_markdown(metrics, {k: metrics[k] - 0.05 for k in metrics if isinstance(metrics[k], float)})
    worse = to_markdown(metrics, {k: min(metrics[k] + 0.5, 1.0) for k in metrics
                                  if isinstance(metrics[k], float)})
    assert "🟢" in better and "🔴" in worse


def test_markdown_handles_a_new_metric(metrics):
    assert "n/a" in to_markdown(metrics, {"accuracy": 0.9})


# --------------------------------------------------------------- command line

def test_cli_writes_metrics(tmp_path):
    out = tmp_path / "metrics.json"
    result = subprocess.run([sys.executable, "-m", "src.model", "--n-estimators", "20",
                             "--out", str(out)], capture_output=True, text=True, check=True)
    written = json.loads(out.read_text())
    assert written["n_estimators"] == 20
    assert "accuracy" in result.stdout


def test_cli_fails_on_regression(tmp_path, monkeypatch):
    """`--check-baseline` must exit non-zero, which is what makes CI fail."""
    import src.model as model

    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"accuracy": 1.0, "f1": 1.0, "roc_auc": 1.0}))
    monkeypatch.setattr(model, "BASELINE_PATH", baseline)
    monkeypatch.setattr(sys, "argv", ["model", "--n-estimators", "20",
                                      "--out", str(tmp_path / "m.json"), "--check-baseline"])
    assert model.main() == 1
