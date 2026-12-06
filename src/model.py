"""
A small, fast model so the CI/CD pipeline has something real to build and check.

Writes metrics.json, which the workflows then use as a build artifact, as the body of
a pull-request comment, and as the baseline a scheduled job checks against.
"""

import argparse
import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "metrics.json"
BASELINE_PATH = ROOT / "baseline.json"
RANDOM_STATE = 42


def load_data():
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target


def train(n_estimators=200, max_depth=None, random_state=RANDOM_STATE):
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y)
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                   random_state=random_state).fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = model.predict(X_test)
    return model, {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "f1": round(float(f1_score(y_test, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "cv_f1": round(float(cross_val_score(model, X_train, y_train, cv=5,
                                             scoring="f1").mean()), 4),
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "test_rows": int(len(y_test)),
    }


def compare_to_baseline(metrics, baseline, tolerance=0.02):
    """
    Decide whether a build has regressed.

    A metric may drift down by `tolerance` before it counts as a regression: small
    movement is noise, and failing the build on noise teaches people to ignore it.
    """
    report = {"passed": True, "tolerance": tolerance, "checks": []}
    for key in ("accuracy", "f1", "roc_auc"):
        if key not in baseline:
            continue
        delta = round(metrics[key] - baseline[key], 4)
        ok = delta >= -tolerance
        report["checks"].append({"metric": key, "baseline": baseline[key],
                                 "current": metrics[key], "delta": delta, "passed": ok})
        report["passed"] &= ok
    return report


def to_markdown(metrics, baseline=None):
    """Render metrics as a Markdown table for a pull-request comment or job summary."""
    lines = ["| Metric | Value |" if baseline is None
             else "| Metric | Baseline | This build | Change |",
             "| --- | ---: |" if baseline is None else "| --- | ---: | ---: | ---: |"]
    for key in ("accuracy", "f1", "roc_auc", "cv_f1"):
        if baseline is None:
            lines.append(f"| {key} | {metrics[key]:.4f} |")
        else:
            base = baseline.get(key)
            if base is None:
                lines.append(f"| {key} | n/a | {metrics[key]:.4f} | n/a |")
            else:
                delta = metrics[key] - base
                arrow = "🟢" if delta >= 0 else ("🟡" if delta >= -0.02 else "🔴")
                lines.append(f"| {key} | {base:.4f} | {metrics[key]:.4f} | {arrow} {delta:+.4f} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--out", type=Path, default=METRICS_PATH)
    parser.add_argument("--check-baseline", action="store_true",
                        help="exit non-zero if metrics fall below baseline.json")
    parser.add_argument("--save-baseline", action="store_true")
    args = parser.parse_args()

    _, metrics = train(args.n_estimators, args.max_depth)
    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))

    if args.save_baseline:
        BASELINE_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Baseline written to {BASELINE_PATH}")

    if args.check_baseline:
        if not BASELINE_PATH.exists():
            print("No baseline.json to compare against; skipping the check.")
            return 0
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        report = compare_to_baseline(metrics, baseline)
        print(to_markdown(metrics, baseline))
        if not report["passed"]:
            failed = [c["metric"] for c in report["checks"] if not c["passed"]]
            print(f"\nREGRESSION: {', '.join(failed)} dropped more than "
                  f"{report['tolerance']:.0%} below baseline.")
            return 1
        print("\nNo regression against baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
