"""Step 2 - One-shot evaluation of the selected baseline on the test set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import joblib
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from src.ml.data import build_text, load_splits
from src.ml.metrics import grouped_bootstrap_ci, threshold_metrics
from src.ml.train_baseline import MODEL_PATH, PROJECT_ROOT, REPORTS_DIR


TEST_REPORT_PATH = REPORTS_DIR / "baseline_test.json"

def main(force: bool = False) -> None:
    if TEST_REPORT_PATH.exists() and not force:
        raise SystemExit(
            f"{TEST_REPORT_PATH.relative_to(PROJECT_ROOT)} already exists "
            "The test set is evaluated once; use --force only if the model has not been re-tuned"
        )

    bundle = joblib.load(MODEL_PATH)
    pipeline, threshold = bundle["pipeline"], bundle["threshold"]

    test = load_splits()["test"]
    text = build_text(test, use_title=bundle["use_title"])
    y = test["y"].to_numpy()
    scores = pipeline.predict_proba(text)[:, 1]
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    report = {
        "model": {"C": bundle["C"], "use_title": bundle["use_title"], "threshold": round(threshold, 4)},
        "test_n": int(len(y)),
        "test_n_products": int(test["product_id"].nunique()),
        "test_prevalence": round(float(y.mean()), 4),
        "dummy_pr_auc": round(float(y.mean()), 4),
        "pr_auc": round(float(average_precision_score(y, scores)), 4),
        "roc_auc": round(float(roc_auc_score(y, scores)), 4),
        "at_tuned_threshold": threshold_metrics(y, scores, threshold),
        "at_0.5": threshold_metrics(y, scores, 0.5),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "bootstrap": grouped_bootstrap_ci(y, scores, y_pred, test["product_id"].to_numpy()),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    TEST_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    t = report["at_tuned_threshold"]
    b = report["bootstrap"]
    print(f"Test: n={report['test_n']} ({report['test_n_products']} products), "
          f"prevalence={report['test_prevalence']:.1%}")
    print(f"PR-AUC={report['pr_auc']} {b['pr_auc_95ci']}  ROC-AUC={report['roc_auc']}  "
          f"(dummy PR-AUC={report['dummy_pr_auc']})")
    print(f"@threshold {t['threshold']}: precision={t['precision']} recall={t['recall']} "
          f"F1={t['f1']} {b['f1_95ci']}")
    print(f"@0.5: {report['at_0.5']}")
    print(f"Confusion matrix: {report['confusion_matrix']}")
    print(f"Saved {TEST_REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite an existing test report")
    main(force=parser.parse_args().force)