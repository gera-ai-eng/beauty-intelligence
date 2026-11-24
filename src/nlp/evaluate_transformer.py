"""Step 3 - Threshold tuning on val + one-shot test evaluation of the fine-tuned DistilBERT.

Same protocol and report keys as src/ml/evaluate.py (baseline):
threshold = max F1 of the negative class on VAL, test evaluated once (--force guard),
product-level bootstrap CIs. Test predictions are saved for the paired comparison.

Usage (repo root):  python -m src.nlp.evaluate_transformer
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import transformers
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.ml.data import load_splits
from src.ml.metrics import best_f1_threshold, grouped_bootstrap_ci, threshold_metrics
from src.ml.train_baseline import PROJECT_ROOT, REPORTS_DIR
from src.nlp.train_transformer import encode, predict_proba

BEST_DIR = PROJECT_ROOT / "models" / "distilbert" / "best"
META_PATH = BEST_DIR / "meta.json"
TEST_REPORT_PATH = REPORTS_DIR / "transformer_test.json"
TEST_PREDS_PATH = BEST_DIR / "test_preds.parquet"


def tune_threshold() -> dict:
    """Tune the decision threshold on val predictions and store it in meta.json."""
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    val = pd.read_parquet(BEST_DIR / "val_preds.parquet")
    y, p = val["y"].to_numpy(), val["proba"].to_numpy().astype(np.float64)

    threshold, _ = best_f1_threshold(y, p)
    meta["threshold"] = threshold
    meta["val"] = {
        "n": int(len(y)),
        "prevalence": round(float(y.mean()), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "at_tuned_threshold": threshold_metrics(y, p, threshold),
        "at_0.5": threshold_metrics(y, p, 0.5),
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main(force: bool = False) -> None:
    if TEST_REPORT_PATH.exists() and not force:
        raise SystemExit(
            f"{TEST_REPORT_PATH.relative_to(PROJECT_ROOT)} already exists. "
            "The test set is evaluated once; use --force only if the model has not been re-tuned."
        )

    meta = tune_threshold()
    threshold, cfg, v = meta["threshold"], meta["config"], meta["val"]
    print(f"Val: PR-AUC={v['pr_auc']} ROC-AUC={v['roc_auc']} | "
          f"@tuned {v['at_tuned_threshold']} | @0.5 F1={v['at_0.5']['f1']}")

    transformers.logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(BEST_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BEST_DIR)

    test = load_splits(use_title=cfg["use_title"])["test"].reset_index(drop=True)
    ids = encode(tok, test["text"])
    t0 = time.perf_counter()
    scores = predict_proba(model, ids, tok.pad_token_id, cfg["eval_batch_size"]).astype(np.float64)
    infer_min = (time.perf_counter() - t0) / 60

    y = test["y"].to_numpy()
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    pd.DataFrame({
        "review_id": test["review_id"], "product_id": test["product_id"],
        "y": y, "proba": scores,
    }).to_parquet(TEST_PREDS_PATH, index=False)

    report = {
        "model": {
            "name": cfg["model_name"], "selected_epoch": meta["selected_epoch"],
            "max_len": cfg["max_len"], "use_title": cfg["use_title"],
            "threshold": round(threshold, 4),
        },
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
        "val": v,
        "inference_min": round(infer_min, 1),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    TEST_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    t, b = report["at_tuned_threshold"], report["bootstrap"]
    print(f"Test: n={report['test_n']} ({report['test_n_products']} products), "
          f"prevalence={report['test_prevalence']:.1%}, inference {infer_min:.1f} min")
    print(f"PR-AUC={report['pr_auc']} {b['pr_auc_95ci']}  ROC-AUC={report['roc_auc']}  "
          f"(dummy PR-AUC={report['dummy_pr_auc']})")
    print(f"@threshold {t['threshold']}: precision={t['precision']} recall={t['recall']} "
          f"F1={t['f1']} {b['f1_95ci']}")
    print(f"@0.5: {report['at_0.5']}")
    print(f"Confusion matrix: {report['confusion_matrix']}")
    print(f"Saved {TEST_REPORT_PATH.relative_to(PROJECT_ROOT)} and {TEST_PREDS_PATH.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite an existing test report")
    main(force=parser.parse_args().force)