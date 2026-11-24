"""Step 2 - TF-IDF + logistic regression baseline: model selection on val"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.config import SEED
from src.ml.data import build_text, load_splits
from src.ml.metrics import best_f1_threshold, threshold_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODEL_PATH = MODELS_DIR / "baseline_tfidf_lr.joblib"
REPORT_PATH = REPORTS_DIR / "baseline_selection.json"

#C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]
C_GRID = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
PLATEAU_TOL = 0.002
TFIDF_PARAMS = dict(
    ngram_range=(1, 2),
    min_df=5,
    max_df=0.9,
    sublinear_tf=True,
    strip_accents="unicode",
    dtype=np.float32,
)

def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(**TFIDF_PARAMS)

def make_classifier(C: float) -> LogisticRegression:
    return LogisticRegression(C=C, solver="liblinear", max_iter=1000, random_state=SEED)


def select_config(grid: list[dict], tol: float = PLATEAU_TOL) -> dict:
    #Smallest C within `tol` of the best val PR-AUC, inside the best text variant
    top = max(grid, key=lambda r: r["val_pr_auc"])
    candidates = [
        r for r in grid
        if r["use_title"] == top["use_title"] and r["val_pr_auc"] >= top["val_pr_auc"] - tol
    ]
    return min(candidates, key=lambda r: r["C"])


def main() -> None:
    t0 = time.perf_counter()
    splits = load_splits(use_title=True)
    train, val = splits["train"], splits["val"]
    y_tr, y_val = train["y"].to_numpy(), val["y"].to_numpy()

    # Reference: constant prediction = prevalence -> PR-AUC = val prevalence, ROC-AUC = 0.5
    dummy = DummyClassifier(strategy="prior").fit(np.zeros((len(y_tr), 1)), y_tr)
    dummy_scores = dummy.predict_proba(np.zeros((len(y_val), 1)))[:, 1]
    report = {
        "sklearn_version": sklearn.__version__,
        "tfidf_params": {k: str(v) for k, v in TFIDF_PARAMS.items()},
        "c_grid": C_GRID,
        "plateau_tol": PLATEAU_TOL,
        "val_prevalence": round(float(y_val.mean()), 4),
        "dummy_prior": {
            "val_pr_auc": round(float(average_precision_score(y_val, dummy_scores)), 4),
            "val_roc_auc": 0.5,
        },
        "grid": [],
    }

    # 1. Grid: text variant x C, scored on val PR-AUC
    for use_title in (False, True):
        tv = time.perf_counter()
        vec = make_vectorizer()
        X_tr = vec.fit_transform(build_text(train, use_title=use_title))
        X_val = vec.transform(build_text(val, use_title=use_title))
        print(f"use_title={use_title}: {X_tr.shape[1]:,} features ({time.perf_counter() - tv:.1f}s)")

        for C in C_GRID:
            clf = make_classifier(C).fit(X_tr, y_tr)
            scores = clf.predict_proba(X_val)[:, 1]
            row = {
                "use_title": use_title,
                "C": C,
                "n_features": int(X_tr.shape[1]),
                "val_pr_auc": round(float(average_precision_score(y_val, scores)), 4),
                "val_roc_auc": round(float(roc_auc_score(y_val, scores)), 4),
            }
            report["grid"].append(row)
            print(f"  C={C:<5} PR-AUC={row['val_pr_auc']:.4f}  ROC-AUC={row['val_roc_auc']:.4f}")

    # 2. Selection rule, then refit the selected configuration (deterministic)
    sel = select_config(report["grid"])
    text_tr = build_text(train, use_title=sel["use_title"])
    text_val = build_text(val, use_title=sel["use_title"])
    pipeline = Pipeline([
        ("tfidf", make_vectorizer()),
        ("clf", make_classifier(sel["C"])),
    ]).fit(text_tr, y_tr)
    scores = pipeline.predict_proba(text_val)[:, 1]
    refit_pr_auc = float(average_precision_score(y_val, scores))
    assert abs(refit_pr_auc - sel["val_pr_auc"]) < 1e-3, "Refit does not reproduce the grid score"

    # 3. Decision threshold tuned on val
    threshold, _ = best_f1_threshold(y_val, scores)
    report["selected"] = {
        **sel,
        "val_at_0.5": threshold_metrics(y_val, scores, 0.5),
        "val_at_tuned": threshold_metrics(y_val, scores, threshold),
    }

    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "threshold": threshold,
            "use_title": sel["use_title"],
            "C": sel["C"],
            "sklearn_version": sklearn.__version__,
        },
        MODEL_PATH,
    )
    report["runtime_s"] = round(time.perf_counter() - t0, 1)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    s = report["selected"]
    print(f"\nDummy val PR-AUC: {report['dummy_prior']['val_pr_auc']}")
    print(f"Selected (plateau rule, tol={PLATEAU_TOL}): use_title={s['use_title']} C={s['C']} PR-AUC={s['val_pr_auc']}")
    print(f"  @0.5   : {s['val_at_0.5']}")
    print(f"  @tuned : {s['val_at_tuned']}")
    print(f"Saved {MODEL_PATH.relative_to(PROJECT_ROOT)} and {REPORT_PATH.relative_to(PROJECT_ROOT)} "
          f"({report['runtime_s']}s)")


if __name__ == "__main__":
    main()