"""Shared evaluation metrics for the negative-review classifiers (baseline, Transformer)"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.config import SEED
N_BOOT = 1000

def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    #Threshold maximizing F1 of the positive (negative review) class, and that F1
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = 2*p*r / np.clip(p+r, 1e-12, None)
    i = int(np.argmax(f1))
    return float(thresholds[i]), float(f1[i])

def threshold_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    #Precision / recall / F1 oh the positive class at a given decision threshold
    y_pred = (scores >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }

def grouped_bootstrap_ci(
    y: np.ndarray,
    scores: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    #95 CI for PR-AUC and F1, resampling whole groups (reviews of a product are correlated)
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_group = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    pr_aucs, f1s = [], []
    for _ in range(n_boot):
        picked = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_by_group[g] for g in picked])
        yb = y[idx]
        if yb.min() == yb.max():  # single-class resample: metrics undefined
            continue
        pr_aucs.append(average_precision_score(yb, scores[idx]))
        f1s.append(f1_score(yb, y_pred[idx]))

    def ci(values: list[float]) -> list[float]:
        return [round(float(np.percentile(values, q)), 4) for q in (2.5, 97.5)]
        
    return {"n_boot": len(pr_aucs), "unit": "product", "pr_auc_95ci": ci(pr_aucs), "f1_95ci": ci(f1s)}


def paired_bootstrap_diff(
    y: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Paired group bootstrap of metric differences (model B - model A).

    Both models are scored on the SAME resampled products at each iteration, so
    the correlation between their errors is preserved (unlike comparing two
    separate CIs). Returns the point difference, its 95% CI and the share of
    resamples where B does not beat A (approximate one-sided p-value).
    """
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_group = [np.flatnonzero(inv == g) for g in range(len(uniq))]

    d_pr, d_f1 = [], []
    for _ in range(n_boot):
        picked = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([idx_by_group[g] for g in picked])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        d_pr.append(average_precision_score(yb, scores_b[idx])
                    - average_precision_score(yb, scores_a[idx]))
        d_f1.append(f1_score(yb, y_pred_b[idx]) - f1_score(yb, y_pred_a[idx]))

    def summarize(point: float, values: list[float]) -> dict:
        v = np.asarray(values)
        return {
            "delta": round(float(point), 4),
            "95ci": [round(float(np.percentile(v, q)), 4) for q in (2.5, 97.5)],
            "p_delta_le_0": round(float((v <= 0).mean()), 4),
        }

    return {
        "n_boot": len(d_pr),
        "unit": "product",
        "direction": "B - A",
        "pr_auc": summarize(average_precision_score(y, scores_b)
                            - average_precision_score(y, scores_a), d_pr),
        "f1": summarize(f1_score(y, y_pred_b) - f1_score(y, y_pred_a), d_f1),
    }