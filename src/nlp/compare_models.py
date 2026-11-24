"""Step 3 - Baseline (TF-IDF + LR) vs DistilBERT on the SAME test set.

1. Re-score the baseline on test, check it reproduces reports/baseline_test.json.
2. Align with DistilBERT test predictions (review_id, one-to-one).
3. Paired product-level bootstrap of the PR-AUC / F1 difference (DistilBERT - baseline).
4. Error-set comparison at each model's tuned threshold, broken down by rating,
   lexicon factors and contrast cues (hypothesis: DistilBERT fixes contrast/polite FN).

"""
from __future__ import annotations

import json
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.ml.data import build_text, load_splits
from src.ml.factors import factor_lists
from src.ml.metrics import paired_bootstrap_diff
from src.ml.train_baseline import MODEL_PATH, REPORTS_DIR
from src.nlp.evaluate_transformer import BEST_DIR, META_PATH, TEST_PREDS_PATH

OUT_PATH = REPORTS_DIR / "model_comparison.json"
ERRORS_PATH = BEST_DIR / "test_errors.parquet"
CONTRAST = re.compile(r"\b(but|however|although|though|unfortunately|sadly|wish)\b", re.IGNORECASE)
SET_ORDER = ["fn_both", "fn_fixed", "fn_new", "tp_both", "fp_both", "fp_fixed", "fp_new", "tn_both"]


def error_sets(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> np.ndarray:
    """Cross the two models' outcomes. a = baseline, b = DistilBERT; 'fixed' = b corrects a."""
    neg = np.select(
        [(pred_a == 1) & (pred_b == 1), (pred_a == 0) & (pred_b == 0), (pred_a == 0) & (pred_b == 1)],
        ["tp_both", "fn_both", "fn_fixed"], default="fn_new",
    )
    pos = np.select(
        [(pred_a == 0) & (pred_b == 0), (pred_a == 1) & (pred_b == 1), (pred_a == 1) & (pred_b == 0)],
        ["tn_both", "fp_both", "fp_fixed"], default="fp_new",
    )
    return np.where(y == 1, neg, pos)


def main() -> None:
    # 1. baseline re-scoring + reproducibility check
    bundle = joblib.load(MODEL_PATH)
    test = load_splits()["test"].reset_index(drop=True)
    text = build_text(test, use_title=bundle["use_title"])
    score_a = bundle["pipeline"].predict_proba(text)[:, 1]
    ref = json.loads((REPORTS_DIR / "baseline_test.json").read_text(encoding="utf-8"))
    pr_a = average_precision_score(test["y"], score_a)
    assert abs(pr_a - ref["pr_auc"]) < 5e-4, f"baseline PR-AUC {pr_a:.4f} != report {ref['pr_auc']}"

    # 2. alignment with DistilBERT predictions
    preds = pd.read_parquet(TEST_PREDS_PATH)[["review_id", "y", "proba"]]
    df = (
        test[["review_id", "product_id", "rating", "y"]]
        .assign(text=np.asarray(text), proba_a=score_a)
        .merge(preds.rename(columns={"y": "y_b", "proba": "proba_b"}),
               on="review_id", how="inner", validate="one_to_one")
    )
    assert len(df) == len(test) and (df["y"] == df["y_b"]).all(), "test sets do not match"
    df = df.drop(columns="y_b")

    thr_a = float(bundle["threshold"])
    thr_b = float(json.loads(META_PATH.read_text(encoding="utf-8"))["threshold"])
    y = df["y"].to_numpy()
    pred_a = (df["proba_a"].to_numpy() >= thr_a).astype(int)
    pred_b = (df["proba_b"].to_numpy() >= thr_b).astype(int)

    # 3. paired bootstrap (B - A = DistilBERT - baseline)
    paired = paired_bootstrap_diff(
        y, df["proba_a"].to_numpy(), df["proba_b"].to_numpy(), pred_a, pred_b,
        df["product_id"].to_numpy(),
    )

    # 4. error sets
    df["pred_a"], df["pred_b"] = pred_a, pred_b
    df["error_set"] = error_sets(y, pred_a, pred_b)
    df["factors"] = factor_lists(df["text"])
    df["has_factor"] = df["factors"].str.len() > 0
    df["contrast"] = df["text"].str.contains(CONTRAST)

    counts = df["error_set"].value_counts().reindex(SET_ORDER, fill_value=0)
    by_rating = pd.crosstab(df["error_set"], df["rating"]).reindex(SET_ORDER, fill_value=0)
    ex = df[["error_set", "factors"]].explode("factors").dropna()
    factor_share = (
        pd.crosstab(ex["error_set"], ex["factors"])
        .reindex(SET_ORDER, fill_value=0)
        .div(counts.replace(0, np.nan), axis=0)
    )
    factor_share["any_factor"] = df.groupby("error_set")["has_factor"].mean().reindex(SET_ORDER)
    contrast_share = df.groupby("error_set")["contrast"].mean().reindex(SET_ORDER)

    report = {
        "test_n": int(len(df)),
        "thresholds": {"baseline": round(thr_a, 4), "distilbert": round(thr_b, 4)},
        "paired_bootstrap": paired,
        "agreement": {
            "same_prediction": round(float((pred_a == pred_b).mean()), 4),
            "spearman_scores": round(float(df["proba_a"].corr(df["proba_b"], method="spearman")), 4),
        },
        "error_sets": {k: int(v) for k, v in counts.items()},
        "error_sets_by_rating": {k: {str(r): int(n) for r, n in row.items()}
                                 for k, row in by_rating.iterrows()},
        "factor_share_by_set": factor_share.round(3).fillna(0).to_dict(orient="index"),
        "contrast_share_by_set": contrast_share.round(3).fillna(0).to_dict(),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    df.to_parquet(ERRORS_PATH, index=False)

    # console summary
    pd.set_option("display.width", 220)
    for m in ("pr_auc", "f1"):
        p = paired[m]
        print(f"Delta {m} (DistilBERT - baseline): {p['delta']:+.4f}  95% CI {p['95ci']}  "
              f"P(delta<=0)={p['p_delta_le_0']}")
    print(f"Agreement: {report['agreement']}\n")
    print("Error sets by rating:")
    print(by_rating.assign(total=counts).to_string(), "\n")
    print("Share of reviews with contrast cue / any factor:")
    print(pd.DataFrame({"contrast": contrast_share, "any_factor": factor_share["any_factor"]})
          .round(3).to_string(), "\n")
    print("Factor share by set (%):")
    print((factor_share.drop(columns="any_factor") * 100).round(1).T.to_string())
    print(f"\nSaved {OUT_PATH.name} and {ERRORS_PATH.name}")


if __name__ == "__main__":
    main()