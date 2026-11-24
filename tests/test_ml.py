"""Tests for step 2: text building, model selection, metrics, factor lexicon, artifacts"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DB_PATH
from src.ml.data import build_text
from src.ml.factors import tag_factors
from src.ml.metrics import best_f1_threshold, grouped_bootstrap_ci, threshold_metrics
from src.ml.train_baseline import MODEL_PATH, select_config

#build_text
def test_build_text_concatenates_title_and_body():
    df = pd.DataFrame({
        "review_title": ["Great", None, "   "],
        "review_text": ["Love it.", "No title here.", "Blank title."],
    })
    assert build_text(df, use_title=True).tolist() == ["Great. Love it.", "No title here.", "Blank title."]
    assert build_text(df, use_title=False).tolist() == ["Love it.", "No title here.", "Blank title."]

#Model selection rule
GRID = [
    {"use_title": False, "C": 1.0, "val_pr_auc": 0.90},
    {"use_title": False, "C": 10.0, "val_pr_auc": 0.95},
    {"use_title": True, "C": 1.0, "val_pr_auc": 0.94},
    {"use_title": True, "C": 3.0, "val_pr_auc": 0.9585},
    {"use_title": True, "C": 10.0, "val_pr_auc": 0.9595},
    {"use_title": True, "C": 30.0, "val_pr_auc": 0.9600},
]

def test_select_config_prefers_smallest_c_on_plateau():
    sel = select_config(GRID, tol=0.002)
    assert sel["use_title"] is True
    assert sel["C"] == 3.0

def test_select_config_without_tolerance_takes_best():
    assert select_config(GRID, tol=0.0)["C"] == 30.0


#Metrics
def test_best_f1_threshold_perfect_separation():
    threshold, f1 = best_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert f1 == pytest.approx(1.0)
    assert 0.2 < threshold <= 0.8

def test_threshold_metrics_known_values():
    m = threshold_metrics(np.array([0, 1, 1, 0]), np.array([0.6, 0.7, 0.2, 0.1]), 0.5)
    assert (m["precision"], m["recall"], m["f1"]) == (0.5, 0.5, 0.5)

def test_grouped_bootstrap_ci_is_valid_and_reproducible():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(20), 10)
    y = rng.integers(0, 2, size=200)
    scores = np.clip(y * 0.6 + rng.random(200) * 0.5, 0, 1)
    y_pred = (scores >= 0.5).astype(int)

    a = grouped_bootstrap_ci(y, scores, y_pred, groups, n_boot=200, seed=1)
    b = grouped_bootstrap_ci(y, scores, y_pred, groups, n_boot=200, seed=1)
    assert a == b
    assert 0 < a["n_boot"] <= 200
    for key in ("pr_auc_95ci", "f1_95ci"):
        lo, hi = a[key]
        assert 0.0 <= lo <= hi <= 1.0

#Factor lexicon (regression cases from the spot-checks)
@pytest.mark.parametrize("text, factor, expected", [
    ("This broke me out all over my face", "skin_reaction", True),
    ("No breakouts at all, love it", "skin_reaction", False),
    ("Great anti-inflammatory ingredients", "skin_reaction", False),
    ("My skin felt inflamed for days", "skin_reaction", True),
    ("It didn't work for me", "no_effect", True),
    ("It didn\u2019t work for me", "no_effect", True),
    ("Totally worth the hype", "hype", False),
    ("So overhyped and over rated", "hype", True),
    ("Fragrance-free formula", "scent", False),
    ("Great for my very dry skin", "dryness", False),
    ("It left my skin so dry", "dryness", True),
    ("Not sticky at all", "texture", False),
    ("This turned me orange", "color_finish", True),
    ("Lovely orange scent", "color_finish", False),
    ("I returned it the next day", "return_intent", True),
])
def test_factor_lexicon_cases(text, factor, expected):
    assert bool(tag_factors(pd.Series([text]))[factor].iloc[0]) is expected

#Integration: database and saved model (skipped if artifacts are missing)
@pytest.mark.skipif(not DB_PATH.exists(), reason="DuckDB file not built")
def test_load_splits_shapes_and_no_leakage():
    from src.ml.data import load_splits

    splits = load_splits()
    assert {k: len(v) for k, v in splits.items()} == {"train": 70_000, "val": 15_000, "test": 15_000}
    for df in splits.values():
        assert "is_recommended" not in df.columns
        assert (df["text"].str.len() > 0).all()
        assert set(df["y"].unique()) <= {0, 1}

@pytest.mark.skipif(not MODEL_PATH.exists(), reason="baseline model not trained")
def test_saved_model_sanity():
    import joblib

    bundle = joblib.load(MODEL_PATH)
    assert {"pipeline", "threshold", "use_title", "C"} <= set(bundle)
    assert 0.0 < bundle["threshold"] < 1.0
    scores = bundle["pipeline"].predict_proba([
        "Waste of money. Broke me out terribly and I am returning it.",
        "Love it! My skin is so soft and glowing, highly recommend.",
    ])[:, 1]
    assert scores[0] >= bundle["threshold"] > scores[1]