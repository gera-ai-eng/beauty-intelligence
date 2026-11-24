"""Step 3 tests: Transformer batching, model comparison, lexicon evaluation helpers"""
import numpy as np
import pandas as pd
import pytest

from src.ml.factors import tag_factors
from src.ml.metrics import paired_bootstrap_diff

#Transformer batching
def _train_module():
    pytest.importorskip("torch")
    from src.nlp import train_transformer
    return train_transformer

def test_grouped_batches_cover_all_indices_once():
    tt = _train_module()
    rng = np.random.default_rng(0)
    lengths = rng.integers(5, 256, size=1003)
    batches = tt.grouped_batches(lengths, batch_size=16, mega=16*50, rng=np.random.default_rng(1))
    flat = np.concatenate(batches)
    assert sorted(flat.tolist()) == list(range(1003))
    assert all(len(b) <= 16 for b in batches)
    assert sum(len(b) < 16 for b in batches) <= int(np.ceil(1003 / 800))

def test_grouped_batches_reduce_padding():
    tt = _train_module()
    rng = np.random.default_rng(0)
    lengths = np.minimum(rng.lognormal(np.log(67), 0.6, 15000).astype(int) + 2, 256)
    grouped = tt.grouped_batches(lengths, 16, 800, np.random.default_rng(42))
    idx = np.random.default_rng(42).permutation(len(lengths))
    random_ = [idx[i:i + 16] for i in range(0, len(idx), 16)]
    pad = lambda bs: np.mean([lengths[b].max() for b in bs])
    assert pad(grouped) < 0.6 * pad(random_)

def test_grouped_batches_deterministic():
    tt = _train_module()
    lengths = np.arange(100)
    a = tt.grouped_batches(lengths, 8, 40, np.random.default_rng(7))
    b = tt.grouped_batches(lengths, 8, 40, np.random.default_rng(7))
    assert all((x == y).all() for x, y in zip(a, b))

def test_collate_dynamic_padding():
    tt = _train_module()
    ids, mask = tt.collate([[101, 5, 102], [101, 102]], pad_id=0)
    assert ids.tolist() == [[101, 5, 102], [101, 102, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 1, 0]]

def test_select_epoch_plateau_rule():
    tt = _train_module()
    hist = [{"epoch": 1, "val_pr_auc": 0.9700}, {"epoch": 2, "val_pr_auc": 0.9715}]
    assert tt.select_epoch(hist, tol=0.002)["epoch"] == 1
    hist[1]["val_pr_auc"] = 0.9723
    assert tt.select_epoch(hist, tol=0.002)["epoch"] == 2


#Paired bootstrap
def _synthetic(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    groups = rng.integers(0, 100, n)
    noise = rng.random(n)
    return y, groups, y * 0.3 + noise, y * 0.6 + noise

def test_paired_bootstrap_identity_is_zero():
    y, g, a, _ = _synthetic()
    res = paired_bootstrap_diff(y, a, a, (a > .65).astype(int), (a > .65).astype(int), g, n_boot=200)
    assert res["pr_auc"]["delta"] == 0 and res["pr_auc"]["95ci"] == [0.0, 0.0]
    assert res["f1"]["delta"] == 0

def test_paired_bootstrap_detects_improvement():
    y, g, a, b =  _synthetic()
    res = paired_bootstrap_diff(y, a, b, (a > .65).astype(int), (b > .8).astype(int), g, n_boot=200)
    assert res["pr_auc"]["delta"] > 0 and res["pr_auc"]["95ci"][0] > 0
    assert res["pr_auc"]["p_delta_le_0"] == 0
    assert res["direction"] == "B - A"


def test_paired_bootstrap_is_antisymmetric():
    y, g, a, b = _synthetic()
    pa, pb = (a > .65).astype(int), (b > .8).astype(int)
    ab = paired_bootstrap_diff(y, a, b, pa, pb, g, n_boot=100)
    ba = paired_bootstrap_diff(y, b, a, pb, pa, g, n_boot=100)
    assert ab["pr_auc"]["delta"] == pytest.approx(-ba["pr_auc"]["delta"])


#Error sets
def test_error_sets_mapping():
    pytest.importorskip("transformers")
    from src.nlp.compare_models import error_sets
    y      = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    pred_a = np.array([1, 0, 0, 1, 0, 1, 1, 0])
    pred_b = np.array([1, 0, 1, 0, 0, 1, 0, 1])
    assert error_sets(y, pred_a, pred_b).tolist() == [
        "tp_both", "fn_both", "fn_fixed", "fn_new", "tn_both", "fp_both", "fp_fixed", "fp_new"]


#Lexicon evaluation
def _lexicon_eval():
    pytest.importorskip("duckdb")
    from src.nlp import lexicon_eval
    return lexicon_eval


TEXTS = ["did nothing for my redness", "the redness reduction is great", "broke me out badly",
         "smells awful", "not for oily skin", "love it", "redness everywhere after use"]
Y = np.array([1, 0, 1, 1, 1, 0, 1])
IDS = [f"r{i}" for i in range(len(TEXTS))]


def test_factor_stats_definitions():
    le = _lexicon_eval()
    tags = tag_factors(pd.Series(TEXTS, index=IDS), version=2)
    st = le.factor_stats(tags, Y)
    row = st.loc["skin_type_mismatch"]
    assert row["pct_reviews"] == pytest.approx(1 / 7)
    assert row["pct_neg"] == 1.0
    assert row["lift"] == pytest.approx(1 / Y.mean())
    assert row["share_of_negatives"] == pytest.approx(1 / Y.sum())


def test_skin_reaction_transition_partitions_v1_matches():
    le = _lexicon_eval()
    s = pd.Series(TEXTS, index=IDS)
    t1, t2 = tag_factors(s, version=1), tag_factors(s, version=2)
    tr = le.skin_reaction_transition(t1, t2, Y)
    assert tr["n"].sum() == t1["skin_reaction"].sum()
    assert tr.loc["kept_skin_reaction", "n"] == 1
    assert tr.loc["moved_condition_not_treated", "n"] == 1
    assert tr["share"].sum() == pytest.approx(1.0)


def test_topic_coverage_rule():
    le = _lexicon_eval()
    tags = tag_factors(pd.Series(TEXTS, index=IDS), version=2)
    doc = pd.DataFrame({"review_id": IDS, "topic": [0, 0, 0, 1, 1, -1, 0]})
    cov = le.topic_coverage(tags, doc)
    assert list(cov.index) == [0, 1]
    assert cov.loc[1, "covered"] and cov.loc[1, "dom_share"] == 0.5
    assert not cov.loc[0, "covered"]