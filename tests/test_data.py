"""Data quality tests on the clean table."""

import duckdb
import pytest

from src.config import DB_PATH

pytestmark = pytest.mark.skipif(not DB_PATH.exists(), reason="runt the data pipeline first")

@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect(str(DB_PATH), read_only=True)
    yield connection
    connection.close()

def scalar(con, sql):
    return con.execute(sql).fetchone()[0]

def test_review_id_is_unique(con):
    total = scalar(con, "SELECT count(*) FROM reviews_clean")
    distinct = scalar(con, "SELECT count(DISTINCT review_id) FROM reviews_clean")
    assert total == distinct

def test_no_missing_text_or_product(con):
    assert scalar(con, """
        SELECT count(*) FROM reviews_clean
        WHERE review_text IS NULL OR product_id IS NULL
    """) == 0

def test_rating_in_range(con):
    assert scalar(con, "SELECT count(*) FROM reviews_clean WHERE rating NOT BETWEEN 1 AND 5") == 0

def test_is_negative_matches_rating(con):
    assert scalar(con, """
        SELECT count(*) FROM reviews_clean
        WHERE is_negative <> (rating <= 2)
    """) == 0

def test_no_exact_duplicates(con):
    assert scalar(con, """
        SELECT count(*) FROM (
            SELECT author_id, product_id, review_text
            FROM reviews_clean
            GROUP BY ALL HAVING count(*) > 1
        )
    """) == 0


def test_every_product_has_exactly_one_split(con):
    # No product may appear in two splits (product leakage)
    assert scalar(con, """
        SELECT count(*) FROM (
            SELECT product_id FROM reviews_with_split
            GROUP BY product_id HAVING count(DISTINCT split) > 1
        )
    """) == 0
    # Every product of reviews_clean received a split
    assert scalar(con, "SELECT count(DISTINCT product_id) FROM reviews_clean") == \
           scalar(con, "SELECT count(*) FROM product_split")


@pytest.mark.parametrize("split, expected", [("train", 70_000), ("val", 15_000), ("test", 15_000)])
def test_sample_sizes(con, split, expected):
    assert scalar(con, f"SELECT count(*) FROM sample_ml WHERE split = '{split}'") == expected


def test_sample_ids_are_unique_and_exist(con):
    assert scalar(con, "SELECT count(DISTINCT review_id) FROM sample_ml") == 100_000
    assert scalar(con, "SELECT count(*) FROM sample_ml_reviews") == 100_000


def test_train_is_rebalanced_to_30_percent(con):
    assert scalar(con, """
        SELECT sum(is_negative::INT) FROM sample_ml_reviews WHERE split = 'train'
    """) == 21_000


def test_sample_respects_eda_filters(con):
    # No 3-star reviews and at least 5 words (EDA decisions)
    assert scalar(con, """
        SELECT count(*) FROM sample_ml_reviews
        WHERE rating = 3 OR text_len_words < 5
    """) == 0


def test_bert_subset_is_inside_train(con):
    assert scalar(con, "SELECT count(*) FROM sample_ml WHERE in_bert_subset") == 15_000
    assert scalar(con, "SELECT count(*) FROM sample_ml WHERE in_bert_subset AND split <> 'train'") == 0