import sqlite3
from contextlib import closing

import pytest

from spider_rl import scoring
from spider_rl.filter import build as build_filtered
from spider_rl.scoring import execute, extract_sql, score_reply
from spider_rl.spider import database_file, read_jsonl, variant_files


@pytest.mark.parametrize(
    "reply, sql",
    [
        ("SELECT 1", "SELECT 1"),
        ("Sure:\n```sql\nSELECT a FROM b;\n```\nDone", "SELECT a FROM b"),
        ("The answer is select x from y; select 2", "select x from y"),
        ("WITH t AS (SELECT 1) SELECT * FROM t", "WITH t AS (SELECT 1) SELECT * FROM t"),
        ("USA", ""),
    ],
)
def test_extract_sql(reply, sql):
    assert extract_sql(reply) == sql


def test_splits_share_no_database(data_dir):
    ids = {name: {r["db_id"] for r in read_jsonl(data_dir / f"{name}.jsonl")} for name in ("train", "val", "dev")}
    assert ids["dev"] == {"club"}
    assert not ids["train"] & ids["val"] and not (ids["train"] | ids["val"]) & ids["dev"]
    assert not (data_dir / "spider" / "test_database").exists()


def test_empty_gold_results_are_flagged(data_dir):
    rows = [r for name in ("train", "val") for r in read_jsonl(data_dir / f"{name}.jsonl")]
    assert {r["question"]: r["gold_status"] for r in rows}["Which items cost a million?"] == "empty"


def test_altered_copies_lose_rows_and_keep_foreign_keys(data_dir):
    original = database_file(data_dir, "shop")
    copies = variant_files(data_dir, "shop")
    assert len(copies) == 3
    for copy in copies:
        assert 0 < execute(copy, "SELECT count(*) FROM item")[0][0] < 60
        assert execute(copy, "SELECT count(*) FROM item WHERE owner_id NOT IN (SELECT id FROM owner)") == [(0,)]
    assert execute(original, "SELECT count(*) FROM item") == [(60,)]


def test_scores(data_dir):
    gold = "SELECT count(*) FROM item"

    def score(reply, gold=gold):
        return score_reply(data_dir, "shop", gold, reply)

    assert score("SELECT count(id) FROM item").robust
    lucky = score("SELECT 60")
    assert lucky.correct and not lucky.robust
    assert score("SELECT 61").error == "wrong rows"
    assert score("SELECT nope FROM item").error.startswith("query failed")
    assert score("sixty").error == "no query"
    assert score("SELECT 1", gold="SELECT nope FROM item").error.startswith("gold query failed")


def test_row_order_counts_only_when_gold_orders(data_dir):
    down = "SELECT price FROM item ORDER BY price DESC"
    assert score_reply(data_dir, "shop", "SELECT price FROM item", down).correct
    assert not score_reply(data_dir, "shop", "SELECT price FROM item ORDER BY price", down).correct


def test_runaway_queries_stop(data_dir, monkeypatch):
    db = database_file(data_dir, "shop")
    forever = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT max(x) FROM n"
    with pytest.raises(scoring.QueryFailed, match="interrupted"):
        execute(db, forever, timeout=0.2)
    monkeypatch.setattr(scoring, "MAX_ROWS", 100)
    with pytest.raises(scoring.QueryFailed, match="more than"):
        execute(db, "SELECT 1 FROM item a, item b")


def test_model_sql_cannot_write(data_dir):
    db = database_file(data_dir, "shop")
    with pytest.raises(scoring.QueryFailed, match="readonly"):
        execute(db, "WITH x AS (SELECT 1) DELETE FROM item")
    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT count(*) FROM item").fetchone() == (60,)


def test_filter_keeps_new_correct_queries_only(data_dir):
    train = [r for n in ("train", "val") for r in read_jsonl(data_dir / f"{n}.jsonl")]
    by_question = {r["question"]: r for r in train}
    count, prices, empty = (
        by_question[q]
        for q in ("How many items are there?", "List the prices of items over ten", "Which items cost a million?")
    )
    samples = [
        {"id": count["id"], "replies": ["select COUNT( * ) from item;", "SELECT count(id) FROM item", "SELECT 7"]},
        {"id": prices["id"], "replies": ["SELECT 1", "no idea", "SELECT 2"]},
        {"id": empty["id"], "replies": ["SELECT id FROM item WHERE 0"]},
    ]
    rows, stats = build_filtered(train, samples, [], data_dir, limit=2)
    assert [r["target"] for r in rows if "target" in r] == ["SELECT count(id) FROM item"]
    assert (stats["variant_rows"], stats["repeated_gold_rows"]) == (1, 1)
    assert len(rows) == len(train) + 2
