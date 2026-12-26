"""Execution accuracy. The query in a reply runs on the database and its rows are compared with the gold query's:
as a multiset, or in order when the gold query orders them."""

from __future__ import annotations

import functools
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from spider_rl.spider import connect_read_only, database_file, variant_files

TIMEOUT_SECONDS = 30.0
MAX_ROWS = 200_000  # a runaway cross join must not fill memory

_FENCED = re.compile(r"```[a-zA-Z]*\s*\n?(.*?)```", re.DOTALL)
_QUERY_START = re.compile(r"\b(SELECT|WITH)\b", re.IGNORECASE)
_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


class QueryFailed(Exception):
    pass


def extract_sql(reply: str) -> str:
    """The first fenced block if there is one, else the text from the first ``SELECT`` or ``WITH``, cut at the
    first semicolon. Empty when there is no query."""
    if fenced := _FENCED.search(reply):
        reply = fenced.group(1)
    start = _QUERY_START.search(reply)
    return reply[start.start() :].split(";", 1)[0].strip() if start else ""


def execute(db_file: Path, sql: str, timeout: float = TIMEOUT_SECONDS) -> list[tuple]:
    """The query's rows. Raises ``QueryFailed`` on an error, past ``timeout`` seconds or past ``MAX_ROWS`` rows."""
    deadline = time.monotonic() + timeout
    try:
        with closing(connect_read_only(db_file)) as connection:
            connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
            rows = connection.execute(sql).fetchmany(MAX_ROWS + 1)
    except (sqlite3.Error, sqlite3.Warning, OverflowError, ValueError) as error:
        raise QueryFailed(str(error)) from error
    if len(rows) > MAX_ROWS:
        raise QueryFailed(f"more than {MAX_ROWS} rows")
    return rows


@functools.lru_cache(maxsize=4096)
def gold_rows(db_file: Path, gold_sql: str) -> list[tuple]:
    return execute(db_file, gold_sql)


def results_match(gold: list[tuple], predicted: list[tuple], ordered: bool) -> bool:
    if len(gold) != len(predicted):
        return False
    return gold == predicted if ordered else Counter(gold) == Counter(predicted)


@dataclass(frozen=True)
class Score:
    correct: bool
    """Returns the gold rows on the original database: Spider execution accuracy."""
    robust: bool
    """Correct, and also returns the gold rows on every altered copy of the database."""
    sql: str
    error: str = ""


def score_reply(data_dir: Path, db_id: str, gold_sql: str, reply: str, timeout: float = TIMEOUT_SECONDS) -> Score:
    sql = extract_sql(reply)
    if not sql:
        return Score(False, False, "", "no query")
    ordered = bool(_ORDER_BY.search(gold_sql))

    def matches(db_file: Path) -> bool:
        return results_match(gold_rows(db_file, gold_sql), execute(db_file, sql, timeout), ordered)

    original = database_file(data_dir, db_id)
    try:
        gold_rows(original, gold_sql)
    except QueryFailed as error:
        return Score(False, False, sql, f"gold query failed: {error}")
    try:
        if not matches(original):
            return Score(False, False, sql, "wrong rows")
    except QueryFailed as error:
        return Score(False, False, sql, f"query failed: {error}")
    for variant in variant_files(data_dir, db_id):
        try:
            if not matches(variant):
                return Score(True, False, sql, "wrong rows on an altered copy")
        except QueryFailed as error:
            return Score(True, False, sql, f"failed on an altered copy: {error}")
    return Score(True, True, sql)
