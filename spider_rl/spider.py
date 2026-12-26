"""Spider rows, the chat prompt one becomes, and where its databases live."""

from __future__ import annotations

import functools
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "You write one SQLite query that answers the question over the database below. Reply with the query only."
)


def database_file(data_dir: Path, db_id: str) -> Path:
    return data_dir / "spider" / "database" / db_id / f"{db_id}.sqlite"


def variant_files(data_dir: Path, db_id: str) -> list[Path]:
    """The altered copies of a database that ``variants.py`` wrote (none for a database it skipped)."""
    return sorted((data_dir / "variants" / db_id).glob("v*.sqlite"))


def connect_read_only(db_file: Path) -> sqlite3.Connection:
    """Read-only. Text decodes with replacement because some Spider databases hold bytes that are not UTF-8."""
    connection = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, check_same_thread=False)
    connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    return connection


@functools.cache
def schema_text(db_file: Path) -> str:
    """The database's ``CREATE TABLE`` statements, in creation order, as SQLite stored them."""
    with closing(connect_read_only(db_file)) as connection:
        statements = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL "
            "AND name != 'sqlite_sequence' ORDER BY rowid"
        ).fetchall()
    return ";\n".join(sql.strip() for (sql,) in statements) + ";"


@functools.cache
def schema_fingerprint(db_file: Path) -> frozenset[tuple[str, tuple[str, ...]]]:
    """Lowercased table names with their sorted columns: equal for two databases holding the same tables."""
    with closing(connect_read_only(db_file)) as connection:
        names = [n for (n,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return frozenset(
            (n.lower(), tuple(sorted(c[1].lower() for c in connection.execute(f'PRAGMA table_info("{n}")'))))
            for n in names
            if n != "sqlite_sequence"
        )


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def prompt_messages(question: str, db_file: Path) -> list[dict[str, str]]:
    user = f"Database schema:\n{schema_text(db_file)}\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
