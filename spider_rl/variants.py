"""Altered copies of a database, to catch queries that match the gold rows by luck.

Each copy drops a random share of every table's rows, then drops rows whose foreign key lost its parent, so a query
that leans on referential integrity stays right. This is a homemade check in the spirit of test-suite accuracy
(Zhong et al., 2020). It is not the official Spider test suite, so report it under its own name."""

from __future__ import annotations

import random
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

COPIES = 3
MAX_BYTES = 2_000_000  # larger databases keep only the original: copies would cost disk and slow every reward
KEEP_SHARE = (0.5, 0.7, 0.85)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _foreign_keys(connection: sqlite3.Connection, table: str, tables: dict[str, str]) -> list[tuple]:
    """(child columns, parent table, parent columns) per foreign key whose parent table exists."""
    grouped: dict[int, list[tuple]] = {}
    for key_id, seq, parent, child_col, parent_col, *_ in connection.execute(
        f"PRAGMA foreign_key_list({_quote(table)})"
    ):
        grouped.setdefault(key_id, []).append((seq, parent, child_col, parent_col))
    keys = []
    for parts in grouped.values():
        parts.sort()
        parent = tables.get(parts[0][1].lower())
        if parent is None:
            continue
        columns = [p[3] for p in parts]
        if any(c is None for c in columns):
            info = connection.execute(f"PRAGMA table_info({_quote(parent)})").fetchall()
            columns = [row[1] for row in sorted(info, key=lambda r: r[5]) if row[5]]
        if len(columns) == len(parts):
            keys.append(([p[2] for p in parts], parent, columns))
    return keys


def write_variant(source: Path, target: Path, keep: float, seed: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    rng = random.Random(seed)
    with closing(sqlite3.connect(target)) as connection:
        connection.text_factory = bytes
        connection.execute("PRAGMA foreign_keys = OFF")
        names = [
            n.decode()
            for (n,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL")
        ]
        names = [n for n in names if not n.startswith("sqlite_")]
        for name in names:
            rowids = [r for (r,) in connection.execute(f"SELECT rowid FROM {_quote(name)}")]
            dropped = [(r,) for r in rowids if rng.random() > keep]
            if len(dropped) == len(rowids):
                dropped = dropped[1:]
            connection.executemany(f"DELETE FROM {_quote(name)} WHERE rowid = ?", dropped)
        connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
        tables = {n.lower(): n for n in names}
        keys = [(name, key) for name in names for key in _foreign_keys(connection, name, tables)]
        changed = True
        while changed:
            changed = False
            for child, (child_cols, parent, parent_cols) in keys:
                joined = " AND ".join(
                    f"p.{_quote(pc)} = c.{_quote(cc)}" for cc, pc in zip(child_cols, parent_cols, strict=True)
                )
                present = " AND ".join(f"c.{_quote(cc)} IS NOT NULL" for cc in child_cols)
                cursor = connection.execute(
                    f"DELETE FROM {_quote(child)} WHERE rowid IN (SELECT c.rowid FROM {_quote(child)} c "
                    f"WHERE {present} AND NOT EXISTS (SELECT 1 FROM {_quote(parent)} p WHERE {joined}))"
                )
                changed |= cursor.rowcount > 0
        connection.commit()
        connection.execute("VACUUM")


def build_variants(source: Path, out_dir: Path) -> int:
    """Write the copies of one database. A database that is too large or that cannot be altered gets none."""
    if source.stat().st_size > MAX_BYTES:
        return 0
    try:
        for index, keep in enumerate(KEEP_SHARE[:COPIES]):
            write_variant(source, out_dir / f"v{index}.sqlite", keep, seed=index)
    except sqlite3.Error:
        shutil.rmtree(out_dir, ignore_errors=True)
        return 0
    return COPIES
