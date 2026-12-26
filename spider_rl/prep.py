"""Build train, validation and dev rows from the Spider zip.

    python -m spider_rl.prep --spider-zip ~/Downloads/spider.zip

Dev is Spider's own dev split. Validation is a set of whole databases held out of Spider train, so tuning choices never
touch dev. A train row goes when its database is in dev, has a dev database's tables and columns, or when its question
plus SQL overlaps a dev item."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

from spider_rl import variants
from spider_rl.dedupe import dedupe
from spider_rl.scoring import QueryFailed, execute
from spider_rl.spider import (
    database_file,
    normalize_whitespace,
    prompt_messages,
    schema_fingerprint,
    write_jsonl,
)

DEDUPE_FIELDS = ["question", "gold"]
VAL_ROWS = 300


def unpack(archive_path: Path, data_dir: Path) -> None:
    """Extract only the two split files and the SQLite databases, whatever folder the zip nests them in."""
    target = data_dir / "spider"
    if (target / "dev.json").exists():
        return
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            if "__MACOSX" in path.parts or path.name.startswith("."):
                continue
            if path.name in ("train_spider.json", "dev.json"):
                out = target / path.name
            elif path.suffix == ".sqlite" and len(path.parts) >= 3 and path.parts[-3] == "database":
                out = target / "database" / path.parts[-2] / path.name
            else:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, out.open("wb") as sink:
                shutil.copyfileobj(source, sink)


def make_rows(data_dir: Path, split_file: str, prefix: str) -> list[dict]:
    rows = []
    for index, item in enumerate(json.loads((data_dir / "spider" / split_file).read_text())):
        db_file = database_file(data_dir, item["db_id"])
        rows.append(
            {
                "id": f"{prefix}-{index}",
                "db_id": item["db_id"],
                "question": item["question"],
                "gold": normalize_whitespace(item["query"]),
                "messages": prompt_messages(item["question"], db_file),
            }
        )
    return rows


def drop_dev_databases(train: list[dict], dev: list[dict], data_dir: Path) -> tuple[list[dict], int]:
    dev_ids = {row["db_id"] for row in dev}
    dev_prints = {schema_fingerprint(database_file(data_dir, db_id)) for db_id in dev_ids}
    kept = [
        row
        for row in train
        if row["db_id"] not in dev_ids and schema_fingerprint(database_file(data_dir, row["db_id"])) not in dev_prints
    ]
    return kept, len(train) - len(kept)


def split_validation(train: list[dict], size: int, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Whole databases, picked at random, until validation holds at least ``size`` rows."""
    db_ids = sorted({row["db_id"] for row in train})
    random.Random(seed).shuffle(db_ids)
    held: set[str] = set()
    count = 0
    for db_id in db_ids:
        if count >= size:
            break
        held.add(db_id)
        count += sum(row["db_id"] == db_id for row in train)
    return [r for r in train if r["db_id"] not in held], [r for r in train if r["db_id"] in held]


def _gold_status(job: tuple[Path, str]) -> str:
    db_file, sql = job
    try:
        return "ok" if execute(db_file, sql) else "empty"
    except QueryFailed:
        return "failed"


def _variants(job: tuple[Path, Path]) -> int:
    return variants.build_variants(*job)


def build(data_dir: Path, val_rows: int = VAL_ROWS) -> dict:
    train = make_rows(data_dir, "train_spider.json", "train")
    dev = make_rows(data_dir, "dev.json", "dev")
    total = len(train)
    train, database_drops = drop_dev_databases(train, dev, data_dir)
    train, dedupe_report = dedupe(train, DEDUPE_FIELDS, [("spider_dev", dev, DEDUPE_FIELDS)])
    train, val = split_validation(train, val_rows)

    everything = [*train, *val, *dev]
    db_ids = sorted({row["db_id"] for row in everything})
    with ProcessPoolExecutor() as pool:
        statuses = pool.map(
            _gold_status, [(database_file(data_dir, r["db_id"]), r["gold"]) for r in everything], chunksize=32
        )
        for row, status in zip(everything, statuses, strict=True):
            row["gold_status"] = status
        copies = list(pool.map(_variants, [(database_file(data_dir, d), data_dir / "variants" / d) for d in db_ids]))

    for name, rows in (("train", train), ("val", val), ("dev", dev)):
        write_jsonl(data_dir / f"{name}.jsonl", rows)
    report = {
        "spider_train": total,
        "dropped_database_in_dev": database_drops,
        "dropped_overlap_with_dev": dedupe_report["dropped"],
        "train": len(train),
        "val": len(val),
        "dev": len(dev),
        "train_gold_status": {s: sum(r["gold_status"] == s for r in train) for s in ("ok", "empty", "failed")},
        "databases": len(db_ids),
        "databases_without_altered_copies": sum(c == 0 for c in copies),
    }
    (data_dir / "prep_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spider-zip", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    archive = args.spider_zip.expanduser()
    with archive.open("rb") as fh:
        print("zip sha256", hashlib.file_digest(fh, "sha256").hexdigest())
    unpack(archive, args.data_dir)
    print(json.dumps(build(args.data_dir), indent=2))


if __name__ == "__main__":
    main()
