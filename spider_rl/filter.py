"""Second-round rows from execution-filtered self-training: the gold rows, plus the model's own queries that return the
gold rows and are written differently. A question no sample answered gets one more gold copy. The method is the one
from our Halo entry, where Ratul Chakraborty's round used it on Inkling 2 Mini.

    python -m spider_rl.filter --samples runs/sft-s0/train_samples.jsonl --out data/filtered-s0.jsonl"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from spider_rl.dedupe import dedupe
from spider_rl.scoring import score_reply
from spider_rl.spider import normalize_whitespace, read_jsonl, write_jsonl

_OPERATOR = re.compile(r"\s*([=<>!,()*])\s*")


def canonical(sql: str) -> str:
    return _OPERATOR.sub(r"\1", normalize_whitespace(sql).rstrip(";").strip().lower())


def _correct_queries(job: tuple[Path, dict, list[str]]) -> list[str]:
    data_dir, row, replies = job
    scores = [score_reply(data_dir, row["db_id"], row["gold"], reply, timeout=5.0) for reply in replies]
    return [s.sql for s in scores if s.correct]


def build(rows: list[dict], samples: list[dict], dev: list[dict], data_dir: Path, limit: int) -> tuple[list, dict]:
    """A question whose gold query returns nothing keeps only its gold row: any empty result would match it."""
    replies = {s["id"]: s["replies"] for s in samples}
    usable = [r for r in rows if r["gold_status"] == "ok" and r["id"] in replies]
    with ProcessPoolExecutor() as pool:
        jobs = [(data_dir, r, replies[r["id"]]) for r in usable]
        correct = dict(zip((r["id"] for r in usable), pool.map(_correct_queries, jobs, chunksize=16), strict=True))
    candidates = []
    for row in usable:
        seen = {canonical(row["gold"])}
        for sql in correct[row["id"]]:
            if canonical(sql) not in seen and len(seen) <= limit:
                seen.add(canonical(sql))
                candidates.append({**row, "gold": sql, "target": sql, "source": row["id"]})
    kept, report = dedupe(candidates, ["question", "gold"], [("spider_dev", dev, ["question", "gold"])])
    unsolved = [r for r in usable if not correct[r["id"]]]
    out = [*rows, *({**r, "id": f"{r['source']}-x{i}"} for i, r in enumerate(kept))]
    out += [{**r, "id": f"{r['id']}-again"} for r in unsolved]
    drawn = sum(len(replies[r["id"]]) for r in usable)
    stats = {
        "gold_rows": len(rows),
        "variant_rows": len(kept),
        "repeated_gold_rows": len(unsolved),
        "variants_dropped_overlap_with_dev": report["dropped"],
        "sample_accuracy": sum(map(len, correct.values())) / drawn if drawn else 0.0,
    }
    return out, stats


def main() -> None:
    p = argparse.ArgumentParser(description="Build the execution-filtered training rows.")
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--per-question", type=int, default=2)
    args = p.parse_args()
    rows, dev = read_jsonl(args.data_dir / "train.jsonl"), read_jsonl(args.data_dir / "dev.jsonl")
    out, stats = build(rows, read_jsonl(args.samples), dev, args.data_dir, args.per_question)
    write_jsonl(args.out, out)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
