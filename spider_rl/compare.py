"""The results table: each arm's mean over seeds, paired differences with intervals, and what the errors are.

    python -m spider_rl.compare --arm base=runs/sft-s0/base-dev.jsonl --arm sft=runs/sft-s0/dev.jsonl,runs/sft-s1/dev.jsonl \\
        --arm rl=runs/rl-s0/dev.jsonl --against sft"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from spider_rl.spider import read_jsonl

RESAMPLES = 10_000


def error_kind(record: dict) -> str:
    error = record["error"]
    for kind in ("no query", "gold query failed", "query failed"):
        if error.startswith(kind):
            return kind
    if record["correct"]:
        return "right" if record["robust"] else "right by luck"
    return "wrong rows"


def load_arm(paths: list[Path]) -> list[list[dict]]:
    seeds = [sorted(read_jsonl(path), key=lambda r: r["id"]) for path in paths]
    ids = [r["id"] for r in seeds[0]]
    if any([r["id"] for r in seed] != ids for seed in seeds):
        raise SystemExit(f"{paths}: the seeds were scored on different questions")
    return seeds


def per_question(seeds: list[list[dict]], metric: str) -> np.ndarray:
    return np.array([[r[metric] for r in seed] for seed in seeds], dtype=float).mean(axis=0)


def paired_interval(first: np.ndarray, second: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """``second`` minus ``first`` and its 95% bootstrap interval over questions. Seeds are averaged first, so the
    interval covers the choice of questions and not the spread between training seeds."""
    delta = second - first
    picks = np.random.default_rng(seed).integers(0, len(delta), (RESAMPLES, len(delta)))
    low, high = np.percentile(delta[picks].mean(axis=1), [2.5, 97.5])
    return float(delta.mean()), float(low), float(high)


def compare(arms: dict[str, list[list[dict]]], against: str) -> dict:
    ids = [r["id"] for r in arms[against][0]]
    report = {}
    for name, seeds in arms.items():
        if [r["id"] for r in seeds[0]] != ids:
            raise SystemExit(f"{name} was scored on different questions than {against}")
        entry: dict = {"seeds": len(seeds), "questions": len(ids)}
        for metric in ("correct", "robust"):
            means = [100 * float(np.mean([r[metric] for r in seed])) for seed in seeds]
            entry[metric] = {"mean": round(float(np.mean(means)), 2), "per_seed": [round(m, 2) for m in means]}
            if name != against:
                values = paired_interval(per_question(arms[against], metric), per_question(seeds, metric))
                entry[metric][f"minus_{against}"] = [round(100 * v, 2) for v in values]
        kinds = Counter(error_kind(r) for seed in seeds for r in seed)
        entry["outcomes_percent"] = {k: round(100 * c / (len(ids) * len(seeds)), 2) for k, c in kinds.most_common()}
        report[name] = entry
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Compare arms on the same questions.")
    p.add_argument("--arm", action="append", required=True, metavar="NAME=FILE[,FILE...]")
    p.add_argument("--against", required=True)
    args = p.parse_args()
    arms = {}
    for spec in args.arm:
        name, _, files = spec.partition("=")
        arms[name] = load_arm([Path(f) for f in files.split(",")])
    if args.against not in arms:
        p.error(f"--against {args.against} is not one of the arms")
    print(json.dumps(compare(arms, args.against), indent=2))


if __name__ == "__main__":
    main()
