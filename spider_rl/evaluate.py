"""Score a saved sampler checkpoint, or the base model, after its run has ended. Fireworks bills this sampling.

python -m spider_rl.evaluate --checkpoint <sampler_checkpoint> --out runs/rl-s0/dev.jsonl --yes"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from spider_rl import fireworks_run as fw
from spider_rl.spider import read_jsonl

PREFILL_PER_MILLION, SAMPLE_PER_MILLION = 0.30, 1.00  # Inkling 2 Small, docs.fireworks.ai on 2026-12-25


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--checkpoint", default=None, help="Omit to score the base model.")
    p.add_argument("--split", choices=("val", "dev"), default="dev")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--yes", action="store_true", help="Accept the cost printed without it.")
    args = p.parse_args()
    rows = read_jsonl(args.data_dir / f"{args.split}.jsonl")
    characters = sum(len(m["content"]) for r in rows for m in r["messages"])
    most = characters / 3 * PREFILL_PER_MILLION / 1e6 + len(rows) * fw.MAX_REPLY_TOKENS * SAMPLE_PER_MILLION / 1e6
    print(f"{len(rows)} questions, about ${most:.2f} at most if every reply ran to its limit")
    if not args.yes:
        raise SystemExit("Nothing was sent. Add --yes to run it.")
    fw.require_api_key()
    tokenizer, renderer = fw.load_tokenizer_and_renderer()
    service = fw.make_service()
    source = {"model_path": args.checkpoint} if args.checkpoint else {"base_model": fw.BASE_MODEL}
    client = service.create_sampling_client(**source, tokenizer=tokenizer)
    try:
        scores = asyncio.run(fw.evaluate(client.deployment_sampler, renderer, tokenizer, rows, args.data_dir, args.out))
    finally:
        client.close()
        service.close()
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
