"""Supervised arm on the free tier: train a LoRA, then sample from it while the run is still active.

    python -m spider_rl.sft --run runs/sft-s0 --seed 0 --dev --base-eval --sample-train 8

``--base-eval`` first scores the untouched model. ``--sample-train N`` ends by drawing N replies per train question,
which ``filter.py`` turns into the second-round rows. ``--rows`` trains on a file other than the gold rows."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import deque
from pathlib import Path
from typing import Any

from spider_rl import fireworks_run as fw
from spider_rl.spider import read_jsonl, write_jsonl


def build_datums(renderer: Any, rows: list[dict]) -> list[Any]:
    from training.renderer.base import TrainOnWhat
    from training.utils.supervised import build_datum_from_model_input_and_weights

    datums = []
    for row in rows:
        messages = [*row["messages"], {"role": "assistant", "content": row.get("target", row["gold"])}]
        model_input, weights = renderer.build_supervised_example(messages, TrainOnWhat.LAST_ASSISTANT_MESSAGE)
        if model_input.length > fw.MAX_SEQ_LEN:
            raise ValueError(f"{row['id']} has {model_input.length} tokens, over {fw.MAX_SEQ_LEN}")
        datums.append(build_datum_from_model_input_and_weights(model_input, weights.tolist(), reduction="mean").datum)
    return datums


def batches(count: int, epochs: int, batch_size: int, seed: int) -> list[list[int]]:
    """Every step's row indices, fixed by the seed so a resumed run sees the same order."""
    steps = []
    for epoch in range(epochs):
        order = list(range(count))
        random.Random(f"{seed}-{epoch}").shuffle(order)
        steps += [order[i : i + batch_size] for i in range(0, count, batch_size)]
    return steps


def learning_rate(step: int, total: int, peak: float, warmup: int = 10) -> float:
    """Short warmup, then linear decay to a tenth of the peak. ``step`` counts from 0."""
    if step < warmup:
        return peak * (step + 1) / warmup
    return peak * (1 - 0.9 * (step - warmup) / max(1, total - warmup))


def train(client: Any, datums: list[Any], args: argparse.Namespace, log: fw.RunLog) -> None:
    from fireworks.training.sdk import AdamParams

    plan = batches(len(datums), args.epochs, args.batch_size, args.seed)
    in_flight: deque[tuple[int, Any, Any]] = deque()

    def collect() -> None:
        step, forward, optimizer = in_flight.popleft()
        metrics = forward.result().metrics or {}
        optimizer.result()
        log.write("step", step=step, of=len(plan), loss=round(metrics.get("loss:sum", 0.0) / len(plan[step - 1]), 4))

    for index in range(args.start_step, len(plan)):
        batch = [datums[i] for i in plan[index]]
        forward = client.forward_backward(batch, "cross_entropy")
        rate = learning_rate(index, len(plan), args.learning_rate)
        optimizer = client.optim_step(
            AdamParams(learning_rate=rate, beta1=0.9, beta2=0.95, eps=1e-12, weight_decay=0.0)
        )
        in_flight.append((index + 1, forward, optimizer))
        if len(in_flight) >= 4:
            collect()
        if (index + 1) % args.save_every == 0 and index + 1 < len(plan):
            while in_flight:
                collect()
            log.write("checkpoint", step=index + 1, ref=client.save_state(f"state-{index + 1}").result().path)
    while in_flight:
        collect()


def run(args: argparse.Namespace, service: Any, tokenizer: Any, renderer: Any) -> dict:
    log = fw.RunLog(args.run)
    # Render before a session exists, so a bad row costs nothing.
    train_rows = read_jsonl(args.data_dir / "train.jsonl")
    rows = read_jsonl(args.rows) if args.rows else train_rows
    if args.limit:
        rows, train_rows = rows[: args.limit], train_rows[: args.limit]
    datums = build_datums(renderer, rows)
    val, dev = read_jsonl(args.data_dir / "val.jsonl"), read_jsonl(args.data_dir / "dev.jsonl")
    if args.limit:
        val, dev = val[: args.limit], dev[: args.limit]

    client = service.create_lora_training_client(
        base_model=fw.BASE_MODEL, rank=args.lora_rank, alpha=args.lora_alpha, seed=args.seed, training_tier="free"
    )
    result: dict[str, Any] = {
        "arm": args.arm,
        "seed": args.seed,
        "rows": len(rows),
        "session": service.training_session_name,
    }
    log.write("session", name=service.training_session_name, run=client.run_id)
    if args.resume:
        client.load_state_with_optimizer(args.resume).result()

    def sampler_for(name: str) -> tuple[Any, str]:
        path = client.save_weights_for_sampler(name).result().path
        return service.create_sampling_client(model_path=path, tokenizer=tokenizer), path

    def evaluate(sampling_client: Any, prefix: str) -> dict:
        async def both() -> dict:
            scores = {}
            for name, split in (("val", val), ("dev", dev if args.dev else [])):
                if split:
                    out = args.run / f"{prefix}{name}.jsonl"
                    scores[name] = await fw.evaluate(
                        sampling_client.deployment_sampler, renderer, tokenizer, split, args.data_dir, out
                    )
            return scores

        scores = asyncio.run(both())
        log.write("evaluation", which=prefix or "tuned", **scores)
        return scores

    if args.base_eval:
        sampling_client, _ = sampler_for("base")
        result["base"] = evaluate(sampling_client, "base-")
        sampling_client.close()
    train(client, datums, args, log)
    result["training_checkpoint"] = client.save_state("final-state").result().path
    sampling_client, result["sampler_checkpoint"] = sampler_for("final")
    log.write("trained", training=result["training_checkpoint"], sampler=result["sampler_checkpoint"])
    (args.run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    result["scores"] = evaluate(sampling_client, "")
    if args.sample_train:
        samples = asyncio.run(
            fw.sample_replies(
                sampling_client.deployment_sampler,
                renderer,
                tokenizer,
                train_rows,
                n=args.sample_train,
                temperature=1.0,
                max_tokens=512,
            )
        )
        write_jsonl(args.run / "train_samples.jsonl", samples)
    sampling_client.close()
    (args.run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--arm", default="sft")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--rows", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--resume", default=None, help="A training checkpoint from events.jsonl; needs --start-step.")
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--dev", action="store_true", help="Also score Spider dev. Leave off while tuning.")
    p.add_argument("--base-eval", action="store_true")
    p.add_argument("--sample-train", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="Smoke test: this many rows of every split.")
    args = p.parse_args(argv)
    if args.limit and args.dev:
        p.error("--limit is for smoke tests, which never touch dev")
    if bool(args.resume) != bool(args.start_step):
        p.error("--resume and --start-step go together")
    if args.resume and args.base_eval:
        p.error("--base-eval scores the untouched model, so it cannot follow --resume")
    return args


def main() -> None:
    args = parse_args()
    fw.require_api_key()
    tokenizer, renderer = fw.load_tokenizer_and_renderer()
    service = fw.make_service()
    try:
        print(json.dumps(run(args, service, tokenizer, renderer), indent=2))
    finally:
        session = getattr(service, "training_session_name", None)
        service.close()
        if session:
            fw.delete_session(session)


if __name__ == "__main__":
    main()
