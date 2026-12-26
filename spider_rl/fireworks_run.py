"""What every arm shares: the model, sampling replies from a checkpoint, scoring them, and the run log."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spider_rl.scoring import score_reply
from spider_rl.spider import write_jsonl

BASE_MODEL = "accounts/fireworks/models/inkling-2-small"
TOKENIZER = "thinkingmachines/Inkling-2-Small"
TOKENIZER_REVISION = "2ad1157016e1aac77b6ff1b770e7c05229403134"
RENDERER = "inkling2_disable_thinking"
MAX_SEQ_LEN = 32768
MAX_REPLY_TOKENS = 2048
CONCURRENCY = 64


def require_api_key() -> str:
    """The key, from the environment or the git-ignored ``.env``."""
    if "FIREWORKS_API_KEY" not in os.environ and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "FIREWORKS_API_KEY" and value.strip():
                os.environ["FIREWORKS_API_KEY"] = value.strip().strip("\"'")
    if not os.environ.get("FIREWORKS_API_KEY"):
        raise SystemExit("Put FIREWORKS_API_KEY=... in .env, or export it.")
    return os.environ["FIREWORKS_API_KEY"]


def make_service() -> Any:
    from fireworks.training.sdk import FiretitanServiceClient

    return FiretitanServiceClient(api_key=require_api_key(), base_url="https://api.fireworks.ai/training/v1/serverless")


def delete_session(name: str) -> None:
    """Free the account's one free slot for this model. Saved checkpoints outlive the session."""
    from fireworks.training.sdk import FireworksClient

    client = FireworksClient(api_key=require_api_key(), base_url="https://api.fireworks.ai")
    try:
        client.delete_training_session(name)
    finally:
        client.close()


def load_tokenizer_and_renderer() -> tuple[Any, Any]:
    from training.utils import build_renderer, load_tokenizer

    tokenizer = load_tokenizer(TOKENIZER, TOKENIZER_REVISION, base_model=BASE_MODEL)
    return tokenizer, build_renderer(tokenizer, TOKENIZER, RENDERER, load_image_processor=False)


class RunLog:
    """``events.jsonl`` in the run directory: every step, checkpoint and session, so a stopped run can go on."""

    def __init__(self, run_dir: Path) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        self.dir = run_dir
        self.path = run_dir / "events.jsonl"

    def write(self, event: str, **fields: Any) -> None:
        with self.path.open("a") as fh:
            fh.write(json.dumps({"event": event, "time": round(time.time(), 1), **fields}) + "\n")
        print(event, " ".join(f"{k}={v}" for k, v in fields.items()), flush=True)


def _reply_text(renderer: Any, tokens: list[int]) -> str:
    from training.renderer import get_text_content

    message, _termination = renderer.parse_response(tokens)
    return get_text_content(message)


async def sample_replies(
    sampler: Any,
    renderer: Any,
    tokenizer: Any,
    rows: Sequence[dict],
    *,
    n: int = 1,
    temperature: float = 0.0,
    max_tokens: int = MAX_REPLY_TOKENS,
    concurrency: int = CONCURRENCY,
    retries: int = 4,
) -> list[dict]:
    """``{id, replies, finish_reasons, tokens}`` per row. ``sampler`` has ``sample_with_prompt_tokens``. A row that
    still fails after ``retries`` raises: a sampling outage must not be scored as a wrong answer."""
    from training.utils.rl.rollout.renderer import model_input_to_token_ids

    stop = [tokenizer.decode([s], skip_special_tokens=False) for s in renderer.get_stop_sequences()]
    gate = asyncio.Semaphore(concurrency)

    async def one(row: dict) -> dict:
        prompt = model_input_to_token_ids(renderer.build_generation_prompt(row["messages"]))
        async with gate:
            for attempt in range(retries + 1):
                try:
                    done = await sampler.sample_with_prompt_tokens(
                        prompt,
                        n=n,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=1.0,
                        top_k=0,
                        max_seq_len=MAX_SEQ_LEN,
                        stop=stop,
                        http_timeout=600,
                    )
                    if len(done) != n:
                        raise RuntimeError(f"asked for {n} samples, got {len(done)}")
                    break
                except Exception:
                    if attempt == retries:
                        raise
                    await asyncio.sleep(2**attempt)
        replies = [list(c.full_tokens[int(c.prompt_len) :]) for c in done]
        return {
            "id": row["id"],
            "replies": [_reply_text(renderer, tokens) for tokens in replies],
            "finish_reasons": [c.finish_reason for c in done],
            "tokens": [len(tokens) for tokens in replies],
        }

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(one(row)) for row in rows]
    return [task.result() for task in tasks]


async def evaluate(
    sampler: Any, renderer: Any, tokenizer: Any, rows: Sequence[dict], data_dir: Path, out: Path
) -> dict[str, float]:
    """Greedy replies to ``rows``, scored. Writes one record per row to ``out`` and returns the headline numbers."""
    samples = await sample_replies(sampler, renderer, tokenizer, rows)
    gate = asyncio.Semaphore(os.cpu_count() or 4)

    async def score(row: dict, sample: dict) -> dict:
        async with gate:
            result = await asyncio.to_thread(score_reply, data_dir, row["db_id"], row["gold"], sample["replies"][0])
        return {
            "id": row["id"],
            "db_id": row["db_id"],
            "correct": result.correct,
            "robust": result.robust,
            "error": result.error,
            "sql": result.sql,
            "gold": row["gold"],
            "reply": sample["replies"][0],
            "finish_reason": sample["finish_reasons"][0],
            "tokens": sample["tokens"][0],
        }

    records = list(await asyncio.gather(*(score(r, s) for r, s in zip(rows, samples, strict=True))))
    write_jsonl(out, records)
    n = len(records)
    return {
        "n": n,
        "execution_accuracy": sum(r["correct"] for r in records) / n,
        "robust_accuracy": sum(r["robust"] for r in records) / n,
        "mean_tokens": sum(r["tokens"] for r in records) / n,
    }
