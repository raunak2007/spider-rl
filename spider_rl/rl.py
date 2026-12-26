"""RL arm on the free tier: GRPO with query execution as the reward, through the Fireworks serverless recipe.

    python -m spider_rl.rl --run runs/rl-s0 --seed 0 --init <training_checkpoint of runs/sft-s0> --dev

It starts from the same gold-SFT checkpoint the filtered arm samples from, so the two arms differ only in what they do
with execution feedback. ``--reward robust`` also asks for the right rows on the altered copies of the database."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path
from typing import Any

from spider_rl import fireworks_run as fw
from spider_rl.scoring import score_reply
from spider_rl.spider import read_jsonl

NEVER = 10**9


def reward(data_dir: Path, row: dict, reply: str, kind: str) -> float:
    score = score_reply(data_dir, row["db_id"], row["gold"], reply, timeout=5.0)
    return float(score.robust if kind == "robust" else score.correct)


class SqlTask:
    """Builds the recipe's rollout function and its evaluation, which share one sampler and one renderer."""

    def __init__(self, args: argparse.Namespace, renderer: Any = None) -> None:
        self.args = args
        self.renderer = renderer
        self.setup: Any = None
        self.scores: dict[str, dict] = {}

    def rollout_factory(self, setup: Any) -> Any:
        from training.renderer import get_text_content
        from training.utils import build_renderer
        from training.utils.rl.rollout import single_turn_renderer_rollout

        self.setup = setup
        if self.renderer is None:
            self.renderer = build_renderer(setup.tokenizer, fw.TOKENIZER, fw.RENDERER, load_image_processor=False)

        async def grade(row: dict, message: Any, _parsed: bool) -> float:
            return await asyncio.to_thread(reward, self.args.data_dir, row, get_text_content(message), self.args.reward)

        async def rollout(row: dict) -> Any:
            return await single_turn_renderer_rollout(
                row,
                renderer=self.renderer,
                sample_with_prompt_tokens=setup.sampler.sample_with_prompt_tokens,
                message_builder=lambda r: r["messages"],
                reward_fn=grade,
                sample_kwargs=setup.sample_kwargs,
                tokenizer=setup.tokenizer,
            )

        return rollout

    async def evaluate(self, step: int, _rollout: Any) -> dict[str, float]:
        """Validation every time. Dev only after the last step: with ``--dev`` the recipe calls this twice, before
        training and after it, so a step past 0 is the end."""
        splits = ["val", *(["dev"] if self.args.dev and step > 0 else [])]
        metrics = {}
        for name in splits:
            rows = read_jsonl(self.args.data_dir / f"{name}.jsonl")[: self.args.eval_limit]
            out = self.args.run / (f"{name}.jsonl" if step else f"start-{name}.jsonl")
            scores = await fw.evaluate(
                self.setup.sampler, self.renderer, self.setup.tokenizer, rows, self.args.data_dir, out
            )
            self.scores[f"{name}@{step}"] = scores
            metrics |= {f"eval/{name}/{key}": value for key, value in scores.items()}
        return metrics


def training_rows(data_dir: Path, limit: int, seed: int) -> list[dict]:
    """Shuffled train rows whose gold query returns something. An empty gold result would reward any query that
    returns nothing."""
    rows = [r for r in read_jsonl(data_dir / "train.jsonl") if r["gold_status"] == "ok"]
    random.Random(seed).shuffle(rows)
    return rows[:limit]


def make_config(args: argparse.Namespace, row_count: int) -> Any:
    from training.recipes.experiment.async_rl_loop_serverless import Config
    from training.utils import WandBConfig

    return Config(
        base_model=fw.BASE_MODEL,
        tokenizer_model=fw.TOKENIZER,
        tokenizer_revision=fw.TOKENIZER_REVISION,
        learning_rate=args.learning_rate,
        completions_per_prompt=args.completions,
        prompt_groups_per_step=args.groups_per_step,
        max_completion_tokens=args.max_tokens,
        max_seq_len=fw.MAX_SEQ_LEN,
        max_rows=row_count,
        epochs=args.epochs,
        seed=args.seed,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        weight_decay=0.0,
        grad_clip_norm=1.0,
        min_group_size=2,
        max_concurrency_rollout_sample=fw.CONCURRENCY,
        sample_timeout=600.0,
        snapshot_prefix="",
        log_path=str(args.run),
        metrics_file=str(args.run / "metrics.jsonl"),
        # Row offset 0 marks a fresh run over new rows that starts from another run's weights and optimizer.
        init_from_checkpoint=args.resume or args.init,
        resolved_rows_offset=None if args.resume or not args.init else 0,
        dcp_save_interval=args.save_every,
        training_tier="free",
        wandb=WandBConfig(entity=None, project="spider-rl", run_name=None),
    )


def run(args: argparse.Namespace, renderer: Any = None) -> dict:
    from training.recipes.experiment import async_rl_loop_serverless as recipe
    from training.utils.rl.losses import has_reward_variance

    log = fw.RunLog(args.run)
    rows = training_rows(args.data_dir, args.max_rows, args.seed)
    task = SqlTask(args, renderer)
    session: dict[str, str] = {}

    def progress(event: str, **fields: Any) -> None:
        if event == "session_started":
            session["name"] = fields["session"]
        if event in ("session_started", "checkpoint_saved", "step_finished"):
            log.write(event, **{k: v for k, v in fields.items() if v is not None})

    try:
        outcome = recipe.main(
            make_config(args, len(rows)),
            rollout_fn_factory=task.rollout_factory,
            dynamic_filter_fn=has_reward_variance,
            evaluation_fn=task.evaluate,
            evaluation_interval=NEVER if args.dev else args.val_every,
            rows=rows,
            progress_fn=progress,
        )
    finally:
        log.write("session_to_delete", name=session.get("name", "none"))
    result = {
        "arm": args.arm,
        "seed": args.seed,
        "rows": len(rows),
        "session": session.get("name"),
        "init": args.init,
        "training_checkpoint": outcome["final_training_checkpoint"],
        "sampler_checkpoint": outcome["final_sampler_snapshot"],
        "steps": outcome["steps"],
        "all_scores": task.scores,
        "scores": {s: task.scores.get(f"{s}@{outcome['steps']}") for s in ("val", "dev")},
    }
    (args.run / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if args.dev and not result["scores"]["dev"]:
        print("Dev was not scored. Score the sampler checkpoint with spider_rl.evaluate.")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--arm", default="rl")
    p.add_argument("--init", default=None, help="training_checkpoint from a gold SFT run's result.json")
    p.add_argument("--resume", default=None, help="A checkpoint this same --run saved")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--reward", choices=("execution", "robust"), default="execution")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-rows", type=int, default=3200)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--groups-per-step", type=int, default=32)
    p.add_argument("--completions", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--learning-rate", type=float, default=3e-5)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--val-every", type=int, default=10)
    p.add_argument("--dev", action="store_true", help="Score Spider dev once, after the last step.")
    p.add_argument("--eval-limit", type=int, default=None, help="Smoke test: score this many validation questions.")
    args = p.parse_args(argv)
    if args.eval_limit and args.dev:
        p.error("--eval-limit is for smoke tests, which never touch dev")
    return args


def main() -> None:
    args = parse_args()
    fw.require_api_key()
    try:
        print(json.dumps(run(args), indent=2))
    finally:
        events = args.run / "events.jsonl"
        lines = events.read_text().splitlines() if events.exists() else []
        last = json.loads(lines[-1]) if lines else {}
        if last.get("event") == "session_to_delete" and last["name"] != "none":
            fw.delete_session(last["name"])


if __name__ == "__main__":
    main()
