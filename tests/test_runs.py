import asyncio
import json

import pytest

from spider_rl import fireworks_run as fw
from spider_rl import rl, sft
from spider_rl.compare import compare, paired_interval
from spider_rl.spider import read_jsonl


def gold_answers(data_dir):
    rows = [r for name in ("train", "val", "dev") for r in read_jsonl(data_dir / f"{name}.jsonl")]
    return {r["question"]: r["gold"] for r in rows}


def test_sft_trains_scores_and_samples_in_one_run(data_dir, tmp_path, tokenizer, renderer):
    gold = gold_answers(data_dir)
    from conftest import FakeService

    service = FakeService(tokenizer, lambda prompt, _i: next(s for q, s in gold.items() if q in prompt))
    run_dir = tmp_path / "run"
    args = sft.parse_args(
        ["--run", str(run_dir), "--data-dir", str(data_dir), "--epochs", "3", "--batch-size", "1"]
        + ["--save-every", "2", "--dev", "--base-eval", "--sample-train", "2"]
    )
    result = sft.run(args, service, tokenizer, renderer)
    train_rows = read_jsonl(data_dir / "train.jsonl")
    assert service.created["training_tier"] == "free"
    assert service.trainer.updates == 3 * len(train_rows)
    assert result["scores"]["dev"]["execution_accuracy"] == result["scores"]["dev"]["robust_accuracy"] == 1.0
    assert result["base"]["dev"]["n"] == 2
    assert [len(s["replies"]) for s in read_jsonl(run_dir / "train_samples.jsonl")] == [2] * len(train_rows)
    assert json.loads((run_dir / "result.json").read_text())["sampler_checkpoint"].endswith("/final")


def test_sft_resume_skips_finished_steps(data_dir, tmp_path, tokenizer, renderer):
    from conftest import FakeService

    service = FakeService(tokenizer, lambda *_: "SELECT 1")
    args = sft.parse_args(
        ["--run", str(tmp_path / "r"), "--data-dir", str(data_dir), "--epochs", "3", "--batch-size", "1"]
        + ["--resume", "acct/run/state-2", "--start-step", "2"]
    )
    sft.run(args, service, tokenizer, renderer)
    assert service.trainer.loaded == ["acct/run/state-2"]
    assert service.trainer.updates == 3 * len(read_jsonl(data_dir / "train.jsonl")) - 2


def test_supervised_loss_covers_only_the_reply(data_dir, renderer):
    row = read_jsonl(data_dir / "train.jsonl")[0]
    datum = sft.build_datums(renderer, [row])[0]
    weights = list(datum.loss_fn_inputs["weights"].data)
    assert sum(w > 0 for w in weights) == len(row["gold"]) + 1


def test_batches_cover_every_row_each_epoch():
    steps = sft.batches(10, epochs=2, batch_size=4, seed=1)
    assert sorted(i for s in steps[:3] for i in s) == list(range(10))
    assert steps == sft.batches(10, 2, 4, 1) != sft.batches(10, 2, 4, 2)


@pytest.mark.parametrize("dev", [True, False])
def test_rl_through_the_real_recipe(data_dir, tmp_path, tokenizer, renderer, monkeypatch, dev):
    """Only the network is fake: scheduling, advantages, GRPO datums and evaluation are the recipe's own."""
    from conftest import FakeService
    from training.recipes.experiment import async_rl_loop_serverless as recipe
    from training.utils.rl.algorithm import grpo

    gold = gold_answers(data_dir)

    def answer(prompt, i):
        return next(s for q, s in gold.items() if q in prompt) if i % 2 else "SELECT 'wrong'"

    service = FakeService(tokenizer, answer)
    monkeypatch.setenv("FIREWORKS_API_KEY", "test-key")
    monkeypatch.setattr(recipe, "_make_service", lambda *_: service)
    monkeypatch.setattr(recipe, "load_tokenizer", lambda *_a, **_k: tokenizer)
    monkeypatch.setattr(recipe, "_router_replay_enabled", lambda *_a, **_k: False)
    monkeypatch.setattr(recipe, "setup_wandb", lambda *_a, **_k: False)
    monkeypatch.setattr(recipe, "wandb_finish", lambda **_: None)
    run_dir = tmp_path / "rl"
    args = rl.parse_args(
        ["--run", str(run_dir), "--data-dir", str(data_dir), "--init", "acct/run/final-state"]
        + ["--groups-per-step", "1", "--completions", "4", "--epochs", "2", "--val-every", "1", "--save-every", "1"]
        + (["--dev"] if dev else [])
    )
    result = rl.run(args, renderer)
    usable = [r for r in read_jsonl(data_dir / "train.jsonl") if r["gold_status"] == "ok"]
    assert result["steps"] == 2 * len(usable) == service.trainer.updates
    assert service.trainer.loaded == ["acct/run/final-state"]
    assert service.created["training_tier"] == "free"
    assert set(service.trainer.losses) == {grpo.LOSS_FN}
    assert result["scores"]["val"]["n"] == len(read_jsonl(data_dir / "val.jsonl"))
    dev_steps = [k for k in result["all_scores"] if k.startswith("dev@")]
    assert dev_steps == ([f"dev@{result['steps']}"] if dev else [])
    assert (run_dir / "dev.jsonl").exists() == dev


def test_reward_kinds(data_dir):
    row = next(r for r in read_jsonl(data_dir / "dev.jsonl") if "oldest" in r["question"])
    assert rl.reward(data_dir, row, "SELECT 59", "execution") == 1.0
    assert rl.reward(data_dir, row, "SELECT 59", "robust") == 0.0


def test_rl_skips_questions_with_an_empty_gold_result(data_dir):
    assert all(r["gold_status"] == "ok" for r in rl.training_rows(data_dir, 100, 0))


def test_sampling_retries_then_raises(renderer, tokenizer, monkeypatch):
    async def no_sleep(_):
        return None

    class Broken:
        calls = 0

        async def sample_with_prompt_tokens(self, *_a, **_k):
            self.calls += 1
            raise ConnectionError("down")

    broken = Broken()
    monkeypatch.setattr(fw.asyncio, "sleep", no_sleep)
    row = {"id": "a", "messages": [{"role": "user", "content": "hi"}]}
    with pytest.raises(ExceptionGroup):
        asyncio.run(fw.sample_replies(broken, renderer, tokenizer, [row], retries=2))
    assert broken.calls == 3


def test_compare_pairs_questions():
    def seed(flags):
        return [
            {"id": str(i), "correct": f, "robust": f, "error": "" if f else "wrong rows"} for i, f in enumerate(flags)
        ]

    report = compare({"a": [seed([1, 0, 0, 0])], "b": [seed([1, 1, 0, 0]), seed([1, 1, 1, 0])]}, "a")
    assert report["b"]["correct"]["mean"] == 62.5
    assert report["b"]["correct"]["minus_a"][0] == 37.5
    assert report["b"]["outcomes_percent"] == {"right": 62.5, "wrong rows": 37.5}
    with pytest.raises(SystemExit):
        compare({"a": [seed([1])], "b": [seed([1, 1])]}, "a")


def test_interval_brackets_the_difference():
    import numpy as np

    mean, low, high = paired_interval(np.zeros(400), np.tile([0.0, 1.0], 200))
    assert mean == 0.5 and 0.44 < low < 0.5 < high < 0.56


def test_limit_shrinks_every_split_and_refuses_dev(data_dir, tmp_path, tokenizer, renderer):
    from conftest import FakeService

    base = ["--run", str(tmp_path / "s"), "--data-dir", str(data_dir), "--limit", "1", "--epochs", "1"]
    service = FakeService(tokenizer, lambda *_: "SELECT 1")
    result = sft.run(sft.parse_args([*base, "--sample-train", "2"]), service, tokenizer, renderer)
    assert (result["rows"], result["scores"]["val"]["n"], service.trainer.updates) == (1, 1, 1)
    assert len(read_jsonl(tmp_path / "s" / "train_samples.jsonl")) == 1
    with pytest.raises(SystemExit):
        sft.parse_args([*base, "--dev"])
    with pytest.raises(SystemExit):
        rl.parse_args(["--run", "x", "--eval-limit", "4", "--dev"])
