# spider-rl

Does reinforcement learning on query execution beat execution-filtered fine-tuning for text-to-SQL?

Both methods learn from the same signal, which is whether a sampled query returns the right rows. Filtered fine-tuning trains only on the correct queries. RL also learns from the wrong ones. This repo compares them on Spider from the same starting checkpoint.

**Status.** The base model and one seed of SFT are scored. The filtered and RL runs come next, so there is no comparison between the two methods yet.

## First results

Spider dev, 1,034 questions, one training seed.

| Arm | Execution accuracy | Robust accuracy | Average tokens per answer |
| - | - | - | - |
| base | 73.5% | 69.6% | 276 |
| sft | 81.8% | 80.8% | 35 |

SFT gains 8.3 points of execution accuracy (95% interval 5.7 to 10.8) and 11.1 points of robust accuracy (8.4 to 13.8). The intervals cover the choice of questions and not the spread between training seeds.

On the 334 validation questions SFT did not raise execution accuracy (71.6% for base and 70.7% for SFT). Those questions come from only 4 databases.

## Arms

| Arm | Training |
| - | - |
| base | Inkling 2 Small with no training |
| sft | LoRA on the gold queries |
| filtered | A fresh LoRA on the gold queries plus the sft model's own correct queries |
| rl | GRPO from the sft checkpoint, reward 1 when the query returns the gold rows |
| rl-robust | Same, but the rows must also match on altered copies of the database |

## Metrics

- **Execution accuracy** is the share of Spider dev questions whose query returns the gold rows.
- **Robust accuracy** also asks for the right rows on three altered copies of each small database. It catches queries that are right by luck, which RL could learn to exploit. It is our own check and not the official Spider test suite.

Dev is scored once per run, after the last step. Tuning uses 300 or so validation questions on databases held out of Spider train. Train questions that share a database, a schema or a long phrase with dev are dropped.

## Run

```bash
uv sync
uv run python -m spider_rl.prep --spider-zip spider.zip    # from yale-lily.github.io/spider
echo 'FIREWORKS_API_KEY=...' > .env                        # git-ignored

uv run python -m spider_rl.sft --run runs/sft-s0 --seed 0 --dev --base-eval --sample-train 8
uv run python -m spider_rl.filter --samples runs/sft-s0/train_samples.jsonl --out data/filtered-s0.jsonl
uv run python -m spider_rl.sft --run runs/filtered-s0 --arm filtered --rows data/filtered-s0.jsonl --seed 0 --dev
uv run python -m spider_rl.rl --run runs/rl-s0 --seed 0 --init <training_checkpoint in runs/sft-s0/result.json> --dev

uv run python -m spider_rl.compare --against sft \
  --arm base=runs/sft-s0/base-dev.jsonl --arm sft=runs/sft-s0/dev.jsonl \
  --arm filtered=runs/filtered-s0/dev.jsonl --arm rl=runs/rl-s0/dev.jsonl
```

Training runs ask for the Fireworks free tier, which allows one active run per model. Each command deletes its session when it ends so the next can start. `spider_rl.evaluate` scores a checkpoint after its run is over. That sampling is billed, so it prints the most it could cost and sends nothing without `--yes`.

## Credits

The Spider prompt, the scoring rules and the overlap check come from our Halo competition entry. Ratul Chakraborty ran the execution-filtered round there, on Inkling 2 Mini. The RL loop is the serverless recipe in the [Fireworks cookbook](https://github.com/fw-ai-external/cookbook).
