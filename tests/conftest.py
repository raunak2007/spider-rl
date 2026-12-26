"""A tiny Spider: three databases, a tokenizer-free renderer and a fake Fireworks service, so no test needs a
network, a key or the real data."""

import json
import sqlite3
import zipfile
from contextlib import closing
from types import SimpleNamespace

import pytest

SCHEMAS = {
    "shop": (
        "CREATE TABLE owner (id INTEGER PRIMARY KEY, name TEXT);"
        "CREATE TABLE item (id INTEGER PRIMARY KEY, owner_id INTEGER, price INTEGER, "
        "FOREIGN KEY (owner_id) REFERENCES owner(id));"
    ),
    "zoo": "CREATE TABLE animal (id INTEGER PRIMARY KEY, kind TEXT, weight INTEGER);",
    "club": "CREATE TABLE member (id INTEGER PRIMARY KEY, city TEXT, age INTEGER);",
}


def fill(connection, name):
    if name == "shop":
        connection.executemany("INSERT INTO owner VALUES (?, ?)", [(i, f"owner{i}") for i in range(20)])
        connection.executemany("INSERT INTO item VALUES (?, ?, ?)", [(i, i % 20, i) for i in range(60)])
    elif name == "zoo":
        connection.executemany("INSERT INTO animal VALUES (?, ?, ?)", [(i, "ab"[i % 2], i) for i in range(40)])
    else:
        connection.executemany("INSERT INTO member VALUES (?, ?, ?)", [(i, "xyz"[i % 3], 20 + i) for i in range(40)])


TRAIN = [
    ("shop", "How many items are there?", "SELECT count(*) FROM item"),
    ("shop", "List the prices of items over ten", "SELECT price FROM item WHERE price > 10"),
    ("shop", "Which items cost a million?", "SELECT id FROM item WHERE price = 1000000"),
    ("zoo", "How many animals are there?", "SELECT count(*) FROM animal"),
    ("zoo", "What is the heaviest weight?", "SELECT max(weight) FROM animal"),
    ("club", "This database is in dev", "SELECT count(*) FROM member"),
]
DEV = [
    ("club", "How many members live in x?", "SELECT count(*) FROM member WHERE city = 'x'"),
    ("club", "What is the oldest age?", "SELECT max(age) FROM member"),
]


@pytest.fixture
def spider_zip(tmp_path):
    path = tmp_path / "spider.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for split, items in (("train_spider", TRAIN), ("dev", DEV)):
            rows = [{"db_id": d, "question": q, "query": s} for d, q, s in items]
            archive.writestr(f"spider_data/{split}.json", json.dumps(rows))
        for name, schema in SCHEMAS.items():
            db = tmp_path / f"{name}.sqlite"
            with closing(sqlite3.connect(db)) as connection:
                connection.executescript(schema)
                fill(connection, name)
                connection.commit()
            archive.write(db, f"spider_data/database/{name}/{name}.sqlite")
            archive.write(db, f"spider_data/test_database/{name}/{name}.sqlite")
        archive.writestr("__MACOSX/spider_data/._dev.json", "junk")
    return path


@pytest.fixture
def data_dir(tmp_path, spider_zip):
    from spider_rl.prep import build, unpack

    out = tmp_path / "data"
    unpack(spider_zip, out)
    build(out, val_rows=2)
    return out


class CharTokenizer:
    """One token per character. Token 0 ends a turn."""

    def encode(self, text, **_):
        return [ord(c) for c in text]

    def decode(self, tokens, **_):
        return "".join("<end>" if t == 0 else chr(t) for t in tokens)


class CharRenderer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def _tokens(self, messages):
        return [t for m in messages for t in [*self.tokenizer.encode(m["content"]), 0]]

    def get_stop_sequences(self):
        return [0]

    def build_generation_prompt(self, messages, role="assistant"):
        from fireworks.training import sdk

        return sdk.ModelInput.from_ints(self._tokens(messages))

    def build_supervised_example(self, messages, _train_on_what):
        import torch
        from fireworks.training import sdk

        prompt, whole = self._tokens(messages[:-1]), self._tokens(messages)
        weights = torch.zeros(len(whole))
        weights[len(prompt) :] = 1
        return sdk.ModelInput.from_ints(whole), weights

    def parse_response(self, tokens):
        from training.renderer.base import ParseTermination

        text = self.tokenizer.decode([t for t in tokens if t])
        return {"role": "assistant", "content": text}, ParseTermination.STOP_SEQUENCE


class Future:
    def __init__(self, value):
        self.value = value

    def result(self, timeout=None):
        return self.value

    async def result_async(self, timeout=None):
        return self.value


class FakeSampler:
    model = "snapshot"
    base_url = "https://example.invalid"

    def __init__(self, tokenizer, answer):
        self.tokenizer, self.answer, self.calls = tokenizer, answer, 0

    async def sample_with_prompt_tokens(self, prompt, n=1, **kwargs):
        out = []
        for _ in range(n):
            reply = [*self.tokenizer.encode(self.answer(self.tokenizer.decode(prompt), self.calls)), 0]
            self.calls += 1
            out.append(
                SimpleNamespace(
                    full_tokens=[*prompt, *reply],
                    prompt_len=len(prompt),
                    completion_len=len(reply),
                    finish_reason="stop",
                    text="",
                    sampling_logprobs=[-0.1] * len(reply),
                    inference_logprobs=[-0.1] * len(reply),
                    logprobs_echoed=False,
                )
            )
        return out

    def drain_metrics(self):
        return []


class FakeTrainer:
    run_id = "run-test"

    def __init__(self):
        self.updates, self.loaded, self.names, self.losses = 0, [], [], []

    def _save(self, name):
        assert name not in self.names, f"checkpoint name {name} reused"
        assert len(name) <= 17, f"checkpoint name {name} is too long to promote"
        self.names.append(name)
        return Future(SimpleNamespace(path=f"acct/run-test/{name}"))

    save_state = save_weights_for_sampler = _save

    def load_state_with_optimizer(self, ref):
        self.loaded.append(ref)
        return Future(None)

    def forward_backward(self, data, loss_fn, loss_fn_config=None):
        from fireworks.training import sdk

        self.losses.append(loss_fn)
        sizes = [len(d.loss_fn_inputs["target_tokens"].data) for d in data]
        outputs = [{"logprobs": sdk.TensorData(data=[-0.1] * n, dtype="float32", shape=[n])} for n in sizes]
        return Future(SimpleNamespace(metrics={"loss:sum": 1.0}, loss_fn_outputs=outputs))

    def optim_step(self, _params, **_):
        self.updates += 1
        return Future(SimpleNamespace(metrics={}))


class FakeService:
    training_session_name = "accounts/acct/trainingSessions/ts-test"

    def __init__(self, tokenizer, answer):
        self.trainer, self.tokenizer, self.answer = FakeTrainer(), tokenizer, answer
        self.created = {}

    def create_lora_training_client(self, **kwargs):
        self.created = kwargs
        return self.trainer

    def create_sampling_client(self, model_path, tokenizer):
        return SimpleNamespace(deployment_sampler=FakeSampler(self.tokenizer, self.answer), close=lambda: None)

    def close(self):
        pass


@pytest.fixture
def tokenizer():
    return CharTokenizer()


@pytest.fixture
def renderer(tokenizer):
    return CharRenderer(tokenizer)
