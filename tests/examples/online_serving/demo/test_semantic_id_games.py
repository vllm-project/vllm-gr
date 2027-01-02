# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# ruff: noqa: E402 -- Optional gRPC dependencies must be checked before imports.

import argparse
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3Config

pytest.importorskip("grpc", minversion="1.84.0", reason="install vllm-gr[grpc]")
pytest.importorskip("google.protobuf", minversion="7.35.1", reason="install vllm-gr[grpc]")
pytest.importorskip("smg_grpc_servicer", reason="install vllm-gr[grpc]")

from examples.online_serving.demo import semantic_id_games as games
from examples.online_serving.demo import server
from tests.examples.online_serving.demo import toy

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]

ITEMS = [  # asin, the four numbers of its semantic ID, title
    ("A", (0, 256, 512, 769), "Red controller"),
    ("B", (0, 256, 512, 768), "Blue controller"),  # one answer with A: three equal tokens
    ("C", (0, 257, 512, 768), "Headset"),
    ("D", (1, 256, 513, 768), "Racing game"),
]
TEMPLATE = (
    "{% for m in messages %}[{{ m.role }}] {{ m.content }}\n{% endfor %}"
    "{% if add_generation_prompt %}[assistant, thinks: {{ enable_thinking }}] {% endif %}"
)


def sid(numbers: tuple[int, ...]) -> str:
    return "".join(f"<|sid_{n}|>" for n in numbers)


@pytest.fixture  # type: ignore[misc]
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    rows = [(asin, f"<|sid_start|>{sid(code)}<|sid_end|>", title) for asin, code, title in ITEMS]
    table = pd.DataFrame(rows, columns=["parent_asin", "semantic_id", "title"])
    table.to_parquet(tmp_path / "items.parquet")
    (tmp_path / "purchases.csv").write_text("user_id,parent_asin\nu,A\nv,A\nv,B\nv,elsewhere\n")
    monkeypatch.setattr(games, "EXAMPLES", (("C B", "A"),))
    monkeypatch.setattr(games, "SHELF", "D A")

    inner = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    inner.pre_tokenizer = pre_tokenizers.Whitespace()
    inner.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=inner, unk_token="[UNK]", eos_token="</s>")
    marks = ["<|rec|>", "<|sid_start|>", "<|sid_end|>", *(f"<|sid_{n}|>" for n in range(1024))]
    tokenizer.add_tokens(marks, special_tokens=True)
    tokenizer.chat_template = TEMPLATE
    tokenizer.save_pretrained(tmp_path / "model")
    Qwen3Config().save_pretrained(tmp_path / "model")
    assert games.main(["--work", str(tmp_path), "--gpu-memory-utilization", "0.8"]) == 0
    return tmp_path


def test_the_most_bought_product_stands_for_a_shared_code(work: Path) -> None:
    model = games.Model(argparse.Namespace(work=work))
    titles = [item["title"] for item in model.items]
    shared = sid((0, 256, 512))
    assert [t for t, item in zip(titles, model.items, strict=True) if item["code"] == shared] == [
        "Red controller",
        "Blue controller",
    ]
    demo = server.Demo(model, {"table": toy.Backend("table")})
    assert titles[demo.position[shared]] == "Red controller"
    [example] = model.examples
    assert [titles[i] for i in example["history"]] == ["Headset", "Blue controller"]
    assert titles[example["next"]] == "Red controller"
    assert [titles[i] for i in model.shelf] == ["Racing game", "Red controller"]


def test_purchases_that_share_a_code_give_the_same_prompt(work: Path) -> None:
    model = games.Model(argparse.Namespace(work=work))
    demo = server.Demo(model, {"table": toy.Backend("table")})
    prompt = {
        item["title"]: demo.recommend([i], "table")["prompt"] for i, item in enumerate(model.items)
    }
    assert prompt["Red controller"] == prompt["Blue controller"] != prompt["Headset"]
    assert sid((0, 256, 512, 768)) in prompt["Red controller"]  # its own fourth is 769


def test_the_prompt_ends_where_the_code_starts(work: Path) -> None:
    model = games.Model(argparse.Namespace(work=work))
    text, ids = model.prompt([sid((0, 256, 512)), sid((1, 256, 513))])
    bought = f"<|sid_start|>{sid((0, 256, 512, 768))}<|sid_end|>, "
    bought += f"<|sid_start|>{sid((1, 256, 513, 768))}<|sid_end|>"
    assert text.endswith(
        f"[user] User: {bought}\n<|rec|>\n[assistant, thinks: False] <|sid_start|>"
    )
    assert ids == model.tokenizer.encode(text, add_special_tokens=False)
    assert ids[-1] == model.tokenizer.convert_tokens_to_ids("<|sid_start|>")


def test_the_server_searches_codes_of_three_tokens(work: Path) -> None:
    triples = json.loads((work / "constraint_triples.json").read_text())
    assert len(triples["triples"]) == len(ITEMS) - 1
    settings = yaml.safe_load((work / "server.yaml").read_text())
    assert settings["model"] == str(work / "model")
    assert settings["gpu_memory_utilization"] == 0.8
    assert settings["gr"]["constraint_mode"] == "table"
    assert settings["gr"]["max_decode_steps"] == games.Model.params.max_tokens == 3
    assert Path(settings["gr"]["constraint_table"]["path"]).is_file()
    model = games.Model(argparse.Namespace(work=work))
    for code in {item["code"] for item in model.items}:
        ids = model.tokenizer.encode(code, add_special_tokens=False)
        assert len(ids) == 3 and model.tokenizer.decode(ids) == code
